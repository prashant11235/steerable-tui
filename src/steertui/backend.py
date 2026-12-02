"""Backend adapters. The agent talks to a :class:`Backend`; the bundled one speaks the OpenAI
chat-completions streaming protocol, which llama-server, Ollama, vLLM and LM Studio all serve.

Cancellation is the important property. :meth:`Backend.stream` must stop promptly when its task is
cancelled, and for an HTTP backend that means closing the connection. llama-server notices the
disconnect and frees the slot (``srv stop: cancel task`` in its log).
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

# Server flavours. They only change which non-standard request fields are sent.
FLAVORS = ("llama.cpp", "ollama", "vllm", "lmstudio", "generic")


class BackendError(RuntimeError):
    """The server answered, but not with a usable stream (HTTP error, bad JSON, ...)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class Partial:
    """Everything received so far from one model call.

    The caller creates it and passes it in, so whatever arrived before a cancellation survives:
    the agent records a cut reply's text in the history, which keeps the server's prompt cache warm.
    """

    text: str = ""
    calls: dict[int, dict] = field(default_factory=dict)  # index -> {"id", "name", "args"}
    timings: dict[str, Any] | None = None  # llama-server's final `timings` object
    usage: dict[str, Any] | None = None  # OpenAI `usage` (stream_options.include_usage)
    finish_reason: str | None = None
    n_deltas: int = 0  # streamed chunks with content or tool-call arguments (~ tokens)
    t_start: float = field(default_factory=time.monotonic)
    t_first: float | None = None
    t_last: float | None = None

    def complete_calls(self) -> list[dict]:
        """Tool calls in index order. Only meaningful after a clean finish."""
        return [self.calls[i] for i in sorted(self.calls)]

    def _tick(self) -> None:
        now = time.monotonic()
        self.n_deltas += 1
        if self.t_first is None:
            self.t_first = now
        self.t_last = now

    def stats(self) -> dict[str, Any]:
        """Generation statistics. Prefers the server's own numbers when it reports them."""
        out: dict[str, Any] = {}
        t = self.timings or {}
        u = self.usage or {}
        predicted = t.get("predicted_n") or u.get("completion_tokens") or self.n_deltas
        out["predicted_n"] = predicted
        if t.get("predicted_per_second"):
            out["tok_s"] = float(t["predicted_per_second"])
        elif self.t_first is not None and self.t_last is not None and self.n_deltas > 1:
            out["tok_s"] = (self.n_deltas - 1) / max(self.t_last - self.t_first, 1e-6)
        else:
            out["tok_s"] = None
        if self.t_first is not None:
            out["ttft_s"] = self.t_first - self.t_start
        if "cache_n" in t:
            out["cache_n"] = t["cache_n"]
        if "prompt_n" in t:
            out["prompt_n"] = t["prompt_n"]
        prompt_tokens = u.get("prompt_tokens")
        if prompt_tokens is None and "prompt_n" in t:
            prompt_tokens = t.get("prompt_n", 0) + t.get("cache_n", 0)
        out["prompt_tokens"] = prompt_tokens
        return out


TextCallback = Callable[[str], None]


@runtime_checkable
class Backend(Protocol):
    """What the agent needs from a model server."""

    model: str

    async def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        out: Partial,
        on_text: TextCallback | None = None,
    ) -> None:
        """Stream one chat completion into ``out``. Must stop quickly when cancelled."""
        ...

    async def aclose(self) -> None: ...


class OpenAICompatBackend:
    """Streaming client for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

    ``flavor="llama.cpp"`` adds ``cache_prompt`` and ``id_slot`` so every request of the session
    lands in the same slot and reuses its KV cache for the shared prefix. Other flavours send only
    standard fields (plus ``stream_options.include_usage`` unless the flavour is ``generic``).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "local",
        *,
        api_key: str | None = None,
        flavor: str = "llama.cpp",
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        id_slot: int | None = 0,
        extra_body: dict[str, Any] | None = None,
        connect_timeout: float = 10.0,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        if flavor not in FLAVORS:
            raise ValueError(f"unknown server flavor {flavor!r}; choose one of {', '.join(FLAVORS)}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.flavor = flavor
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.id_slot = id_slot
        self.extra_body = dict(extra_body or {})
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # No read timeout: prompt processing on a CPU can be silent for minutes.
        self.http = http or httpx.AsyncClient(
            timeout=httpx.Timeout(connect_timeout, read=None), headers=headers
        )

    # -- request construction -------------------------------------------------------------
    def build_payload(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True}
        if tools:
            payload["tools"] = tools
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if self.flavor != "generic":
            payload["stream_options"] = {"include_usage": True}
        if self.flavor == "llama.cpp":
            payload["cache_prompt"] = True  # reuse the KV cache for the common prefix
            if self.id_slot is not None:
                payload["id_slot"] = self.id_slot  # always the same slot, so the cache is ours
        payload.update(self.extra_body)
        return payload

    async def list_models(self) -> list[str]:
        """Model ids from ``GET /models`` (empty list if the server does not offer it)."""
        try:
            r = await self.http.get(self.base_url + "/models")
            r.raise_for_status()
            return [m.get("id", "") for m in r.json().get("data", []) if m.get("id")]
        except (httpx.HTTPError, ValueError):
            return []

    # -- streaming --------------------------------------------------------------------------
    async def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        out: Partial,
        on_text: TextCallback | None = None,
    ) -> None:
        payload = self.build_payload(messages, tools)
        url = self.base_url + "/chat/completions"
        # Leaving this `async with` early (cancellation) closes the connection, which is what
        # tells the server to stop generating.
        async with self.http.stream("POST", url, json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:500]
                raise BackendError(f"model server returned {r.status_code}: {body}", r.status_code)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise BackendError(f"bad SSE chunk from server: {data[:200]!r}") from exc
                self._apply(chunk, out, on_text)
        for c in out.calls.values():
            c["id"] = c["id"] or f"call_{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _apply(chunk: dict, out: Partial, on_text: TextCallback | None) -> None:
        if chunk.get("error"):
            raise BackendError(f"model server error: {chunk['error']}")
        if chunk.get("timings"):
            out.timings = chunk["timings"]
        if chunk.get("usage"):
            out.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content:
                out.text += content
                out._tick()
                if on_text:
                    on_text(content)
            for tc in delta.get("tool_calls") or []:
                slot = out.calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                args = fn.get("arguments")
                if isinstance(args, dict):  # some servers send parsed objects
                    args = json.dumps(args)
                slot["args"] += args or ""
                out._tick()
            if choice.get("finish_reason"):
                out.finish_reason = choice["finish_reason"]

    async def aclose(self) -> None:
        await self.http.aclose()
