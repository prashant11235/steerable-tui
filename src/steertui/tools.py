"""Tool registry with a decorator API.

    registry = ToolRegistry()

    @registry.tool
    def word_count(path: str, ctx: ToolContext) -> str:
        '''Count the words in a text file of the project.'''
        return str(len(ctx.resolve(path).read_text().split()))

The JSON schema is inferred from the signature (``str``, ``int``, ``float``, ``bool``, ``list``,
``dict``, ``Optional[...]``, ``Literal[...]``) and the first docstring paragraph becomes the
description. Pass ``schema=`` to override. A parameter annotated :class:`ToolContext` (or named
``ctx``) is injected and is not shown to the model. Tools may be sync or async. Sync tools run in a
worker thread so they do not block the event loop.

A tool should return a string. Raised exceptions are turned into ``"Error: ..."`` tool results by
the agent, so the model sees the error and the loop keeps going.
"""

from __future__ import annotations

import asyncio
import inspect
import typing
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_RESULT_CHARS = 8000  # characters returned to the model per tool call

ConfirmFn = Callable[[str, str], Awaitable[bool]]  # (tool name, human-readable action) -> approved?


class ToolError(Exception):
    """Raise from a tool for an expected failure. The message goes back to the model."""


@dataclass
class Progress:
    """Caller-owned buffer a tool writes partial output into.

    If the tool is cancelled, the agent still reports what it had printed so far.
    """

    text: str = ""
    on_write: Callable[[str], None] | None = None

    def write(self, chunk: str) -> None:
        self.text += chunk
        if self.on_write:
            self.on_write(chunk)


async def _deny(name: str, action: str) -> bool:
    return False


@dataclass
class ToolContext:
    """What a tool gets besides its arguments."""

    workdir: Path
    progress: Progress = field(default_factory=Progress)
    confirm: ConfirmFn = _deny
    call_id: str = ""

    def resolve(self, path: str) -> Path:
        """Resolve ``path`` inside the working directory, refusing anything that escapes it."""
        root = self.workdir.resolve()
        full = (root / path).resolve()
        if root != full and root not in full.parents:
            raise ToolError(f"path {path!r} is outside the working directory")
        return full


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]
    ctx_param: str | None = None

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_SIMPLE = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _json_type(tp: Any) -> dict:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp in _SIMPLE:
        return {"type": _SIMPLE[tp]}
    if origin is typing.Literal:
        return {"type": _SIMPLE.get(type(args[0]), "string"), "enum": list(args)}
    if origin in (list, tuple, set) or tp in (list, tuple, set):
        item = _json_type(args[0]) if args else {}
        return {"type": "array", "items": item} if item else {"type": "array"}
    if origin is dict or tp is dict:
        return {"type": "object"}
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _json_type(non_none[0])
        return {"anyOf": [_json_type(a) for a in non_none]}
    return {"type": "string"}


def _describe(fn: Callable) -> str:
    doc = inspect.getdoc(fn) or ""
    return doc.split("\n\n")[0].replace("\n", " ").strip() or fn.__name__.replace("_", " ")


def infer_schema(fn: Callable) -> tuple[dict, str | None]:
    """Build a JSON schema from ``fn``'s signature. Returns (schema, name of the ctx parameter)."""
    hints = typing.get_type_hints(fn)
    props: dict[str, dict] = {}
    required: list[str] = []
    ctx_param = None
    for name, p in inspect.signature(fn).parameters.items():
        tp = hints.get(name, str)
        if tp is ToolContext or name == "ctx":
            ctx_param = name
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        props[name] = _json_type(tp)
        if p.default is inspect.Parameter.empty:
            required.append(name)
    schema: dict = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema, ctx_param


def clip(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} more characters cut]"


class ToolRegistry:
    """Named tools the model may call. Order of registration is the order sent to the model."""

    def __init__(self, max_result_chars: int = MAX_RESULT_CHARS) -> None:
        self._tools: dict[str, Tool] = {}
        self.max_result_chars = max_result_chars

    def tool(
        self,
        fn: Callable | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        schema: dict | None = None,
    ) -> Any:
        """Register a function as a tool. Usable as ``@tool`` or ``@tool(name=..., ...)``."""

        def deco(f: Callable) -> Callable:
            inferred, ctx_param = infer_schema(f)
            self.add(
                Tool(
                    name=name or f.__name__,
                    description=description or _describe(f),
                    parameters=schema or inferred,
                    fn=f,
                    ctx_param=ctx_param,
                )
            )
            return f

        return deco(fn) if fn is not None else deco

    def add(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def remove(self, name: str) -> None:
        self._tools.pop(name, None)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            known = ", ".join(self._tools) or "none"
            raise ToolError(f"unknown tool {name!r}. Available tools: {known}") from None

    def specs(self) -> list[dict]:
        """OpenAI ``tools`` array. Stable between calls, which keeps the prompt cache valid."""
        return [t.spec() for t in self._tools.values()]

    async def run(self, name: str, args: dict, ctx: ToolContext) -> str:
        """Run a tool. Raises on unknown tools or bad arguments; the agent reports those."""
        tool = self.get(name)
        if not isinstance(args, dict):
            raise ToolError(f"arguments for {name} must be a JSON object")
        allowed = set(tool.parameters.get("properties", {}))
        unknown = set(args) - allowed
        if unknown:
            raise ToolError(f"unexpected argument(s) for {name}: {', '.join(sorted(unknown))}")
        missing = [k for k in tool.parameters.get("required", []) if k not in args]
        if missing:
            raise ToolError(f"missing required argument(s) for {name}: {', '.join(missing)}")
        kwargs = dict(args)
        if tool.ctx_param:
            kwargs[tool.ctx_param] = ctx
        if inspect.iscoroutinefunction(tool.fn):
            result = await tool.fn(**kwargs)
        else:
            result = await asyncio.to_thread(tool.fn, **kwargs)
        if not isinstance(result, str):
            result = "" if result is None else str(result)
        return clip(result, self.max_result_chars)
