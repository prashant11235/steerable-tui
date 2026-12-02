"""A scripted OpenAI-compatible server that imitates the parts of llama-server the agent uses.

It is a test double, not a model: replies come from a fixed policy. It simulates

* SSE streaming at a configurable tokens/second, with tool-call argument deltas,
* a prompt cache with one slot (``cache_n`` / ``prompt_n`` in ``timings``, like llama-server),
* prefill time proportional to the uncached prompt tokens,
* generation stopping when the client disconnects (counted in ``/stats``),
* ``GET /v1/models`` and an OpenAI ``usage`` chunk.

Tokens are whitespace-separated words, so the numbers only mean something relative to each other.

Run it for a model-free demo (needs ``pip install steertui[stub]``)::

    python -m steertui.stub --port 8081 --tps 12 --sleep 8
    steertui --base-url http://127.0.0.1:8081/v1 --allow-shell --workdir /tmp/sandbox

Scenario is chosen from the first user message:

* default: list_dir -> (shell "sleep N; echo build ok", read_file notes.txt) -> summary.
  Without a shell tool offered, the second step is just read_file.
* contains "broken": an unknown tool and a call with malformed JSON arguments -> summary.
* contains "write": write_file hello.txt -> summary.
* contains "chat": a long plain reply without tools.

Any user message after the first makes it "drop its plan" and acknowledge with "Understood".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import web

STATE: web.AppKey[dict] = web.AppKey("state", dict)


def render(messages: list[dict]) -> list[str]:
    out: list[str] = []
    for m in messages:
        out.append(f"<{m['role']}>")
        out += (m.get("content") or "").split()
        for tc in m.get("tool_calls") or []:
            out += json.dumps(tc["function"]).split()
        out.append("<end>")
    return out


def call(name: str, args: dict | str) -> dict:
    return {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}


def policy(messages: list[dict], tools: list[str], sleep: float = 3) -> tuple[str, list[dict]]:
    """The fake 'model'."""
    users = [m for m in messages if m["role"] == "user"]
    assistants = [m for m in messages if m["role"] == "assistant"]
    last = messages[-1]
    task = users[0]["content"].lower() if users else ""
    if last["role"] == "user" and len(users) > 1:
        return (
            f"Understood. New instruction: {users[-1]['content'].splitlines()[-1]} "
            "I am dropping the old plan and will follow this instead.",
            [],
        )
    if "chat" in task:
        return (" ".join(f"word{i}" for i in range(120)) + " done.", [])
    if "broken" in task:
        if not assistants:
            return (
                "Trying two calls.",
                [call("frobnicate", {"x": 1}), call("read_file", '{"path": notes.txt')],
            )
        return ("Both calls failed, so I stop here.", [])
    if "write" in task:
        if not assistants:
            return ("Writing the file.", [call("write_file", {"path": "hello.txt", "content": "hi\n"})])
        return ("The file is written.", [])
    if not assistants:
        return (
            "I will list the project files first, then run the build and read the notes.",
            [call("list_dir", {"path": "."})],
        )
    if len(assistants) == 1:
        calls = [call("read_file", {"path": "notes.txt"})]
        if "shell" in tools:
            calls.insert(0, call("shell", {"command": f"sleep {sleep}; echo build ok"}))
        return ("Now I will run the slow build and read the notes file.", calls)
    return ("All steps finished. The build passed and the notes were read.", [])


async def chat(request: web.Request) -> web.StreamResponse:
    st = request.app[STATE]
    body = await request.json()
    st["bodies"].append(body)
    messages = body["messages"]
    tools = [t["function"]["name"] for t in body.get("tools") or []]
    prompt = [*render(messages), "<assistant>"]  # the chat template ends with the assistant header
    lcp = 0
    for a, b in zip(st["slot"], prompt):
        if a != b:
            break
        lcp += 1
    cache_n = min(lcp, len(prompt) - 1) if body.get("cache_prompt", True) else 0
    prompt_n = len(prompt) - cache_n
    st["requests"].append({"cache_n": cache_n, "prompt_n": prompt_n, "n_messages": len(messages)})
    if st["fail_status"]:
        return web.json_response({"error": {"message": "stub failure"}}, status=st["fail_status"])

    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)

    async def send(obj):
        await resp.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

    t0 = time.monotonic()
    try:
        # prefill: only the uncached tokens cost time; the slot cache grows as we go
        st["slot"] = st["slot"][:cache_n]
        done = 0
        while done < prompt_n:
            n = min(16, prompt_n - done)
            await asyncio.sleep(n * st["prefill_ms"] / 1000)
            st["slot"] += prompt[cache_n + done : cache_n + done + n]
            done += n
        prompt_ms = (time.monotonic() - t0) * 1000

        text, calls = policy(messages, tools, st["sleep"])
        gen = 0
        g0 = time.monotonic()
        for w in text.split():
            await asyncio.sleep(1 / st["tps"])
            st["slot"].append(w)
            gen += 1
            await send({"choices": [{"index": 0, "delta": {"content": w + " "}}]})
        for i, c in enumerate(calls):
            await send(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": i,
                                        "id": f"call_{len(st['requests'])}_{i}",
                                        "type": "function",
                                        "function": {"name": c["name"], "arguments": ""},
                                    }
                                ]
                            },
                        }
                    ]
                }
            )
            args = c["arguments"]
            for j in range(0, len(args), 12):
                await asyncio.sleep(1 / st["tps"])
                st["slot"] += args[j : j + 12].split()
                gen += 1
                await send(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{"index": i, "function": {"arguments": args[j : j + 12]}}]
                                },
                            }
                        ]
                    }
                )
        st["slot"].append("<end>")
        gen_s = max(time.monotonic() - g0, 1e-6)
        await send(
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}],
                "timings": {
                    "cache_n": cache_n,
                    "prompt_n": prompt_n,
                    "prompt_ms": prompt_ms,
                    "predicted_n": gen,
                    "predicted_per_second": gen / gen_s,
                },
            }
        )
        if (body.get("stream_options") or {}).get("include_usage"):
            await send(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": len(prompt),
                        "completion_tokens": gen,
                        "total_tokens": len(prompt) + gen,
                    },
                }
            )
        await resp.write(b"data: [DONE]\n\n")
    except (asyncio.CancelledError, ConnectionResetError):
        st["cancelled"] += 1  # client went away: stop generating, keep what is in the cache
        raise
    return resp


async def models(request: web.Request) -> web.Response:
    return web.json_response({"object": "list", "data": [{"id": "stub-model", "object": "model"}]})


async def stats(request: web.Request) -> web.Response:
    st = request.app[STATE]
    return web.json_response(
        {"requests": st["requests"], "cancelled": st["cancelled"], "slot_tokens": len(st["slot"])}
    )


def make_app(
    tps: float = 20, prefill_ms: float = 2, sleep: float = 3, fail_status: int = 0
) -> web.Application:
    app = web.Application()
    app[STATE] = {
        "slot": [],
        "requests": [],
        "bodies": [],
        "cancelled": 0,
        "tps": tps,
        "prefill_ms": prefill_ms,
        "sleep": sleep,
        "fail_status": fail_status,
    }
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/stats", stats)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="scripted OpenAI-compatible stub server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--tps", type=float, default=20, help="streamed words per second")
    ap.add_argument("--prefill-ms", type=float, default=2, help="ms per uncached prompt word")
    ap.add_argument("--sleep", type=float, default=3, help="seconds the fake build command sleeps")
    a = ap.parse_args()
    web.run_app(make_app(a.tps, a.prefill_ms, a.sleep), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
