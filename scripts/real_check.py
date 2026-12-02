"""Run steering scenarios against a real OpenAI-compatible server and print what happened.

    python scripts/real_check.py --base-url http://127.0.0.1:8080/v1 --out docs/real-check-log.txt

It creates a throwaway project directory with a few files and runs, headless:
  1. steer at a tool boundary   2. steer while streaming (cut + replay, cache reuse)
  3. interrupt while streaming  4. /now redirect           5. /queue follow-up
Shell is not enabled. Results depend heavily on the model; small models ignore steers sometimes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

from steertui import Agent, EventKind, OpenAICompatBackend, default_registry

FILES = {
    "README.txt": "Demo project. The app prints a greeting. See todo.txt for open work.\n",
    "todo.txt": "1. Add a --name flag.\n2. Write tests.\n",
    "app.py": "def main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()\n",
}


class Run:
    def __init__(self, args, out):
        self.args, self.out = args, out

    def p(self, *a):
        print(*a, file=self.out, flush=True)

    async def scenario(self, title, task, action=None, trigger=None, wait_after=0.0):
        workdir = Path(tempfile.mkdtemp(prefix="steertui-real-"))
        for k, v in FILES.items():
            (workdir / k).write_text(v)
        backend = OpenAICompatBackend(
            self.args.base_url, self.args.model, flavor=self.args.server, max_tokens=self.args.max_tokens
        )
        agent = Agent(
            backend,
            default_registry(writable=False),
            workdir=workdir,
            context_tokens=self.args.context_tokens,
        )
        q = agent.bus.subscribe()
        self.p(f"\n=== {title} ===\ntask: {task!r}")
        t0 = time.monotonic()
        agent.submit(task)
        fired = False
        n_text = 0
        t_action = None
        line = ""
        while True:
            ev = await asyncio.wait_for(q.get(), self.args.timeout)
            stamp = f"[{time.monotonic() - t0:6.1f}s]"
            if ev.kind == EventKind.TEXT:
                n_text += 1
                line += ev.data
            elif ev.kind not in (EventKind.MESSAGE,):
                if line:
                    self.p(f"{stamp} stream: {line.strip()[:300]!r}")
                    line = ""
                if ev.kind == EventKind.TIMINGS:
                    d = ev.data
                    self.p(
                        f"{stamp} timings: tok_s={d.get('tok_s') and round(d['tok_s'], 1)} "
                        f"cache_n={d.get('cache_n')} prompt_n={d.get('prompt_n')} "
                        f"predicted_n={d.get('predicted_n')}"
                    )
                elif ev.kind == EventKind.STATE:
                    self.p(
                        f"{stamp} state: {ev.data['old']} -> {ev.data['new']}"
                        + (
                            f"  ({time.monotonic() - t_action:.2f}s after the action)"
                            if t_action and ev.data["new"] == "idle"
                            else ""
                        )
                    )
                else:
                    self.p(f"{stamp} {ev.kind}: {json.dumps(ev.data, default=str)[:300]}")
            if action and not fired and trigger(ev, n_text):
                fired = True
                await asyncio.sleep(wait_after)
                t_action = time.monotonic()
                self.p(f"{stamp} >>> ACTION: {action[0]}" + (f" {action[1]!r}" if len(action) > 1 else ""))
                if action[0] == "interrupt":
                    agent.interrupt()
                else:
                    agent.submit(action[1], action[0])
            if ev.kind == EventKind.STATE and ev.data["new"] == "idle":
                break
        self.p("--- history sent to the model (role | content | tool calls) ---")
        for m in agent.history.messages[1:]:
            calls = [c["function"]["name"] + c["function"]["arguments"] for c in m.get("tool_calls", [])]
            self.p(f"  {m['role']:9} | {(m.get('content') or '')[:140]!r} | {calls or ''}")
        await agent.aclose()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="local")
    ap.add_argument("--server", default="llama.cpp")
    ap.add_argument("--context-tokens", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = open(a.out, "w") if a.out else sys.stdout  # noqa: SIM115
    r = Run(a, out)
    r.p(f"steertui real check against {a.base_url} at {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    task = "List the files in the project, then read README.txt and summarise it in two sentences."
    await r.scenario(
        "1. steer at a tool boundary",
        task,
        ("steer", "Also read todo.txt and list its items."),
        lambda ev, n: ev.kind == EventKind.TOOL_START,
    )
    await r.scenario(
        "2. steer while streaming (preempt: cut + replay)",
        "Write a 150-word description of what a README file is for. Do not call tools.",
        ("steer", "Stop. Answer in one short sentence instead."),
        lambda ev, n: ev.kind == EventKind.TEXT and n >= 15,
    )
    await r.scenario(
        "3. interrupt while streaming (Esc)",
        "Explain in about 200 words how HTTP caching works. Do not call tools.",
        ("interrupt",),
        lambda ev, n: ev.kind == EventKind.TEXT and n >= 15,
    )
    await r.scenario(
        "4. /now redirect at a tool boundary",
        task,
        ("now", "Forget the files. Just reply with the word OK."),
        lambda ev, n: ev.kind == EventKind.TOOL_START,
    )
    await r.scenario(
        "5. /queue follow-up",
        task,
        ("queue", "Now read app.py and say what it prints."),
        lambda ev, n: ev.kind == EventKind.TOOL_START,
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
