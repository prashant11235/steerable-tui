"""Command-line entry point: ``steertui`` (TUI) or ``steertui --task ... --headless``."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from typing import Any

from . import __version__
from .agent import Agent, make_confirm
from .config import Config, load_config
from .events import EventKind


def build_parser() -> argparse.ArgumentParser:
    d = Config()
    p = argparse.ArgumentParser(
        prog="steertui",
        description="A terminal UI for a local model that you can steer while it works.",
        epilog="Settings can also come from a TOML file (--config, ./steertui.toml, "
        "~/.config/steertui/config.toml) and STEERTUI_* environment variables. "
        "Precedence: flags > env > file > defaults.",
    )
    S = argparse.SUPPRESS  # only flags the user passed end up in the namespace
    p.add_argument("--version", action="version", version=f"steertui {__version__}")
    p.add_argument("--config", help="TOML config file")
    p.add_argument("--base-url", default=S, help=f"OpenAI-compatible base URL (default {d.base_url})")
    p.add_argument("--model", default=S, help="model name (default: first model the server lists)")
    p.add_argument("--api-key", default=S, help="bearer token, if the server needs one")
    p.add_argument(
        "--server",
        default=S,
        choices=["llama.cpp", "ollama", "vllm", "lmstudio", "generic"],
        help="server flavour; llama.cpp adds cache_prompt/id_slot (default llama.cpp)",
    )
    p.add_argument("--workdir", default=S, help="directory the tools work in (default .)")
    p.add_argument("--temperature", type=float, default=S)
    p.add_argument("--max-tokens", type=int, default=S, help="max tokens per reply (0 = server default)")
    p.add_argument(
        "--context-tokens",
        type=int,
        default=S,
        help=f"context window of the server slot (default {d.context_tokens})",
    )
    p.add_argument(
        "--reserve-tokens", type=int, default=S, help="tokens kept free for the reply when truncating history"
    )
    p.add_argument("--id-slot", type=int, default=S, help="llama-server slot to pin (-1 = let it pick)")
    p.add_argument(
        "--no-preempt",
        dest="preempt",
        action="store_const",
        const=False,
        default=S,
        help="let a streaming reply finish before a steer lands",
    )
    p.add_argument(
        "--allow-shell",
        action="store_const",
        const=True,
        default=S,
        help="enable the shell tool (asks before every command; NOT a sandbox)",
    )
    p.add_argument("--shell-timeout", type=float, default=S, help="seconds before a command is killed")
    p.add_argument(
        "--dangerously-skip-shell-confirm",
        action="store_const",
        const=True,
        default=S,
        help="run shell commands without asking. Only in a throwaway directory.",
    )
    p.add_argument(
        "--readonly", action="store_const", const=True, default=S, help="do not offer the write_file tool"
    )
    p.add_argument(
        "--tools",
        action="append",
        default=S,
        metavar="FILE_OR_MODULE",
        help="load extra tools from a file/module with register(registry); repeatable",
    )
    p.add_argument("--system-prompt", default=S, help="system prompt text, or a path to a file")
    p.add_argument("--transcript", default=S, help="write the session JSONL here")
    p.add_argument("--transcript-dir", default=S, help="directory for session-*.jsonl files")
    p.add_argument("--no-transcript", action="store_const", const=True, default=S)
    p.add_argument("--task", help="start with this task (required with --headless)")
    p.add_argument(
        "--headless",
        action="store_true",
        help="no TUI: run --task, print events to stdout, read steers from stdin lines",
    )
    return p


def config_from_args(argv: list[str] | None = None) -> tuple[Config, argparse.Namespace]:
    args = build_parser().parse_args(argv)
    cli = {k: v for k, v in vars(args).items() if k in Config.field_names()}
    return load_config(cli, config_file=args.config), args


def _ask_on_terminal(name: str, action: str) -> bool:
    if not sys.stdin.isatty():
        print(f"[{name}] declined (no terminal to confirm): {action}", file=sys.stderr)
        return False
    ans = input(f"\nRun {name}: {action!r} ? [y/N] ")
    return ans.strip().lower() in ("y", "yes")


async def run_headless(agent: Agent, task: str, out=sys.stdout, read_stdin: bool = True) -> int:
    """Print the agent's events as plain text. Lines typed on stdin become steers
    (``/now``, ``/queue`` prefixes and an empty line = interrupt work as in the TUI)."""
    from .factory import resolve_model

    await resolve_model(agent)
    q = agent.bus.subscribe()
    t0 = time.monotonic()
    loop = asyncio.get_running_loop()
    reader_task = None
    if read_stdin and sys.stdin is not None and sys.stdin.isatty():
        reader_task = loop.create_task(_stdin_steers(agent))
    agent.submit(task)
    streaming = False
    code = 0
    while True:
        ev = await q.get()
        stamp = f"[{time.monotonic() - t0:6.1f}s]"
        if ev.kind == EventKind.TEXT:
            if not streaming:
                print(f"{stamp} assistant: ", end="", file=out, flush=True)
                streaming = True
            print(ev.data, end="", file=out, flush=True)
            continue
        if streaming:
            print(file=out)
            streaming = False
        if ev.kind in (EventKind.MESSAGE, EventKind.STATE):
            continue
        if ev.kind == EventKind.ERROR:
            code = 1
        print(f"{stamp} {ev.kind}: {_brief(ev.data)}", file=out, flush=True)
        if ev.kind == EventKind.TURN_END and not agent.busy:
            break
    if reader_task:
        reader_task.cancel()
    return code


async def _stdin_steers(agent: Agent) -> None:
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            return
        text = line.strip()
        if not text:
            agent.interrupt()
        elif text.startswith("/now "):
            agent.submit(text[5:], "now")
        elif text.startswith("/queue "):
            agent.submit(text[7:], "queue")
        else:
            agent.submit(text)


def _brief(data: Any, n: int = 200) -> str:
    s = repr(data) if not isinstance(data, str) else data
    s = s.replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + "…"


def main(argv: list[str] | None = None) -> int:
    config, args = config_from_args(argv)
    from .factory import build_agent

    if args.headless:
        if not args.task:
            print("--headless needs --task", file=sys.stderr)
            return 2
        agent = build_agent(config, confirm=make_confirm(_ask_on_terminal))

        async def go() -> int:
            try:
                return await run_headless(agent, args.task)
            finally:
                await agent.aclose()

        return asyncio.run(go())

    from .app import SteerApp

    agent = build_agent(config)
    SteerApp(agent, initial_task=args.task).run()
    transcript = getattr(agent, "transcript", None)
    if transcript is not None:
        transcript.close()
        print(f"session transcript: {transcript.path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
