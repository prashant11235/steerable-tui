"""Drive the real TUI (SteerApp) non-interactively with Textual's pilot against a live server.

    python scripts/real_tui_check.py --base-url http://127.0.0.1:8080/v1 --shots docs/img

Types a task, steers when the first tool call shows up, waits for the turn to end, then checks
the screen and saves SVG screenshots. Prints a short report.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
import time
from pathlib import Path

from textual.widgets import Input

from steertui import Agent, OpenAICompatBackend, default_registry
from steertui.app import SteerApp


def log_text(app, wid="#log"):
    return "\n".join(line.text for line in app.query_one(wid).lines)


async def wait_until(pred, timeout):
    t0 = time.monotonic()
    while not pred():
        if time.monotonic() - t0 > timeout:
            raise TimeoutError
        await asyncio.sleep(0.05)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--shots", default="docs/img")
    ap.add_argument("--timeout", type=float, default=180)
    a = ap.parse_args()
    shots = Path(a.shots)
    shots.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="steertui-tui-"))
    (workdir / "README.txt").write_text("Demo project. The app prints a greeting. See todo.txt.\n")
    (workdir / "todo.txt").write_text("1. Add a --name flag.\n2. Write tests.\n")
    (workdir / "app.py").write_text("print('hello')\n")
    backend = OpenAICompatBackend(a.base_url, a.model, max_tokens=256)
    agent = Agent(backend, default_registry(writable=False), workdir=workdir)
    app = SteerApp(agent)
    report = []
    async with app.run_test(size=(150, 42)) as pilot:
        box = app.query_one(Input)
        box.value = "List the files in the project, then read README.txt and summarise it."
        await pilot.press("enter")
        t0 = time.monotonic()
        await wait_until(lambda: "> " in log_text(app, "#tools"), a.timeout)
        report.append(f"first tool call visible after {time.monotonic() - t0:.1f}s")
        report.append(f"input focused while agent busy ({agent.state.value}): {box.has_focus}")
        box.value = "Also read todo.txt and list its items."
        await pilot.press("enter")
        await pilot.pause(0.05)
        queue_line = str(app.query_one("#queue").render())
        report.append(f"queue indicator right after the steer: {queue_line.strip()!r}")
        await wait_until(lambda: agent.state.value == "idle", a.timeout)
        await pilot.pause(0.3)
        report.append(f"turn finished {time.monotonic() - t0:.1f}s after the task was sent")
        report.append(f"steer shown as landed: {'you (steer): Also read todo.txt' in log_text(app)}")
        report.append(f"status bar: {str(app.query_one('#status').render())!r}")
        app.save_screenshot("real-tui-steer-landed.svg", str(shots))
        report.append("--- main pane ---\n" + log_text(app))
        report.append("--- tool panel ---\n" + log_text(app, "#tools"))
    await backend.aclose()
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
