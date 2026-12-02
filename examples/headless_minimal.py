"""Headless steering with a custom tool, in about 30 lines. Run a server first, then:
STEERTUI_BASE_URL=http://127.0.0.1:8080/v1 python examples/headless_minimal.py"""

import asyncio
import os

from steertui import Agent, EventKind, OpenAICompatBackend, ToolContext, ToolRegistry, add_file_tools

tools = add_file_tools(ToolRegistry(), writable=False)


@tools.tool
def count_lines(path: str, ctx: ToolContext) -> str:
    """Count the lines in a text file of the project."""
    return str(len(ctx.resolve(path).read_text().splitlines()))


async def main() -> None:
    url = os.environ.get("STEERTUI_BASE_URL", "http://127.0.0.1:8080/v1")
    agent = Agent(OpenAICompatBackend(url, os.environ.get("STEERTUI_MODEL", "local")), tools)
    events = agent.bus.subscribe()
    agent.submit("List the files, then count the lines in the largest one.")
    steered = False
    while True:
        ev = await events.get()
        if ev.kind == EventKind.TOOL_START and not steered:
            steered = True
            agent.submit("Only look at Python files.")  # a steer: lands after this tool call
        if ev.kind in (EventKind.USER, EventKind.TOOL_START, EventKind.ASSISTANT_DONE, EventKind.ERROR):
            print(ev.kind, ev.data)
        if ev.kind == EventKind.STATE and ev.data["new"] == "idle":
            break
    await agent.aclose()


asyncio.run(main())
