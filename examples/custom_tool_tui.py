"""Build your own steerable TUI: the default tools plus one of yours.

    python examples/custom_tool_tui.py --base-url http://127.0.0.1:8080/v1 --workdir ~/some/project

All the normal steertui flags, env vars and config files work, because the config comes from the
same parser the `steertui` command uses.
"""

import datetime

from steertui import ToolContext, run_tui
from steertui.cli import config_from_args
from steertui.factory import build_agent, build_registry

config, _ = config_from_args()
tools = build_registry(config)  # list_dir, read_file, write_file (+ shell if --allow-shell)


@tools.tool
def todo_add(item: str, ctx: ToolContext) -> str:
    """Append an item to TODO.md in the project, with today's date."""
    path = ctx.resolve("TODO.md")
    with path.open("a") as fh:
        fh.write(f"- [ ] {item} ({datetime.date.today()})\n")
    return f"added to TODO.md: {item}"


run_tui(build_agent(config, tools))
