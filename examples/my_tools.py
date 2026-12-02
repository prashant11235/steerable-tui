"""Extra tools for the steertui app, loaded with:

    steertui --tools examples/my_tools.py --workdir ~/some/project

steertui imports this file and calls register(registry, config).
"""

import subprocess

from steertui import ToolContext, ToolError, ToolRegistry


def register(registry: ToolRegistry, config=None) -> None:
    @registry.tool
    def grep(pattern: str, ctx: ToolContext, glob: str = "*") -> str:
        """Search files in the project for a regular expression (uses ripgrep or grep)."""
        for cmd in (
            ["rg", "-n", "--glob", glob, pattern, "."],
            ["grep", "-rn", "--include", glob, pattern, "."],
        ):
            try:
                out = subprocess.run(cmd, cwd=ctx.workdir, capture_output=True, text=True, timeout=20)
            except FileNotFoundError:
                continue
            return out.stdout or "(no matches)"
        raise ToolError("neither rg nor grep is installed")

    @registry.tool
    async def git_status(ctx: ToolContext) -> str:
        """Show `git status --short` for the project (read-only)."""
        out = subprocess.run(["git", "status", "--short"], cwd=ctx.workdir, capture_output=True, text=True)
        return out.stdout or out.stderr or "(clean)"
