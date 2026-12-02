"""Built-in tools: ``list_dir``, ``read_file``, ``write_file`` and an opt-in ``shell``.

All paths are confined to the working directory. The shell tool is **not** a sandbox: it is off by
default, asks for confirmation before every command, runs in the working directory in its own
process group, and the whole group is killed on interrupt or timeout.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys

from .tools import ToolContext, ToolError, ToolRegistry, clip

MAX_READ_BYTES = 200_000


def add_file_tools(registry: ToolRegistry, *, writable: bool = True) -> ToolRegistry:
    """Register list_dir, read_file and (unless ``writable=False``) write_file."""

    @registry.tool
    def list_dir(path: str, ctx: ToolContext) -> str:
        """List the entries of a directory in the project. Use '.' for the project root."""
        p = ctx.resolve(path)
        if not p.is_dir():
            raise ToolError(f"{path!r} is not a directory")
        names = sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())
        return "\n".join(names) or "(empty directory)"

    @registry.tool
    def read_file(path: str, ctx: ToolContext) -> str:
        """Read a text file from the project. Paths are relative to the project root."""
        p = ctx.resolve(path)
        if not p.is_file():
            raise ToolError(f"{path!r} is not a file")
        with p.open("rb") as fh:
            data = fh.read(MAX_READ_BYTES + 1)
        text = data[:MAX_READ_BYTES].decode(errors="replace")
        if len(data) > MAX_READ_BYTES:
            text += f"\n[file truncated at {MAX_READ_BYTES} bytes]"
        return text

    if writable:

        @registry.tool
        def write_file(path: str, content: str, ctx: ToolContext) -> str:
            """Create or overwrite a text file in the project with the given content."""
            p = ctx.resolve(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
            return f"wrote {len(content)} characters to {path}"

    return registry


def add_shell_tool(
    registry: ToolRegistry,
    *,
    timeout: float = 120.0,
    require_confirmation: bool = True,
) -> ToolRegistry:
    """Register the ``shell`` tool. Only call this when the user opted in (``--allow-shell``)."""
    if sys.platform == "win32":  # pragma: no cover - process groups below are POSIX
        raise RuntimeError("the shell tool needs a POSIX system (Linux, macOS)")

    @registry.tool
    async def shell(command: str, ctx: ToolContext) -> str:
        """Run a shell command in the project directory and return its combined output."""
        if require_confirmation and not await ctx.confirm("shell", command):
            return "Not run: the user declined this command."
        return await run_shell(command, ctx, timeout)

    return registry


async def run_shell(command: str, ctx: ToolContext, timeout: float) -> str:
    """Run ``command`` with ``sh -c`` in ``ctx.workdir``. Kills the process group on cancel/timeout."""
    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=ctx.workdir,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,  # own process group, so killpg reaches grandchildren too
    )

    async def pump() -> int:
        assert proc.stdout is not None
        while chunk := await proc.stdout.read(4096):
            ctx.progress.write(chunk.decode(errors="replace"))
        return await proc.wait()

    try:
        code = await asyncio.wait_for(pump(), timeout)
    except asyncio.TimeoutError:
        _killpg(proc.pid)
        await proc.wait()
        return clip(f"{ctx.progress.text}\n[timed out after {timeout:g}s; process group killed]")
    except asyncio.CancelledError:
        _killpg(proc.pid)  # the whole group, not just the shell
        await proc.wait()
        raise
    return clip(f"{ctx.progress.text}\n[exit code {code}]")


def _killpg(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def default_registry(
    *,
    allow_shell: bool = False,
    shell_timeout: float = 120.0,
    shell_confirm: bool = True,
    writable: bool = True,
) -> ToolRegistry:
    """The registry the app uses: file tools, plus shell only when explicitly allowed."""
    reg = add_file_tools(ToolRegistry(), writable=writable)
    if allow_shell:
        add_shell_tool(reg, timeout=shell_timeout, require_confirmation=shell_confirm)
    return reg
