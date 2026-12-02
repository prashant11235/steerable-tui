"""Tool registry, decorator API and built-in tools."""

import asyncio
import os
import subprocess
import time
from typing import Literal, Optional

import pytest

from steertui import Progress, ToolContext, ToolError, ToolRegistry, add_file_tools, add_shell_tool
from steertui.builtin_tools import default_registry


async def approve(name, action):
    return True


def ctx_for(path, confirm=approve):
    return ToolContext(path, Progress(), confirm)


def test_decorator_infers_schema_and_description():
    reg = ToolRegistry()

    @reg.tool
    def search(
        pattern: str,
        limit: int = 10,
        mode: Literal["a", "b"] = "a",
        tags: Optional[list[str]] = None,  # noqa: UP045 - Optional[...] is tested on purpose
        ctx: ToolContext = None,
    ) -> str:
        """Search the project for a pattern.

        Longer text that is not part of the description."""
        return pattern

    spec = reg.specs()[0]["function"]
    assert spec["name"] == "search"
    assert spec["description"] == "Search the project for a pattern."
    props = spec["parameters"]["properties"]
    assert props["pattern"] == {"type": "string"}
    assert props["limit"] == {"type": "integer"}
    assert props["mode"] == {"type": "string", "enum": ["a", "b"]}
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert "ctx" not in props
    assert spec["parameters"]["required"] == ["pattern"]


def test_decorator_with_overrides():
    reg = ToolRegistry()

    @reg.tool(
        name="add",
        description="Add numbers.",
        schema={"type": "object", "properties": {"a": {"type": "number"}}},
    )
    def _add(a):
        return a + 1

    assert reg.names() == ["add"]
    assert reg.specs()[0]["function"]["description"] == "Add numbers."


async def test_sync_and_async_tools_run_and_get_context(tmp_path):
    reg = ToolRegistry()

    @reg.tool
    def sync_tool(x: int) -> int:
        """Sync."""
        return x * 2

    @reg.tool
    async def async_tool(name: str, ctx: ToolContext) -> str:
        """Async."""
        ctx.progress.write("working")
        return f"{name} in {ctx.workdir.name}"

    ctx = ctx_for(tmp_path)
    assert await reg.run("sync_tool", {"x": 4}, ctx) == "8"
    assert await reg.run("async_tool", {"name": "n"}, ctx) == f"n in {tmp_path.name}"
    assert ctx.progress.text == "working"


async def test_bad_calls_raise_clear_errors(tmp_path):
    reg = add_file_tools(ToolRegistry())
    ctx = ctx_for(tmp_path)
    with pytest.raises(ToolError, match="unknown tool"):
        await reg.run("nope", {}, ctx)
    with pytest.raises(ToolError, match="outside the working directory"):
        await reg.run("read_file", {"path": "../../etc/passwd"}, ctx)
    with pytest.raises(ToolError, match="missing required"):
        await reg.run("read_file", {}, ctx)
    with pytest.raises(ToolError, match="unexpected argument"):
        await reg.run("read_file", {"path": "x", "bogus": 1}, ctx)
    with pytest.raises(ToolError, match="must be a JSON object"):
        await reg.run("read_file", ["x"], ctx)


async def test_file_tools(tmp_path):
    reg = add_file_tools(ToolRegistry())
    ctx = ctx_for(tmp_path)
    assert "wrote" in await reg.run("write_file", {"path": "a/b.txt", "content": "hi"}, ctx)
    assert (tmp_path / "a" / "b.txt").read_text() == "hi"
    assert await reg.run("read_file", {"path": "a/b.txt"}, ctx) == "hi"
    assert await reg.run("list_dir", {"path": "."}, ctx) == "a/"
    assert await reg.run("list_dir", {"path": "a"}, ctx) == "b.txt"
    with pytest.raises(ToolError):
        await reg.run("write_file", {"path": "/tmp/escape.txt", "content": "x"}, ctx)


async def test_symlink_escape_is_refused(tmp_path):
    (tmp_path / "proj").mkdir()
    (tmp_path / "secret.txt").write_text("s")
    os.symlink(tmp_path / "secret.txt", tmp_path / "proj" / "link.txt")
    reg = add_file_tools(ToolRegistry())
    with pytest.raises(ToolError):
        await reg.run("read_file", {"path": "link.txt"}, ctx_for(tmp_path / "proj"))


def test_readonly_and_shell_off_by_default():
    assert default_registry().names() == ["list_dir", "read_file", "write_file"]
    assert default_registry(writable=False).names() == ["list_dir", "read_file"]
    assert "shell" in default_registry(allow_shell=True)


async def test_results_are_clipped(tmp_path):
    reg = ToolRegistry(max_result_chars=50)

    @reg.tool
    def big() -> str:
        """Big."""
        return "x" * 500

    out = await reg.run("big", {}, ctx_for(tmp_path))
    assert out.startswith("x" * 50) and "450 more characters cut" in out


async def test_shell_runs_in_workdir_after_confirmation(tmp_path):
    reg = add_shell_tool(ToolRegistry())
    seen = []

    async def confirm(name, action):
        seen.append((name, action))
        return True

    out = await reg.run("shell", {"command": "pwd; echo hi"}, ctx_for(tmp_path, confirm))
    assert str(tmp_path) in out and "hi" in out and "[exit code 0]" in out
    assert seen == [("shell", "pwd; echo hi")]


async def test_shell_declined(tmp_path):
    reg = add_shell_tool(ToolRegistry())

    async def deny(name, action):
        return False

    out = await reg.run("shell", {"command": "touch made.txt"}, ctx_for(tmp_path, deny))
    assert "declined" in out
    assert not (tmp_path / "made.txt").exists()


async def test_shell_timeout_kills_the_process_group(tmp_path):
    reg = add_shell_tool(ToolRegistry(), timeout=0.5)
    t0 = time.monotonic()
    out = await reg.run(
        "shell", {"command": "echo start; (sleep 27.731 &) ; sleep 27.731"}, ctx_for(tmp_path)
    )
    assert time.monotonic() - t0 < 3
    assert "start" in out and "timed out" in out
    await asyncio.sleep(0.2)
    left = subprocess.run(["pgrep", "-f", "sleep 27.731"], capture_output=True, text=True).stdout
    assert left.strip() == ""


async def test_shell_cancel_kills_the_process_group(tmp_path):
    reg = add_shell_tool(ToolRegistry())
    ctx = ctx_for(tmp_path)
    task = asyncio.ensure_future(reg.run("shell", {"command": "echo started; sleep 31.337"}, ctx))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "started" in ctx.progress.text
    await asyncio.sleep(0.1)
    out = subprocess.run(["pgrep", "-f", "sleep 31.337"], capture_output=True, text=True).stdout
    assert out.strip() == ""
