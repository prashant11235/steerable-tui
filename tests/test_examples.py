"""The examples run against the stub server."""

import asyncio
import os
import sys
from pathlib import Path

from aiohttp.test_utils import TestServer

from steertui import ToolRegistry
from steertui.plugins import load_tool_plugin
from steertui.stub import make_app

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


async def test_headless_minimal_example_runs_and_steers(tmp_path):
    (tmp_path / "notes.txt").write_text("a\nb\n")
    server = TestServer(make_app(tps=500, prefill_ms=0.2, sleep=0.1))
    await server.start_server()
    try:
        env = dict(os.environ, STEERTUI_BASE_URL=str(server.make_url("/v1")))
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(EXAMPLES / "headless_minimal.py"),
            cwd=tmp_path,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), 30)
    finally:
        await server.close()
    text = out.decode()
    assert proc.returncode == 0, text
    assert "Only look at Python files." in text  # the steer was delivered
    assert "Understood" in text


def test_plugin_example_registers_tools(tmp_path):
    reg = ToolRegistry()
    load_tool_plugin(str(EXAMPLES / "my_tools.py"), reg)
    assert reg.names() == ["grep", "git_status"]
    assert reg.specs()[0]["function"]["parameters"]["required"] == ["pattern"]


async def test_cli_headless_against_stub(tmp_path):
    (tmp_path / "notes.txt").write_text("x\n")
    server = TestServer(make_app(tps=500, prefill_ms=0.2, sleep=0.1))
    await server.start_server()
    try:
        transcript = tmp_path / "t.jsonl"
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "steertui",
            "--headless",
            "--base-url",
            str(server.make_url("/v1")),
            "--workdir",
            str(tmp_path),
            "--transcript",
            str(transcript),
            "--task",
            "Run the build.",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), 30)
    finally:
        await server.close()
    text = out.decode()
    assert proc.returncode == 0, text
    assert "All steps finished" in text
    from steertui import messages_from_transcript

    msgs = messages_from_transcript(transcript)
    assert msgs[0]["role"] == "system" and msgs[1]["content"] == "Run the build."
    assert msgs[-1]["role"] == "assistant"
