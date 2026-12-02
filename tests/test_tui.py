"""Textual pilot tests: the TUI driven by simulated key presses against the stub server."""

import asyncio
import os
from pathlib import Path

from aiohttp.test_utils import TestServer
from textual.widgets import Input

from steertui import Agent, EventBus, OpenAICompatBackend
from steertui.app import ConfirmScreen, HelpScreen, SteerApp
from steertui.builtin_tools import default_registry
from steertui.stub import make_app


async def wait_until(pred, timeout=30.0):
    async def go():
        while not pred():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(go(), timeout)


async def send(pilot, app, text):
    """Put a line in the input box and press Enter (faster than typing it key by key)."""
    app.query_one(Input).value = text
    await pilot.press("enter")


def log_text(app, wid="#log") -> str:
    return "\n".join(line.text for line in app.query_one(wid).lines)


def static_text(app, wid) -> str:
    return str(app.query_one(wid).render())


class Harness:
    def __init__(self, tmp_path, allow_shell=True, confirm_auto=True, **kw):
        self.tmp_path, self.kw = tmp_path, kw
        self.allow_shell, self.confirm_auto = allow_shell, confirm_auto

    async def __aenter__(self):
        (self.tmp_path / "notes.txt").write_text("hello\n")
        self.server = TestServer(make_app(**self.kw))
        await self.server.start_server()
        self.backend = OpenAICompatBackend(str(self.server.make_url("/v1")), "")
        self.agent = Agent(
            self.backend, default_registry(allow_shell=self.allow_shell), EventBus(), workdir=self.tmp_path
        )
        self.app = SteerApp(self.agent, install_confirm=not self.confirm_auto)
        if self.confirm_auto:

            async def yes(name, action):
                return True

            self.agent.confirm = yes
        return self

    async def __aexit__(self, *exc):
        await self.backend.aclose()
        await self.server.close()


def shot(app, name):
    d = os.environ.get("SHOT_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        app.save_screenshot(name, d)


async def test_typing_while_the_agent_works_steers_it(tmp_path):
    async with Harness(tmp_path, tps=300, prefill_ms=0.5, sleep=1.5) as h:
        app, agent = h.app, h.agent
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press(*"Run the build.", "enter")
            await wait_until(lambda: "shell(" in log_text(app, "#tools"))
            # the input box still has focus and accepts text while the tool runs
            assert app.query_one(Input).has_focus
            await pilot.press(*"Use staging.", "enter")
            await pilot.pause(0.1)
            assert "pending steer" in static_text(app, "#queue")
            assert "steers 1" in static_text(app, "#status")
            shot(app, "tui-pending-steer.svg")
            await wait_until(lambda: agent.state.value == "idle" and "Understood" in log_text(app))
            text = log_text(app)
            assert "you (steer): Use staging." in text
            assert "skipped" in text
            assert static_text(app, "#queue").strip() == ""
            status = static_text(app, "#status")
            assert "idle" in status and "stub-model" in status and "tok/s" in status
            assert "-- tok/s" not in status
            shot(app, "tui-steer-landed.svg")


async def test_escape_interrupts_a_running_tool(tmp_path):
    async with Harness(tmp_path, tps=300, prefill_ms=0.5, sleep=30) as h:
        app = h.app
        async with app.run_test(size=(140, 40)) as pilot:
            await send(pilot, app, "Run the build.")
            await wait_until(lambda: "shell(" in log_text(h.app, "#tools"))
            await pilot.press("escape")
            await wait_until(lambda: h.agent.state.value == "idle", timeout=5)
            assert "[interrupted while tool]" in log_text(h.app)


async def test_now_redirects_and_queue_shows_in_indicator(tmp_path):
    async with Harness(tmp_path, tps=300, prefill_ms=0.5, sleep=4) as h:
        app, agent = h.app, h.agent
        async with app.run_test(size=(140, 40)) as pilot:
            await send(pilot, app, "Run the build.")
            await wait_until(lambda: "shell(" in log_text(app, "#tools"))
            await send(pilot, app, "/queue Then summarise.")
            await pilot.pause(0.1)
            assert "queued for after this turn: Then summarise." in static_text(app, "#queue")
            await wait_until(lambda: "you: Then summarise." in log_text(app))
            await wait_until(lambda: agent.state.value == "idle")
            assert static_text(app, "#queue").strip() == ""
            assert "build ok" in log_text(app, "#tools")  # the follow-up did not cut the build

            await send(pilot, app, "/clear")
            await send(pilot, app, "Run the build.")
            await wait_until(lambda: "shell(" in log_text(app, "#tools"))
            await send(pilot, app, "/now Say hello.")
            await wait_until(lambda: agent.state.value == "idle", timeout=5)
            text = log_text(app)
            assert "you (steer): Say hello." in text
            assert "Understood" in text.split("you (steer): Say hello.")[-1]


async def test_help_clear_and_quit_commands(tmp_path):
    async with Harness(tmp_path, tps=300, prefill_ms=0.5, sleep=0.1) as h:
        app, agent = h.app, h.agent
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("question_mark", "enter")
            await pilot.pause(0.1)
            assert isinstance(app.screen, HelpScreen)
            shot(app, "tui-help.svg")
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert not isinstance(app.screen, HelpScreen)
            assert app.query_one(Input).has_focus

            await send(pilot, app, "Run the build.")
            await wait_until(lambda: agent.state.value == "idle" and "All steps" in log_text(app))
            assert len(agent.history) > 2
            await send(pilot, app, "/clear")
            await pilot.pause(0.1)
            assert len(agent.history) == 1
            assert "conversation cleared" in log_text(app)
            await send(pilot, app, "/bogus")
            await pilot.pause(0.05)
            assert "unknown command /bogus" in log_text(app)
            await send(pilot, app, "/quit")
            await pilot.pause(0.1)
        assert app.return_code == 0


async def test_shell_confirmation_dialog(tmp_path):
    async with Harness(tmp_path, confirm_auto=False, tps=300, prefill_ms=0.5, sleep=0.2) as h:
        app, agent = h.app, h.agent
        async with app.run_test(size=(140, 40)) as pilot:
            await send(pilot, app, "Run the build.")
            await wait_until(lambda: isinstance(app.screen, ConfirmScreen))
            shot(app, "tui-confirm-shell.svg")
            await pilot.press("y")
            await wait_until(lambda: agent.state.value == "idle" and "All steps" in log_text(app))
            assert "build ok" in log_text(app, "#tools")
            assert app.query_one(Input).has_focus

            await send(pilot, app, "/clear")  # fresh conversation, so the stub plans again
            await send(pilot, app, "Run the build.")
            await wait_until(lambda: isinstance(app.screen, ConfirmScreen))
            await pilot.press("n")
            await wait_until(lambda: agent.state.value == "idle" and "All steps" in log_text(app))
            assert "declined" in log_text(app, "#tools")


async def test_escape_during_confirmation_declines(tmp_path):
    async with Harness(tmp_path, confirm_auto=False, tps=300, prefill_ms=0.5, sleep=0.2) as h:
        app, agent = h.app, h.agent
        async with app.run_test(size=(140, 40)) as pilot:
            await send(pilot, app, "Run the build.")
            await wait_until(lambda: isinstance(app.screen, ConfirmScreen))
            await pilot.press("escape")
            await wait_until(lambda: agent.state.value == "idle")
            assert not isinstance(app.screen, ConfirmScreen)
            assert "declined" in log_text(app, "#tools")
