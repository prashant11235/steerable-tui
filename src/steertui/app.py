"""The Textual front end. The input box is always focused and always accepts text.

Keys and commands:

=============  ============================================================
Enter          start a task when idle, otherwise steer the running task
Esc            interrupt: stop the stream / kill the running tool
/now TEXT      redirect: interrupt and send TEXT as the next message
/queue TEXT    follow-up: run TEXT after the current turn ends
/clear         clear the screen (and the conversation, when idle)
/quit          quit (also Ctrl+Q)
?  or  /help   show help (also F1)
=============  ============================================================
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, RichLog, Static

from .agent import Agent, AgentState
from .events import Event, EventKind

HELP_TEXT = """\
[b]steertui[/b]: steer a local model while it works

[b]Enter[/b]          start a task (idle) or [b]steer[/b] the running one.
               The steer lands at the next safe point: the stream is cut and
               replayed, or the running tool finishes and later calls are skipped.
[b]Esc[/b]            [b]interrupt[/b]: stop the stream and kill the running tool.
               Pending steers are delivered next.
[b]/now TEXT[/b]      [b]redirect[/b]: interrupt and send TEXT right away.
[b]/queue TEXT[/b]    [b]follow-up[/b]: run TEXT after the current turn ends.
[b]/clear[/b]         clear the screen; also forgets the conversation when idle.
[b]/quit[/b], Ctrl+Q  quit.
[b]?[/b], /help, F1   this help.

Press Esc, Enter or q to close."""


class HelpScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,enter,q,question_mark", "close", "Close")]
    DEFAULT_CSS = """
    HelpScreen { align: center middle; }
    #help { width: 84; height: auto; padding: 1 2; border: thick $primary; background: $surface; }
    """

    def compose(self) -> ComposeResult:
        yield Static(HELP_TEXT, id="help")

    def action_close(self) -> None:
        self.dismiss(None)


class ConfirmScreen(ModalScreen[bool]):
    """Asks before a tool with side effects (the shell) runs."""

    BINDINGS = [Binding("y", "answer(True)", "Yes"), Binding("n,escape", "answer(False)", "No")]
    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; }
    #confirm { width: 90; height: auto; padding: 1 2; border: thick $warning; background: $surface; }
    #confirm-action { margin: 1 0; color: $warning; }
    #confirm-buttons { height: auto; }
    #confirm-buttons Button { margin-right: 2; }
    """

    def __init__(self, tool: str, action: str) -> None:
        super().__init__()
        self.tool, self.action_text = tool, action

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm"):
            yield Label(f"The agent wants to run [b]{self.tool}[/b] in the working directory:")
            yield Static(Text(self.action_text), id="confirm-action")
            with Horizontal(id="confirm-buttons"):
                yield Button("Run it (y)", variant="warning", id="yes")
                yield Button("Decline (n / Esc)", variant="primary", id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_answer(self, value: bool) -> None:
        self.dismiss(value)


def _fmt_tokens(n: int | None) -> str:
    if n is None:
        return "?"
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class SteerApp(App):
    """Steerable agent TUI. Pass a ready :class:`~steertui.agent.Agent`."""

    TITLE = "steertui"
    CSS = """
    #main { height: 1fr; }
    #left { width: 2fr; }
    #log { height: 1fr; border: round $primary-darken-2; padding: 0 1; }
    #live { height: auto; max-height: 10; padding: 0 2; color: $text; }
    #tools-pane { width: 1fr; min-width: 30; border: round $secondary-darken-2; }
    #tools-title { padding: 0 1; color: $text-muted; text-style: bold; }
    #tools { height: 1fr; padding: 0 1; }
    #queue { height: auto; padding: 0 2; color: $warning; }
    #status { height: 1; padding: 0 1; background: $boost; color: $text-muted; }
    #box { border: tall $accent; }
    """
    BINDINGS = [
        Binding("escape", "interrupt", "Interrupt", priority=False),
        Binding("ctrl+q", "quit", "Quit"),
        Binding("f1", "help", "Help"),
        Binding("ctrl+l", "clear", "Clear"),
    ]

    def __init__(
        self,
        agent: Agent,
        *,
        model_label: str | None = None,
        install_confirm: bool = True,
        show_tools_panel: bool = True,
        initial_task: str | None = None,
    ) -> None:
        super().__init__()
        self.initial_task = initial_task
        self.agent = agent
        self.model_label = model_label
        self.show_tools_panel = show_tools_panel
        self.live = ""
        self.pending: list[str] = []
        self.queued: list[str] = []
        self.stats: dict[str, Any] = {}
        self._live_count = 0
        self._live_t0: float | None = None
        self._live_tok_s: float | None = None
        self._queue: asyncio.Queue[Event] | None = None
        self._ctx_warning = ""
        if install_confirm:
            agent.confirm = self.confirm

    # ------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        with Horizontal(id="main"):
            with Vertical(id="left"):
                yield RichLog(id="log", wrap=True, markup=False)
                yield Static("", id="live")
            if self.show_tools_panel:
                with Vertical(id="tools-pane"):
                    yield Static("Tool calls", id="tools-title")
                    yield RichLog(id="tools", wrap=True, markup=False)
        yield Static("", id="queue")
        yield Static("idle", id="status")
        yield Input(
            placeholder="Describe a task. Enter steers while it runs, Esc interrupts, ? help", id="box"
        )

    async def on_mount(self) -> None:
        self._queue = self.agent.bus.subscribe()
        self.query_one("#log", RichLog).write(
            Text(
                "Type a task and press Enter. While the agent works, Enter steers it, Esc interrupts, "
                "/now redirects, /queue adds a follow-up. ? for help.",
                style="dim",
            )
        )
        tools = ", ".join(self.agent.tools.names()) or "none"
        self.query_one("#log", RichLog).write(
            Text(f"workdir: {self.agent.workdir}   tools: {tools}", style="dim")
        )
        self.query_one(Input).focus()
        self.run_worker(self._pump(), exclusive=True, group="pump")
        self.run_worker(self._resolve_model(), group="model")
        self._refresh()
        if self.initial_task:
            self.agent.submit(self.initial_task)

    async def _resolve_model(self) -> None:
        from .factory import resolve_model

        try:
            await resolve_model(self.agent)
        except Exception as exc:  # pragma: no cover - only cosmetics depend on this
            self._log(Text(f"could not list models: {exc}", style="dim red"))
        self._refresh()

    # ------------------------------------------------------------------ input
    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        cmd, _, rest = text.partition(" ")
        if text in ("?", "/help"):
            self.action_help()
        elif cmd == "/now":
            if rest.strip():
                self.agent.submit(rest.strip(), "now")
        elif cmd == "/queue":
            if rest.strip():
                self.agent.submit(rest.strip(), "queue")
        elif text == "/clear":
            self.action_clear()
        elif text in ("/quit", "/exit"):
            self.exit()
        elif cmd.startswith("/") and len(cmd) > 1 and " " not in cmd and cmd.isascii() and cmd[1:].isalpha():
            self._log(Text(f"unknown command {cmd}. Type ? for help.", style="red"))
        else:
            self.agent.submit(text, "steer")
        self._refresh()

    def action_interrupt(self) -> None:
        if self.agent.busy:
            self.agent.interrupt()

    def action_help(self) -> None:
        if not isinstance(self.screen, HelpScreen):
            self.push_screen(HelpScreen(), callback=lambda _: self._refocus())

    def action_clear(self) -> None:
        self.query_one("#log", RichLog).clear()
        if self.show_tools_panel:
            self.query_one("#tools", RichLog).clear()
        if self.agent.clear():
            self._log(Text("conversation cleared", style="dim"))
            self.stats = {}
        else:
            self._log(
                Text(
                    "screen cleared; the conversation is kept while the agent works (Esc first to stop it)",
                    style="dim",
                )
            )
        self._refresh()

    def _refocus(self) -> None:
        self.query_one(Input).focus()

    async def confirm(self, tool: str, action: str) -> bool:
        """Confirm callback installed on the agent: a modal yes/no dialog."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        screen = ConfirmScreen(tool, action)

        def done(result: bool | None) -> None:
            if not fut.done():
                fut.set_result(bool(result))
            self._refocus()

        self.push_screen(screen, callback=done)
        try:
            return await fut
        except asyncio.CancelledError:  # the user pressed Esc on the main screen, or /now
            if self.screen is screen:
                self.pop_screen()
                self._refocus()
            raise

    # ------------------------------------------------------------------ agent events
    async def _pump(self) -> None:
        assert self._queue is not None
        while True:
            ev = await self._queue.get()
            try:
                self.handle_event(ev)
            except NoMatches:  # the app is shutting down and its widgets are gone
                return
            except Exception as exc:  # pragma: no cover - never let the UI loop die
                try:
                    self._log(Text(f"UI error handling {ev.kind}: {exc}", style="red"))
                except NoMatches:
                    return

    def _log(self, text: Text) -> None:
        self.query_one("#log", RichLog).write(text)

    def _tool_log(self, text: Text) -> None:
        if self.show_tools_panel:
            self.query_one("#tools", RichLog).write(text)
        else:
            self._log(text)

    def handle_event(self, ev: Event) -> None:
        d = ev.data
        k = ev.kind
        if k == EventKind.TEXT:
            if self._live_t0 is None:
                self._live_t0 = time.monotonic()
            self._live_count += 1
            el = time.monotonic() - self._live_t0
            if self._live_count > 1 and el > 0.2:
                self._live_tok_s = (self._live_count - 1) / el
            self.live += d
            self.query_one("#live", Static).update(Text(self.live, style="cyan"))
        elif k == EventKind.ASSISTANT_DONE:
            if d["text"]:
                self._log(
                    Text("assistant: ", style="bold cyan")
                    + Text(d["text"].strip() + ("  [cut]" if d["cut"] else ""), style="cyan")
                )
            self.live = ""
            self._live_count, self._live_t0 = 0, None
            self.query_one("#live", Static).update("")
        elif k == EventKind.USER:
            label = "you" if d["first"] else "you (steer)"
            for t in d["texts"]:
                self._log(Text(f"{label}: {t}", style="bold green"))
            if not d["first"]:
                self.pending = self.pending[len(d["texts"]) :]
            elif d["texts"][0] in self.queued:
                self.queued.remove(d["texts"][0])
        elif k == EventKind.STEER_PENDING:
            self.pending.append(d)
        elif k == EventKind.QUEUED:
            self.queued.append(d)
        elif k == EventKind.TOOL_START:
            self._tool_log(Text(f"> {d['name']}({d['args']})", style="yellow"))
            if self.show_tools_panel:
                self._log(Text(f"  > {d['name']}({_short(d['args'], 80)})", style="yellow"))
        elif k == EventKind.TOOL_RESULT:
            style = "red" if d.get("error") else "dim"
            self._tool_log(Text("  " + _short(d["result"].strip(), 600).replace("\n", "\n  "), style=style))
        elif k == EventKind.TOOL_SKIPPED:
            msg = f"> {d['name']} skipped: a steer arrived first"
            self._tool_log(Text(msg, style="dim yellow"))
            self._log(Text("  " + msg, style="dim yellow"))
        elif k == EventKind.INTERRUPTED:
            self._log(Text(f"  [interrupted while {'tool' if d == 'tool' else 'model'}]", style="bold red"))
        elif k == EventKind.TIMINGS:
            self.stats = d
            self._live_tok_s = None
        elif k == EventKind.CONTEXT_TRUNCATED:
            self._ctx_warning = f"ctx trimmed ({d['hidden']} msgs hidden)"
            self._log(
                Text(
                    f"warning: context window nearly full; hid {d['dropped']} older "
                    f"message(s) (~{d['estimated_tokens']}/{d['budget']} tokens)",
                    style="bold yellow",
                )
            )
        elif k == EventKind.WARNING:
            self._log(Text(f"warning: {d}", style="bold yellow"))
        elif k == EventKind.ERROR:
            self._log(Text(f"error: {d}", style="bold red"))
        elif k == EventKind.TURN_END and self.agent.state is AgentState.IDLE:
            self.pending.clear()
        self._refresh()

    def _refresh(self) -> None:
        lines = [f"pending steer (lands at the next step): {t}" for t in self.pending]
        lines += [f"queued for after this turn: {t}" for t in self.queued]
        self.query_one("#queue", Static).update(Text("\n".join(lines)))
        self.query_one("#status", Static).update(self.status_text())

    def status_text(self) -> Text:
        state = self.agent.state.value
        color = {"idle": "green", "sampling": "cyan", "tools": "yellow"}.get(state, "white")
        model = self.model_label or getattr(self.agent.backend, "model", "") or "?"
        tok_s = self._live_tok_s if self._live_tok_s is not None else self.stats.get("tok_s")
        parts = [Text(f"● {state}", style=f"bold {color}"), Text(f"model {model}")]
        parts.append(Text(f"{tok_s:.1f} tok/s" if tok_s else "-- tok/s"))
        if "cache_n" in self.stats:
            parts.append(
                Text(f"cache {self.stats['cache_n']} reused / {self.stats.get('prompt_n', '?')} new")
            )
        if self.stats.get("prompt_tokens"):
            parts.append(
                Text(
                    f"ctx {_fmt_tokens(self.stats['prompt_tokens'])}/"
                    f"{_fmt_tokens(self.agent.history.context_tokens)}"
                )
            )
        if self.pending or self.queued:
            parts.append(Text(f"steers {len(self.pending)} queued {len(self.queued)}", style="bold yellow"))
        if self._ctx_warning:
            parts.append(Text(self._ctx_warning, style="yellow"))
        parts.append(Text("? help", style="dim"))
        return Text("  │  ").join(parts)


def _short(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"
