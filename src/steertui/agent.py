"""The agent loop: an explicit state machine that samples the model, runs tools, and lets the
user steer it at well-defined points.

States and transitions (anything else raises :class:`InvalidTransition`)::

    IDLE ──submit──▶ SAMPLING ──reply with tool calls──▶ RUNNING_TOOLS
                       ▲  │ ◀─────all calls finished, skipped or cancelled──┘
                       │  ├─steer cut the stream / steer pending at end──▶ SAMPLING (replay)
                       │  └─reply done or interrupted, nothing pending──▶ IDLE
                       └──follow-up queued at end of turn (new turn)
    RUNNING_TOOLS ──interrupted, nothing pending──▶ IDLE

Concurrency model: everything runs on one asyncio event loop. :meth:`Agent.submit` and
:meth:`Agent.interrupt` are synchronous and never await, so the UI can call them at any time and
they cannot interleave with a check inside the loop. The final "anything pending?" test and the
transition to IDLE happen with no ``await`` in between, so a steer can never be stranded at the end
of a turn.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from .backend import Backend, Partial
from .events import EventBus, EventKind
from .history import History
from .steering import SteeringQueue, SteerMode
from .tools import ConfirmFn, Progress, ToolContext, ToolRegistry

T = TypeVar("T")

DEFAULT_SYSTEM_PROMPT = (
    "You are a coding agent working in a project directory. Use the tools to inspect and change "
    "it. All paths are relative to the project directory; use '.' for the project root. "
    "The user may send new messages while you work. Treat the latest message as the current "
    "instruction, and drop plans that it contradicts. When the task is done, answer briefly "
    "without calling tools."
)


class AgentState(str, Enum):
    IDLE = "idle"
    SAMPLING = "sampling"
    RUNNING_TOOLS = "tools"


TRANSITIONS: dict[AgentState, set[AgentState]] = {
    AgentState.IDLE: {AgentState.SAMPLING},
    AgentState.SAMPLING: {AgentState.SAMPLING, AgentState.RUNNING_TOOLS, AgentState.IDLE},
    AgentState.RUNNING_TOOLS: {AgentState.SAMPLING, AgentState.IDLE},
}


class InvalidTransition(RuntimeError):
    pass


async def _auto_deny(name: str, action: str) -> bool:
    return False


class Agent:
    """A steerable tool-using agent.

    Args:
        backend: the model server adapter.
        tools: the tool registry offered to the model.
        bus: event bus; a new one is created if omitted (``agent.bus``).
        workdir: directory the tools operate in.
        preempt: if True, a steer cuts a streaming reply instead of waiting for it to finish.
        confirm: async callback ``(tool, action) -> bool`` for tools that ask before acting
            (the shell tool). The default denies.
        max_steps: safety stop for runaway loops (model calls per turn).
    """

    def __init__(
        self,
        backend: Backend,
        tools: ToolRegistry,
        bus: EventBus | None = None,
        *,
        workdir: str | Path = ".",
        system: str = DEFAULT_SYSTEM_PROMPT,
        preempt: bool = True,
        confirm: ConfirmFn | None = None,
        context_tokens: int = 8192,
        reserve_tokens: int = 1024,
        max_steps: int = 50,
    ) -> None:
        self.backend = backend
        self.tools = tools
        self.bus = bus or EventBus()
        self.workdir = Path(workdir).expanduser().resolve()
        self.preempt = preempt
        self.confirm: ConfirmFn = confirm or _auto_deny
        self.max_steps = max_steps
        self.history = History(system, context_tokens=context_tokens, reserve_tokens=reserve_tokens)
        self.queue = SteeringQueue()
        self.state = AgentState.IDLE
        self.last_stats: dict[str, Any] = {}
        self._task: asyncio.Task | None = None

    # ================================================================ UI-facing API (sync)
    def submit(self, text: str, mode: str | SteerMode = SteerMode.STEER) -> None:
        """Send a user message. Starts a turn when idle; otherwise steer / redirect / queue it.

        See :mod:`steertui.steering` for the exact semantics of each mode.
        """
        mode = SteerMode.parse(mode)
        if self.state is AgentState.IDLE:
            # Claim the agent before the task runs its first line, so a second submit in the
            # same tick becomes a steer instead of a second turn.
            self._set_state(AgentState.SAMPLING)
            self._task = asyncio.get_running_loop().create_task(self._worker(text))
        elif mode is SteerMode.FOLLOW_UP:
            self.queue.push_followup(text)
            self.bus.emit(EventKind.QUEUED, text)
        else:
            self.queue.push_steer(text)
            self.bus.emit(EventKind.STEER_PENDING, text)
            if mode is SteerMode.REDIRECT:
                self.queue.request_interrupt()

    def steer(self, text: str) -> None:
        self.submit(text, SteerMode.STEER)

    def redirect(self, text: str) -> None:
        self.submit(text, SteerMode.REDIRECT)

    def follow_up(self, text: str) -> None:
        self.submit(text, SteerMode.FOLLOW_UP)

    def interrupt(self) -> None:
        """Stop the stream and any running tool now. Pending steers go out as the next step."""
        if self.state is not AgentState.IDLE:
            self.queue.request_interrupt()

    def clear(self) -> bool:
        """Forget the conversation. Only allowed while idle; returns False otherwise."""
        if self.state is not AgentState.IDLE:
            return False
        self.history.clear()
        self.queue.clear()
        self.bus.emit(EventKind.CLEARED)
        return True

    @property
    def busy(self) -> bool:
        return self.state is not AgentState.IDLE

    async def wait_idle(self) -> None:
        while self._task and not self._task.done():
            await asyncio.shield(self._task)

    async def run(self, text: str) -> str:
        """Headless helper: start a task, wait for the turn to end, return the last reply."""
        self.submit(text)
        await self.wait_idle()
        for m in reversed(self.history.messages):
            if m["role"] == "assistant" and m.get("content"):
                return m["content"]
        return ""

    async def aclose(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        await self.backend.aclose()

    # ================================================================ state machine
    def _set_state(self, new: AgentState) -> None:
        old = self.state
        if new not in TRANSITIONS[old]:
            raise InvalidTransition(f"{old.value} -> {new.value}")
        self.state = new
        if old is not new:
            self.bus.emit(EventKind.STATE, {"old": old.value, "new": new.value})

    # ================================================================ the loop
    async def _worker(self, first: str) -> None:
        self.bus.emit(EventKind.TURN_START)
        self._add_user([first], first=True)
        try:
            while True:
                await self._run_steps()
                # No await between the emptiness checks in _run_steps and here, so nothing can
                # arrive between "nothing pending" and the decision to go idle.
                if not self.queue.has_followups:
                    break
                self._set_state(AgentState.SAMPLING)
                self.bus.emit(EventKind.TURN_END)
                self.bus.emit(EventKind.TURN_START)
                self._add_user([self.queue.pop_followup()], first=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # server down, bad response, bug in a listener...
            self.bus.emit(EventKind.ERROR, f"{type(exc).__name__}: {exc}")
        finally:
            self.queue.reset_events()
            self._set_state(AgentState.IDLE)
            self.bus.emit(EventKind.TURN_END)

    async def _run_steps(self) -> None:
        steps = 0
        while True:
            if self.queue.has_steers:  # the delivery point for steers
                self._add_user(self.queue.drain_steers(), first=False)
            steps += 1
            if steps > self.max_steps:
                self.bus.emit(EventKind.WARNING, f"stopped after {self.max_steps} model calls")
                return

            # ---- sample
            self._set_state(AgentState.SAMPLING)
            part = Partial()
            cut = [self.queue.interrupt_event]
            if self.preempt:
                cut.append(self.queue.steer_event)
            messages = self._prepare_request()
            fired, _ = await self._race(
                self.backend.stream(
                    messages,
                    self.tools.specs(),
                    part,
                    on_text=lambda t: self.bus.emit(EventKind.TEXT, t),
                ),
                *cut,
            )
            calls = part.complete_calls() if fired is None else []  # a cut reply's calls are unusable
            if part.text or calls:
                msg: dict = {"role": "assistant", "content": part.text}
                if calls:
                    msg["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["args"] or "{}"},
                        }
                        for c in calls
                    ]
                self._append(msg)
            self.bus.emit(
                EventKind.ASSISTANT_DONE,
                {
                    "text": part.text,
                    "cut": fired is not None,
                    "tool_calls": [{"name": c["name"], "args": c["args"]} for c in calls],
                },
            )
            self._record_stats(part, messages)

            if fired is self.queue.interrupt_event:
                self.queue.interrupt_event.clear()
                self.bus.emit(EventKind.INTERRUPTED, "model")
                if self.queue.has_steers:
                    continue
                return
            if fired is self.queue.steer_event:  # preempted: replay with the steer appended
                continue

            # ---- tools
            if calls:
                self._set_state(AgentState.RUNNING_TOOLS)
                if await self._run_calls(calls):
                    self.bus.emit(EventKind.INTERRUPTED, "tool")
                    if self.queue.has_steers:
                        continue
                    return
                continue  # tool results go back to the model
            if self.queue.has_steers:  # reply finished, but the user spoke meanwhile
                continue
            return  # nothing pending: the turn is over

    async def _run_calls(self, calls: list[dict]) -> bool:
        """Run tool calls one at a time. Returns True if the user interrupted."""
        interrupted = False
        for c in calls:
            if interrupted:
                self._tool_msg(c, "Not run: the user interrupted the task.")
                continue
            if self.queue.has_steers:
                self._tool_msg(
                    c,
                    "Not run: the user sent a new message before this call started. "
                    "Re-issue it if it is still needed.",
                )
                self.bus.emit(EventKind.TOOL_SKIPPED, {"id": c["id"], "name": c["name"], "reason": "steer"})
                continue
            self.bus.emit(EventKind.TOOL_START, {"id": c["id"], "name": c["name"], "args": c["args"]})
            progress = Progress(
                on_write=lambda chunk, c=c: self.bus.emit(
                    EventKind.TOOL_PROGRESS, {"id": c["id"], "name": c["name"], "text": chunk}
                )
            )
            ctx = ToolContext(self.workdir, progress, self.confirm, c["id"])
            error = False
            try:
                args = json.loads(c["args"] or "{}")
                fired, value = await self._race(
                    self.tools.run(c["name"], args, ctx), self.queue.interrupt_event
                )
                if fired is None:
                    result = value
                else:
                    interrupted = True
                    self.queue.interrupt_event.clear()
                    result = "Cancelled by the user while running." + (
                        f" Output so far:\n{progress.text}" if progress.text else ""
                    )
            except json.JSONDecodeError as exc:
                error = True
                result = f"Error: the arguments were not valid JSON ({exc}). Arguments: {c['args']!r}"
            except Exception as exc:  # unknown tool, bad args, path outside root, tool bug...
                error = True
                result = f"Error: {type(exc).__name__}: {exc}"
            self._tool_msg(c, result)
            self.bus.emit(
                EventKind.TOOL_RESULT, {"id": c["id"], "name": c["name"], "result": result, "error": error}
            )
        return interrupted

    # ================================================================ helpers
    def _prepare_request(self) -> list[dict]:
        extra = len(json.dumps(self.tools.specs()))
        view = self.history.for_request(extra_chars=extra)
        if view.newly_dropped:
            self.bus.emit(
                EventKind.CONTEXT_TRUNCATED,
                {
                    "dropped": view.newly_dropped,
                    "hidden": view.hidden,
                    "estimated_tokens": view.estimated_tokens,
                    "budget": self.history.budget,
                },
            )
        if view.over_budget:
            self.bus.emit(
                EventKind.WARNING,
                f"prompt (~{view.estimated_tokens} tokens) may exceed the context budget "
                f"({self.history.budget}); the latest messages alone are too large",
            )
        self._extra_chars = extra
        return view.messages

    def _record_stats(self, part: Partial, sent: list[dict]) -> None:
        stats = part.stats()
        stats["context_tokens"] = self.history.context_tokens
        if part.timings or part.usage:
            self.history.calibrate(sent, stats.get("prompt_tokens"), getattr(self, "_extra_chars", 0))
        if part.n_deltas or part.timings or part.usage:
            self.last_stats = stats
            self.bus.emit(EventKind.TIMINGS, stats)

    def _append(self, msg: dict) -> None:
        self.history.append(msg)
        self.bus.emit(EventKind.MESSAGE, msg)

    def _tool_msg(self, call: dict, content: str) -> None:
        self._append({"role": "tool", "tool_call_id": call["id"], "content": content})

    def _add_user(self, texts: list[str], first: bool) -> None:
        if len(self.history) == 1:
            self.bus.emit(EventKind.MESSAGE, self.history[0])  # system prompt, for transcripts
        body = "\n\n".join(texts) if first else SteeringQueue.frame(texts)
        self._append({"role": "user", "content": body})
        self.bus.emit(EventKind.USER, {"texts": texts, "first": first})

    async def _race(
        self, coro: Awaitable[T], *events: asyncio.Event
    ) -> tuple[asyncio.Event | None, T | None]:
        """Run ``coro`` until it finishes or one of ``events`` is set.

        Returns ``(None, result)`` on completion, or ``(event, None)`` after cancelling ``coro``.
        Cancelling closes the HTTP stream or kills the subprocess.
        """
        work = asyncio.ensure_future(coro)
        waiters = [asyncio.ensure_future(e.wait()) for e in events]
        try:
            await asyncio.wait([work, *waiters], return_when=asyncio.FIRST_COMPLETED)
            if work.done():
                return None, work.result()  # re-raises errors from the work
            work.cancel()
            try:
                await work
            except asyncio.CancelledError:
                pass
            return next(e for e, w in zip(events, waiters) if w.done()), None
        finally:
            for w in waiters:
                w.cancel()
            if not work.done():  # we were cancelled ourselves
                work.cancel()


def make_confirm(fn: Callable[[str, str], bool]) -> ConfirmFn:
    """Wrap a blocking yes/no function (e.g. ``input()``) as an async confirm callback."""

    async def confirm(name: str, action: str) -> bool:
        return await asyncio.to_thread(fn, name, action)

    return confirm
