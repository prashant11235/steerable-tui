"""The event bus between the agent loop and whoever is watching it (a TUI, a script, a transcript).

The agent never calls the UI. It emits small :class:`Event` objects. Two kinds of consumers exist:

* **listeners** are plain callables run synchronously inside :meth:`EventBus.emit`. Use them for
  things that must not lose events, such as the JSONL transcript writer.
* **subscribers** get their own :class:`asyncio.Queue` from :meth:`EventBus.subscribe`. Use them for
  UIs that consume events in their own task.

``emit`` never awaits, so emitting from the synchronous ``submit()`` path is safe.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


class EventKind:
    """String constants for every event the agent emits. ``data`` is described next to each one."""

    TURN_START = "turn_start"  # None
    TURN_END = "turn_end"  # None
    STATE = "state"  # {"old": str, "new": str}
    USER = "user"  # {"texts": [str], "first": bool}  first=False means it arrived as a steer
    MESSAGE = "message"  # the dict appended to the history (for transcripts)
    TEXT = "text"  # str, one streamed content delta
    ASSISTANT_DONE = "assistant_done"  # {"text": str, "cut": bool, "tool_calls": [..]}
    TIMINGS = "timings"  # {"tok_s", "predicted_n", "cache_n", "prompt_n", "prompt_tokens", ...}
    STEER_PENDING = "steer_pending"  # str
    QUEUED = "queued"  # str (follow-up waiting for the end of the turn)
    TOOL_START = "tool_start"  # {"id", "name", "args"}
    TOOL_PROGRESS = "tool_progress"  # {"id", "name", "text"}  incremental output (shell)
    TOOL_RESULT = "tool_result"  # {"id", "name", "result", "error": bool}
    TOOL_SKIPPED = "tool_skipped"  # {"id", "name", "reason"}
    INTERRUPTED = "interrupted"  # "model" | "tool"
    CONTEXT_TRUNCATED = "context_truncated"  # {"dropped": int, "estimated_tokens": int, "budget": int}
    WARNING = "warning"  # str
    ERROR = "error"  # str
    CLEARED = "cleared"  # None


@dataclass
class Event:
    """One thing that happened in the agent."""

    kind: str
    data: Any = None
    ts: float = field(default_factory=time.time)


Listener = Callable[[Event], None]


class EventBus:
    """Fan-out of agent events to synchronous listeners and asyncio queue subscribers."""

    def __init__(self) -> None:
        self._listeners: list[Listener] = []
        self._queues: list[asyncio.Queue[Event]] = []

    def on(self, listener: Listener) -> Callable[[], None]:
        """Register a synchronous listener. Returns a function that removes it."""
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener) if listener in self._listeners else None

    def subscribe(self, maxsize: int = 0) -> asyncio.Queue[Event]:
        """Return a new queue that receives every event emitted from now on."""
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize)
        self._queues.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[Event]) -> None:
        if q in self._queues:
            self._queues.remove(q)

    def emit(self, kind: str, data: Any = None) -> Event:
        ev = Event(kind, data)
        for listener in list(self._listeners):
            try:
                listener(ev)
            except Exception:  # a broken listener must not break the agent
                log.exception("event listener failed on %s", kind)
        for q in list(self._queues):
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                log.warning("dropping %s event: subscriber queue is full", kind)
        return ev
