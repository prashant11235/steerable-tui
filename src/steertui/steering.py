"""The steering queue: what happens to a message the user sends while the agent works.

==============  ===========================  ==================================================
Gesture         Method / mode                Where the text is injected
==============  ===========================  ==================================================
steer           ``submit(t)`` / ``"steer"``  At the next boundary: before the next model call.
                                             A running tool finishes first; tool calls of the
                                             same reply that have not started are skipped with a
                                             "Not run" result. With ``preempt=True`` a streaming
                                             reply is cut, kept as partial text, and the request
                                             is replayed with the steer appended.
interrupt       ``interrupt()`` (Esc)        Nothing is added. The stream is closed and a running
                                             tool's process group is killed. Pending steers, if
                                             any, are delivered as the next step; otherwise the
                                             turn ends.
redirect        ``"now"`` (``/now t``)       interrupt + steer in one gesture: the work stops now
                                             and the text is the next user message.
follow-up       ``"queue"`` (``/queue t``)   After the turn ends, as a fresh user message without
                                             the steering frame. It starts a new turn.
==============  ===========================  ==================================================

When the agent is idle, every mode simply starts a turn.

Steers are wrapped in a short frame telling the model that the message arrived mid-task and that
it overrides earlier plans. Several steers that pile up before a boundary are delivered together
in one user message, so the history stays valid (no two user messages in a row from one boundary).
"""

from __future__ import annotations

import asyncio
from collections import deque
from enum import Enum

STEER_FRAME = "[The user sent this while you were working. It overrides earlier plans where they conflict.]\n"


class SteerMode(str, Enum):
    STEER = "steer"
    REDIRECT = "now"
    FOLLOW_UP = "queue"

    @classmethod
    def parse(cls, mode: str | SteerMode) -> SteerMode:
        if isinstance(mode, SteerMode):
            return mode
        aliases = {
            "steer": cls.STEER,
            "now": cls.REDIRECT,
            "redirect": cls.REDIRECT,
            "queue": cls.FOLLOW_UP,
            "follow_up": cls.FOLLOW_UP,
            "followup": cls.FOLLOW_UP,
        }
        try:
            return aliases[mode]
        except KeyError:
            raise ValueError(f"unknown steering mode {mode!r}") from None


class SteeringQueue:
    """Pending steers and follow-ups, plus the events the agent loop races against.

    All methods are synchronous and never await, so they cannot interleave with the agent loop's
    checks on a single asyncio event loop. That is what makes the end-of-turn check race-free.
    """

    def __init__(self) -> None:
        self._steers: deque[str] = deque()
        self._followups: deque[str] = deque()
        self.steer_event = asyncio.Event()  # set while a steer is pending (used to preempt streams)
        self.interrupt_event = asyncio.Event()  # set by interrupt()/redirect

    # producers (UI side)
    def push_steer(self, text: str) -> None:
        self._steers.append(text)
        self.steer_event.set()

    def push_followup(self, text: str) -> None:
        self._followups.append(text)

    def request_interrupt(self) -> None:
        self.interrupt_event.set()

    # consumers (agent loop)
    @property
    def has_steers(self) -> bool:
        return bool(self._steers)

    @property
    def has_followups(self) -> bool:
        return bool(self._followups)

    def drain_steers(self) -> list[str]:
        out = list(self._steers)
        self._steers.clear()
        self.steer_event.clear()
        return out

    def pop_followup(self) -> str:
        return self._followups.popleft()

    def pending(self) -> tuple[list[str], list[str]]:
        """(pending steers, queued follow-ups), for display."""
        return list(self._steers), list(self._followups)

    def reset_events(self) -> None:
        self.interrupt_event.clear()
        if not self._steers:
            self.steer_event.clear()

    def clear(self) -> None:
        self._steers.clear()
        self._followups.clear()
        self.steer_event.clear()
        self.interrupt_event.clear()

    @staticmethod
    def frame(texts: list[str]) -> str:
        return STEER_FRAME + "\n\n".join(texts)
