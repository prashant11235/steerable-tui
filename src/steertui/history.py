"""Conversation history that is friendly to the server's prompt cache.

llama-server reuses the KV cache for the longest common prefix between the new prompt and what
the slot already holds. So the history is **append-only**: earlier messages are never edited, a
cut reply is kept as it was streamed, and a steer is a new user message at the end.

The one unavoidable edit is truncation when the conversation outgrows the context window. Two
choices keep its cost down:

* The system prompt and the first task message are anchors and are always kept.
* The cut point is *sticky* and moves in big steps (down to ``low_water`` of the budget). Every
  request after a truncation shares the same new prefix, so the cache is rebuilt once, not on
  every request.

Token counts are estimated from characters and recalibrated from the prompt sizes the server
reports, so the estimate tracks the real tokenizer after the first request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class RequestView:
    """What to send for one request."""

    messages: list[dict]
    estimated_tokens: int
    newly_dropped: int  # messages hidden by this call (0 when nothing changed)
    hidden: int  # total messages hidden so far
    over_budget: bool  # even the minimal view does not fit


class History:
    def __init__(
        self,
        system: str,
        *,
        context_tokens: int = 8192,
        reserve_tokens: int = 1024,
        chars_per_token: float = 3.5,
        low_water: float = 0.6,
    ) -> None:
        self.system = system
        self.context_tokens = context_tokens
        self.reserve_tokens = reserve_tokens
        self.chars_per_token = chars_per_token
        self.low_water = low_water
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self._cut = 0  # index of the first visible message after the anchors (0 = nothing hidden)

    # -- list-like access -------------------------------------------------------------------
    def __iter__(self):
        return iter(self.messages)

    def __len__(self) -> int:
        return len(self.messages)

    def __getitem__(self, i):
        return self.messages[i]

    def append(self, message: dict) -> None:
        self.messages.append(message)

    def clear(self) -> None:
        self.messages = [{"role": "system", "content": self.system}]
        self._cut = 0

    # -- token accounting ---------------------------------------------------------------------
    @staticmethod
    def _chars(msgs: list[dict]) -> int:
        n = 0
        for m in msgs:
            n += len(m.get("content") or "") + 12  # role markers and template overhead
            for tc in m.get("tool_calls") or []:
                n += len(json.dumps(tc["function"]))
        return n

    def estimate(self, msgs: list[dict], extra_chars: int = 0) -> int:
        return int((self._chars(msgs) + extra_chars) / self.chars_per_token)

    def calibrate(self, sent: list[dict], actual_prompt_tokens: int | None, extra_chars: int = 0) -> None:
        """Update chars-per-token from a prompt size the server reported."""
        if not actual_prompt_tokens or actual_prompt_tokens < 32:
            return
        ratio = (self._chars(sent) + extra_chars) / actual_prompt_tokens
        if 1.0 <= ratio <= 8.0:
            self.chars_per_token = ratio

    @property
    def budget(self) -> int:
        return max(256, self.context_tokens - self.reserve_tokens)

    # -- truncation -----------------------------------------------------------------------------
    def _anchors(self) -> int:
        """Number of leading messages that are always kept: system + first user message."""
        return 2 if len(self.messages) > 1 and self.messages[1]["role"] == "user" else 1

    def _valid_cut(self, i: int) -> bool:
        # never start the visible window on a tool result (it must follow its assistant call)
        return i >= len(self.messages) or self.messages[i]["role"] != "tool"

    def _view(self, cut: int) -> list[dict]:
        a = self._anchors()
        if cut <= a:
            return list(self.messages)
        hidden = cut - a
        head = [dict(m) for m in self.messages[:a]]
        note = (
            f"\n\n[Note from the harness: {hidden} earlier message(s) of this session were removed "
            "to fit the context window. Re-read files if you need their contents again.]"
        )
        head[-1]["content"] = (head[-1].get("content") or "") + note
        return head + self.messages[cut:]

    def for_request(self, extra_chars: int = 0) -> RequestView:
        """Messages to send now, truncating the oldest middle messages if over budget.

        ``extra_chars`` accounts for what is sent besides messages (the tools array).
        """
        a = self._anchors()
        cut = max(self._cut, a)
        hidden_before = cut - a
        view = self._view(cut)
        est = self.estimate(view, extra_chars)
        if est > self.budget:
            target = self.budget * self.low_water
            last_start = self._last_group_start()
            new_cut = cut
            while new_cut < last_start:
                new_cut += 1
                while not self._valid_cut(new_cut) and new_cut < last_start:
                    new_cut += 1
                if self.estimate(self._view(new_cut), extra_chars) <= target:
                    break
            if new_cut > cut:
                self._cut = new_cut
                view = self._view(new_cut)
                est = self.estimate(view, extra_chars)
        hidden = max(0, max(self._cut, a) - a)
        return RequestView(view, est, hidden - hidden_before, hidden, est > self.budget)

    def _last_group_start(self) -> int:
        """Start of the newest message group that must stay (the last assistant call + results,
        or the last user message)."""
        i = len(self.messages) - 1
        while i > self._anchors() and self.messages[i]["role"] == "tool":
            i -= 1
        return max(i, self._anchors())
