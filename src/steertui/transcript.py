"""Session transcripts as JSON Lines.

Each line is ``{"ts": <unix time>, "kind": <event kind>, "data": ...}``. Every message appended to
the history appears as a ``message`` record, so the full conversation the model saw can be rebuilt
from the file. Streaming ``text`` deltas and ``tool_progress`` chunks are skipped (the complete
text arrives in ``assistant_done`` and ``tool_result``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import IO, Any

from .events import Event, EventKind

SKIP = {EventKind.TEXT, EventKind.TOOL_PROGRESS}


def default_transcript_path(directory: str | Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return Path(directory).expanduser() / f"session-{stamp}.jsonl"


class TranscriptWriter:
    """An :class:`~steertui.events.EventBus` listener that appends events to a JSONL file."""

    def __init__(self, path: str | Path, meta: dict[str, Any] | None = None) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: IO[str] | None = self.path.open("a", encoding="utf-8")
        if meta is not None:
            self._write({"ts": time.time(), "kind": "session", "data": meta})

    def __call__(self, ev: Event) -> None:
        if ev.kind in SKIP or self._fh is None:
            return
        self._write({"ts": ev.ts, "kind": ev.kind, "data": ev.data})

    def _write(self, rec: dict) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def load_transcript(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def messages_from_transcript(path: str | Path) -> list[dict]:
    """The messages recorded in a transcript, in order (``/clear`` starts a new list)."""
    msgs: list[dict] = []
    for rec in load_transcript(path):
        if rec["kind"] == EventKind.CLEARED:
            msgs = []
        elif rec["kind"] == EventKind.MESSAGE:
            msgs.append(rec["data"])
    return msgs
