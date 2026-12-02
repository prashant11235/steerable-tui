"""Event bus, steering queue, history truncation, transcripts, config and CLI parsing."""

import asyncio
import json

import pytest

from steertui import Config, EventBus, History, SteeringQueue, SteerMode, load_config
from steertui.backend import OpenAICompatBackend, Partial
from steertui.cli import build_parser, config_from_args
from steertui.plugins import load_tool_plugin
from steertui.tools import ToolRegistry
from steertui.transcript import TranscriptWriter, load_transcript, messages_from_transcript


async def test_event_bus_fans_out_to_listeners_and_queues():
    bus = EventBus()
    seen = []
    remove = bus.on(lambda e: seen.append(e.kind))
    q1, q2 = bus.subscribe(), bus.subscribe()
    bus.on(lambda e: 1 / 0)  # a broken listener does not break emit
    bus.emit("a", 1)
    assert seen == ["a"]
    assert (await q1.get()).data == 1 and (await q2.get()).kind == "a"
    remove()
    bus.unsubscribe(q2)
    bus.emit("b")
    assert seen == ["a"] and q2.empty() and (await q1.get()).kind == "b"


def test_steer_mode_parsing():
    assert SteerMode.parse("now") is SteerMode.REDIRECT
    assert SteerMode.parse("redirect") is SteerMode.REDIRECT
    assert SteerMode.parse("follow_up") is SteerMode.FOLLOW_UP
    with pytest.raises(ValueError):
        SteerMode.parse("sideways")


async def test_steering_queue_semantics():
    q = SteeringQueue()
    q.push_steer("a")
    q.push_steer("b")
    q.push_followup("later")
    assert q.steer_event.is_set() and q.pending() == (["a", "b"], ["later"])
    assert q.drain_steers() == ["a", "b"]
    assert not q.steer_event.is_set() and not q.has_steers
    assert q.pop_followup() == "later"
    assert SteeringQueue.frame(["x", "y"]).endswith("x\n\ny")


def _filled_history(n_rounds=20, ctx=600):
    h = History("sys", context_tokens=ctx, reserve_tokens=100)
    h.append({"role": "user", "content": "the task"})
    for i in range(n_rounds):
        h.append(
            {
                "role": "assistant",
                "content": f"step {i} " + "w " * 20,
                "tool_calls": [
                    {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            }
        )
        h.append({"role": "tool", "tool_call_id": f"c{i}", "content": "out " * 30})
    return h


def test_history_truncation_is_sticky_and_valid():
    h = _filled_history()
    v1 = h.for_request()
    assert v1.newly_dropped > 0 and not v1.over_budget
    assert v1.messages[0]["content"] == "sys"
    assert v1.messages[1]["content"].startswith("the task")
    assert "removed to fit the context window" in v1.messages[1]["content"]
    assert v1.messages[2]["role"] == "assistant"
    assert v1.estimated_tokens <= h.budget
    # stays put while there is room: the next request shares the same prefix (cache friendly)
    h.append({"role": "user", "content": "short steer"})
    v2 = h.for_request()
    assert v2.newly_dropped == 0
    assert v2.messages[: len(v1.messages)] == v1.messages
    # the full history is untouched
    assert len(h) == 2 + 40 + 1


def test_history_without_pressure_sends_everything():
    h = History("sys", context_tokens=100000)
    h.append({"role": "user", "content": "hi"})
    v = h.for_request()
    assert v.messages == h.messages and v.hidden == 0


def test_history_calibrates_from_server_counts():
    h = _filled_history(5, ctx=100000)
    msgs = h.for_request().messages
    h.calibrate(msgs, actual_prompt_tokens=h._chars(msgs) // 2)
    assert h.chars_per_token == pytest.approx(2.0, rel=0.01)


def test_transcript_roundtrip(tmp_path):
    bus = EventBus()
    w = TranscriptWriter(tmp_path / "s.jsonl", meta={"model": "m"})
    bus.on(w)
    bus.emit("message", {"role": "user", "content": "hi"})
    bus.emit("text", "skipped delta")
    bus.emit("steer_pending", "go left")
    bus.emit("cleared")
    bus.emit("message", {"role": "user", "content": "again"})
    w.close()
    recs = load_transcript(tmp_path / "s.jsonl")
    assert [r["kind"] for r in recs] == ["session", "message", "steer_pending", "cleared", "message"]
    assert messages_from_transcript(tmp_path / "s.jsonl") == [{"role": "user", "content": "again"}]
    for line in (tmp_path / "s.jsonl").read_text().splitlines():
        json.loads(line)


def test_config_precedence(tmp_path):
    toml = tmp_path / "c.toml"
    toml.write_text(
        '[steertui]\nbase_url = "http://file/v1"\nmodel = "file-model"\n'
        "allow_shell = true\ncontext_tokens = 4096\n"
    )
    env = {"STEERTUI_MODEL": "env-model", "STEERTUI_PREEMPT": "false"}
    cfg = load_config({"base_url": "http://cli/v1"}, config_file=str(toml), env=env)
    assert cfg.base_url == "http://cli/v1"  # flag beats file
    assert cfg.model == "env-model"  # env beats file
    assert cfg.allow_shell is True and cfg.context_tokens == 4096  # from file
    assert cfg.preempt is False
    with pytest.raises(FileNotFoundError):
        load_config({}, config_file=str(tmp_path / "missing.toml"), env={})
    bad = tmp_path / "bad.toml"
    bad.write_text("nonsense = 1\n")
    with pytest.raises(ValueError):
        load_config({}, config_file=str(bad), env={})


def test_cli_only_passes_given_flags(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STEERTUI_MODEL", "from-env")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg, _args = config_from_args(
        ["--base-url", "http://x/v1", "--allow-shell", "--no-preempt", "--tools", "a.py", "--tools", "b.py"]
    )
    assert cfg.base_url == "http://x/v1" and cfg.model == "from-env"
    assert cfg.allow_shell is True and cfg.preempt is False and cfg.tools == ["a.py", "b.py"]
    assert Config().allow_shell is False
    assert "--headless" in build_parser().format_help()


def test_plugin_loading(tmp_path):
    f = tmp_path / "extra.py"
    f.write_text(
        "def register(registry):\n"
        "    @registry.tool\n"
        "    def shout(text: str) -> str:\n"
        "        '''Upper-case the text.'''\n"
        "        return text.upper()\n"
    )
    reg = ToolRegistry()
    load_tool_plugin(str(f), reg)
    assert reg.names() == ["shout"]


def test_partial_stats_prefers_server_numbers():
    p = Partial(timings={"predicted_per_second": 12.5, "predicted_n": 40, "cache_n": 100, "prompt_n": 20})
    s = p.stats()
    assert s["tok_s"] == 12.5 and s["prompt_tokens"] == 120 and s["cache_n"] == 100


def test_backend_payload_per_flavor():
    b = OpenAICompatBackend("http://h/v1/", "m", flavor="llama.cpp", max_tokens=64)
    p = b.build_payload([{"role": "user", "content": "x"}], [])
    assert p["cache_prompt"] is True and p["id_slot"] == 0 and p["max_tokens"] == 64
    assert "tools" not in p
    o = OpenAICompatBackend("http://h/v1", "m", flavor="ollama").build_payload([], [{"x": 1}])
    assert "cache_prompt" not in o and o["stream_options"] == {"include_usage": True}
    with pytest.raises(ValueError):
        OpenAICompatBackend(flavor="bogus")
    asyncio.run(b.aclose())
