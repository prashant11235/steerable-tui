"""Agent loop and steering semantics against the scripted stub server."""

import asyncio
import itertools
import time

import pytest

from conftest import check_history, contents
from steertui import AgentState, EventKind, InvalidTransition, Partial
from steertui.steering import STEER_FRAME


async def test_baseline_runs_three_model_calls(make_rig):
    rig = await make_rig()
    rig.agent.submit("Run the build.")
    await rig.finish()
    h = rig.agent.history
    check_history(h)
    assert len((await rig.stats())["requests"]) == 3
    assert any("build ok" in c for c in contents(h, "tool"))
    assert "All steps finished" in contents(h, "assistant")[-1]
    assert rig.agent.state is AgentState.IDLE


async def test_state_machine_transitions_are_explicit(make_rig):
    rig = await make_rig()
    rig.agent.submit("Run the build.")
    await rig.finish()
    states = [(e.data["old"], e.data["new"]) for e in rig.events if e.kind == EventKind.STATE]
    assert states[0] == ("idle", "sampling")  # emitted synchronously inside submit()
    assert states[1] == ("sampling", "tools")
    assert ("tools", "sampling") in states
    assert states[-1] == ("sampling", "idle")
    with pytest.raises(InvalidTransition):
        rig.agent._set_state(AgentState.RUNNING_TOOLS)  # idle -> tools is not allowed


async def test_steer_during_tool_lets_it_finish_and_skips_the_rest(make_rig):
    rig = await make_rig(sleep=1.0)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TOOL_START, lambda d: d["name"] == "shell")
    rig.agent.submit("Use the staging config.", "steer")
    await rig.finish()
    h = list(rig.agent.history)
    check_history(h)
    tools = contents(h, "tool")
    assert any("build ok" in c for c in tools), "running tool must be allowed to finish"
    assert any(c.startswith("Not run") for c in tools), "later calls must be skipped"
    assert contents(h, "user")[-1].startswith(STEER_FRAME)
    assert "staging config" in contents(h, "user")[-1]
    assert "Understood" in contents(h, "assistant")[-1]
    assert h[-2]["role"] == "user" and h[-3]["role"] == "tool"  # steer lands after all tool results
    assert EventKind.TOOL_SKIPPED in rig.kinds()


async def test_steer_while_streaming_cuts_the_stream_and_reuses_cache(make_rig):
    rig = await make_rig(tps=15)  # slow stream, so we can hit it mid-sentence
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TEXT)
    await rig.until(EventKind.TEXT)
    rig.agent.submit("Stop. Only list the files.")
    await rig.finish()
    h = list(rig.agent.history)
    check_history(h)
    done = [e.data for e in rig.events if e.kind == EventKind.ASSISTANT_DONE]
    assert done[0]["cut"] is True
    partial = contents(h, "assistant")[0]
    full = "I will list the project files first, then run the build and read the notes."
    assert 0 < len(partial) < len(full)
    reqs = (await rig.stats())["requests"]
    assert len(reqs) == 2
    # the replay shares the whole first prompt plus the partial reply with the cache
    assert reqs[1]["cache_n"] >= reqs[0]["prompt_n"] + 2
    assert reqs[1]["prompt_n"] < reqs[0]["prompt_n"]


async def test_without_preempt_a_steer_waits_for_the_stream_to_end(make_rig):
    rig = await make_rig(tps=100, preempt=False)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TEXT)
    rig.agent.submit("Actually only list the files.")
    await rig.finish()
    done = [e.data for e in rig.events if e.kind == EventKind.ASSISTANT_DONE]
    assert done[0]["cut"] is False
    # the first reply's tool (list_dir) was skipped because the steer was already pending
    assert any(c.startswith("Not run") for c in contents(rig.agent.history, "tool"))
    assert "Understood" in contents(rig.agent.history, "assistant")[-1]


async def test_steer_during_final_answer_is_not_lost(make_rig):
    rig = await make_rig(tps=200, sleep=0.1, preempt=False)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TEXT, lambda d: d.startswith("All"))  # inside the last model call
    rig.agent.submit("One more thing: print the date.")
    await rig.finish()
    h = rig.agent.history
    assert "print the date" in contents(h, "user")[-1]
    assert "Understood" in contents(h, "assistant")[-1]
    assert rig.agent.state is AgentState.IDLE


async def test_several_steers_before_a_boundary_arrive_as_one_message(make_rig):
    rig = await make_rig(sleep=1.0)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TOOL_START, lambda d: d["name"] == "shell")
    rig.agent.submit("First steer.")
    rig.agent.submit("Second steer.")
    await rig.finish()
    users = contents(rig.agent.history, "user")
    assert len(users) == 2
    assert "First steer." in users[-1] and "Second steer." in users[-1]
    user_evs = [e.data for e in rig.events if e.kind == EventKind.USER and not e.data["first"]]
    assert user_evs == [{"texts": ["First steer.", "Second steer."], "first": False}]


async def test_interrupt_kills_the_running_tool_quickly(make_rig):
    rig = await make_rig(sleep=30)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TOOL_START, lambda d: d["name"] == "shell")
    t0 = time.monotonic()
    rig.agent.interrupt()
    await rig.finish()
    assert time.monotonic() - t0 < 3
    h = rig.agent.history
    check_history(h)
    tools = contents(h, "tool")
    assert any(c.startswith("Cancelled by the user") for c in tools)
    assert any("interrupted" in c for c in tools if c.startswith("Not run"))
    assert not any("build ok" in c for c in tools)
    assert EventKind.INTERRUPTED in rig.kinds()
    assert rig.agent.state is AgentState.IDLE


async def test_interrupt_while_streaming_keeps_partial_text_and_ends_turn(make_rig):
    rig = await make_rig(tps=15)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TEXT)
    await rig.until(EventKind.TEXT)
    rig.agent.interrupt()
    await rig.finish()
    h = list(rig.agent.history)
    assert h[-1]["role"] == "assistant" and "tool_calls" not in h[-1]
    assert [e.data for e in rig.events if e.kind == EventKind.INTERRUPTED] == ["model"]
    await asyncio.sleep(0.2)
    assert (await rig.stats())["cancelled"] == 1  # the HTTP stream was closed


async def test_interrupt_when_idle_is_a_no_op(make_rig):
    rig = await make_rig()
    rig.agent.interrupt()
    assert not rig.agent.queue.interrupt_event.is_set()


async def test_now_mode_interrupts_and_delivers_the_message(make_rig):
    rig = await make_rig(sleep=30)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TOOL_START, lambda d: d["name"] == "shell")
    t0 = time.monotonic()
    rig.agent.redirect("Forget the build, say hello.")
    await rig.finish()
    assert time.monotonic() - t0 < 5
    h = rig.agent.history
    check_history(h)
    assert "say hello" in contents(h, "user")[-1]
    assert "Understood" in contents(h, "assistant")[-1]


async def test_redirect_while_streaming_without_preempt_still_cuts(make_rig):
    rig = await make_rig(tps=15, preempt=False)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TEXT)
    rig.agent.submit("Say hello instead.", "now")
    await rig.finish()
    done = [e.data for e in rig.events if e.kind == EventKind.ASSISTANT_DONE]
    assert done[0]["cut"] is True
    assert "Understood" in contents(rig.agent.history, "assistant")[-1]


async def test_queue_mode_waits_for_the_turn_to_finish(make_rig):
    rig = await make_rig(sleep=0.3)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TOOL_START, lambda d: d["name"] == "shell")
    rig.agent.follow_up("Then write a summary.")
    await rig.finish()
    h = list(rig.agent.history)
    users = contents(h, "user")
    assert users[-1] == "Then write a summary."  # no steering frame: it is a normal turn
    assert any("build ok" in c for c in contents(h, "tool"))  # the first task completed unharmed
    assert not any(c.startswith("Not run") for c in contents(h, "tool"))
    assert rig.kinds().count(EventKind.TURN_START) == 2
    assert EventKind.QUEUED in rig.kinds()


async def test_two_quick_submits_start_one_turn(make_rig):
    rig = await make_rig(tps=100, sleep=0.1)
    rig.agent.submit("First.")
    rig.agent.submit("Second, sent in the same tick.")
    await rig.finish()
    assert rig.kinds().count(EventKind.TURN_START) == 1
    assert "Second" in contents(rig.agent.history, "user")[-1]


async def test_cancelling_during_prefill_closes_the_connection(make_rig):
    rig = await make_rig(prefill_ms=50)
    messages = [{"role": "user", "content": " ".join(["word"] * 400)}]  # ~20 s of fake prefill
    part = Partial()
    task = asyncio.ensure_future(rig.backend.stream(messages, [], part))
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.3)
    assert (await rig.stats())["cancelled"] == 1


async def test_interrupt_during_prefill_returns_promptly(make_rig):
    rig = await make_rig(prefill_ms=50)
    rig.agent.history.append({"role": "user", "content": " ".join(["ctx"] * 400)})
    rig.agent.submit("Run the build.")
    await asyncio.sleep(0.3)
    t0 = time.monotonic()
    rig.agent.interrupt()
    await rig.finish()
    assert time.monotonic() - t0 < 2
    await asyncio.sleep(0.2)
    assert (await rig.stats())["cancelled"] == 1


async def test_tool_errors_go_back_to_the_model(make_rig):
    rig = await make_rig()
    rig.agent.submit("Try the broken calls.")
    await rig.finish()
    h = rig.agent.history
    check_history(h)
    tools = contents(h, "tool")
    assert any("unknown tool 'frobnicate'" in c for c in tools)
    assert any("not valid JSON" in c for c in tools)
    errs = [e.data for e in rig.events if e.kind == EventKind.TOOL_RESULT]
    assert all(e["error"] for e in errs)
    assert "Both calls failed" in contents(h, "assistant")[-1]
    assert EventKind.ERROR not in rig.kinds()


async def test_server_error_is_reported_and_agent_returns_to_idle(make_rig):
    rig = await make_rig(fail_status=500)
    rig.agent.submit("Run the build.")
    await rig.finish()
    errors = [e.data for e in rig.events if e.kind == EventKind.ERROR]
    assert errors and "500" in errors[0]
    assert rig.agent.state is AgentState.IDLE


async def test_shell_is_declined_without_confirmation(make_rig):
    async def deny(name, action):
        return False

    rig = await make_rig(confirm=deny, sleep=0.1)
    rig.agent.submit("Run the build.")
    await rig.finish()
    tools = contents(rig.agent.history, "tool")
    assert any("declined" in c for c in tools)
    assert not any("build ok" in c for c in tools)


async def test_shell_not_offered_by_default(make_rig):
    rig = await make_rig(allow_shell=False)
    rig.agent.submit("Run the build.")
    await rig.finish()
    sent = [t["function"]["name"] for t in rig.bodies[0]["tools"]]
    assert sent == ["list_dir", "read_file", "write_file"]
    assert not any("build ok" in c for c in contents(rig.agent.history, "tool"))


async def test_requests_are_cache_friendly(make_rig):
    rig = await make_rig(sleep=0.1)
    rig.agent.submit("Run the build.")
    await rig.finish()
    bodies = rig.bodies
    assert all(b["cache_prompt"] is True and b["id_slot"] == 0 for b in bodies)
    # append-only: each request's messages extend the previous request's messages
    for prev, cur in itertools.pairwise(bodies):
        assert cur["messages"][: len(prev["messages"])] == prev["messages"]
    assert all(b["tools"] == bodies[0]["tools"] for b in bodies)
    for req in (await rig.stats())["requests"][1:]:
        assert req["cache_n"] > 0


async def test_generic_flavor_sends_only_standard_fields(make_rig):
    rig = await make_rig(flavor="generic", sleep=0.1)
    rig.agent.submit("Run the build.")
    await rig.finish()
    for b in rig.bodies:
        assert "cache_prompt" not in b and "id_slot" not in b and "stream_options" not in b


async def test_timings_event_has_tok_s(make_rig):
    rig = await make_rig(sleep=0.1)
    rig.agent.submit("Run the build.")
    await rig.finish()
    timings = [e.data for e in rig.events if e.kind == EventKind.TIMINGS]
    assert timings and all(t["tok_s"] and t["tok_s"] > 0 for t in timings)
    assert all(t["prompt_tokens"] for t in timings)


async def test_context_truncation_warns_and_keeps_history_valid(make_rig):
    rig = await make_rig(tps=2000, sleep=0.05, context_tokens=900)
    rig.agent.history.reserve_tokens = 100
    for _ in range(4):
        rig.agent.submit("Run the build. " + "pad " * 40)
        await rig.finish()
    assert EventKind.CONTEXT_TRUNCATED in rig.kinds()
    last = rig.bodies[-1]["messages"]
    assert last[0]["role"] == "system"
    assert "removed to fit the context window" in last[1]["content"]
    assert last[2]["role"] != "tool"
    check_history(last)
    assert len(last) < len(rig.agent.history)  # the full history is kept locally


async def test_clear_only_when_idle(make_rig):
    rig = await make_rig(sleep=1.0)
    rig.agent.submit("Run the build.")
    await rig.until(EventKind.TOOL_START, lambda d: d["name"] == "shell")
    assert rig.agent.clear() is False
    rig.agent.interrupt()
    await rig.finish()
    assert rig.agent.clear() is True
    assert len(rig.agent.history) == 1


async def test_run_helper_returns_final_text(make_rig):
    rig = await make_rig(sleep=0.1)
    text = await rig.agent.run("Run the build.")
    assert "All steps finished" in text
