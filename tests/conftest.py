import asyncio

import pytest_asyncio
from aiohttp.test_utils import TestServer

from steertui import Agent, EventBus, EventKind, OpenAICompatBackend
from steertui.builtin_tools import default_registry
from steertui.stub import STATE, make_app


async def approve(name, action):
    return True


class Rig:
    """An agent wired to a stub server, with helpers to watch its event bus."""

    def __init__(self, server, agent, backend):
        self.server, self.agent, self.backend = server, agent, backend
        self.q = agent.bus.subscribe()
        self.events = []

    async def until(self, kind, pred=lambda d: True, timeout=15.0):
        async def go():
            while True:
                ev = await self.q.get()
                self.events.append(ev)
                if ev.kind == kind and pred(ev.data):
                    return ev

        return await asyncio.wait_for(go(), timeout)

    async def finish(self, timeout=15.0):
        """Wait until the agent is idle again (after all follow-ups)."""
        await self.until(EventKind.STATE, lambda d: d["new"] == "idle", timeout=timeout)
        await asyncio.sleep(0)
        while not self.q.empty():
            self.events.append(self.q.get_nowait())

    def kinds(self):
        return [e.kind for e in self.events]

    async def stats(self):
        r = await self.backend.http.get(str(self.server.make_url("/stats")))
        return r.json()

    @property
    def bodies(self):
        return self.server.app[STATE]["bodies"]


@pytest_asyncio.fixture
async def make_rig(tmp_path):
    made = []

    async def factory(
        tps=300,
        prefill_ms=0.5,
        sleep=1.0,
        preempt=True,
        allow_shell=True,
        confirm=approve,
        flavor="llama.cpp",
        context_tokens=8192,
        fail_status=0,
        registry=None,
        model="stub-model",
    ):
        (tmp_path / "notes.txt").write_text("remember the milk\n")
        server = TestServer(make_app(tps, prefill_ms, sleep, fail_status))
        await server.start_server()
        backend = OpenAICompatBackend(str(server.make_url("/v1")), model, flavor=flavor)
        reg = registry if registry is not None else default_registry(allow_shell=allow_shell)
        agent = Agent(
            backend,
            reg,
            EventBus(),
            workdir=tmp_path,
            preempt=preempt,
            confirm=confirm,
            context_tokens=context_tokens,
        )
        made.append((server, backend))
        return Rig(server, agent, backend)

    yield factory
    for server, backend in made:
        await backend.aclose()
        await server.close()


def check_history(history):
    """Every assistant tool call must be answered by tool messages right after it, in order."""
    msgs = list(history)
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            ids = [c["id"] for c in m["tool_calls"]]
            following = msgs[i + 1 : i + 1 + len(ids)]
            assert [x["role"] for x in following] == ["tool"] * len(ids), msgs
            assert [x["tool_call_id"] for x in following] == ids
            i += len(ids)
        elif m["role"] == "tool":
            raise AssertionError(f"orphan tool message at {i}")
        i += 1


def contents(history, role):
    return [m["content"] for m in history if m["role"] == role]
