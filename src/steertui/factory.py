"""Glue that turns a :class:`~steertui.config.Config` into a ready :class:`~steertui.agent.Agent`."""

from __future__ import annotations

from pathlib import Path

from .agent import DEFAULT_SYSTEM_PROMPT, Agent
from .backend import OpenAICompatBackend
from .builtin_tools import default_registry
from .config import Config
from .events import EventBus
from .plugins import load_tool_plugin
from .tools import ConfirmFn, ToolRegistry
from .transcript import TranscriptWriter, default_transcript_path


def build_registry(config: Config) -> ToolRegistry:
    reg = default_registry(
        allow_shell=config.allow_shell,
        shell_timeout=config.shell_timeout,
        shell_confirm=not config.dangerously_skip_shell_confirm,
        writable=not config.readonly,
    )
    for spec in config.tools:
        load_tool_plugin(spec, reg, config)
    return reg


def build_backend(config: Config) -> OpenAICompatBackend:
    return OpenAICompatBackend(
        config.base_url,
        config.model,
        api_key=config.api_key or None,
        flavor=config.server,
        temperature=config.temperature,
        max_tokens=config.max_tokens or None,
        id_slot=config.id_slot if config.id_slot >= 0 else None,
    )


def build_agent(
    config: Config,
    registry: ToolRegistry | None = None,
    *,
    confirm: ConfirmFn | None = None,
    bus: EventBus | None = None,
) -> Agent:
    """Create an agent (and its transcript writer, unless disabled) from a config.

    ``registry`` replaces the tools built from the config. To *add* tools, start from
    :func:`build_registry` and decorate more functions onto it.
    """
    system = DEFAULT_SYSTEM_PROMPT
    if config.system_prompt:
        p = Path(config.system_prompt).expanduser()
        system = p.read_text() if p.is_file() else config.system_prompt
    agent = Agent(
        build_backend(config),
        registry if registry is not None else build_registry(config),
        bus or EventBus(),
        workdir=config.workdir,
        system=system,
        preempt=config.preempt,
        confirm=confirm,
        context_tokens=config.context_tokens,
        reserve_tokens=config.reserve_tokens,
    )
    agent.transcript = None  # type: ignore[attr-defined]
    if not config.no_transcript:
        path = (
            Path(config.transcript) if config.transcript else default_transcript_path(config.transcript_dir)
        )
        writer = TranscriptWriter(
            path,
            meta={
                "base_url": config.base_url,
                "model": config.model,
                "server": config.server,
                "workdir": str(agent.workdir),
                "tools": agent.tools.names(),
                "system": system,
            },
        )
        agent.bus.on(writer)
        agent.transcript = writer  # type: ignore[attr-defined]
    return agent


async def resolve_model(agent: Agent) -> str:
    """If no model name was configured, use the first one the server lists (needed by Ollama)."""
    backend = agent.backend
    if getattr(backend, "model", "") or not hasattr(backend, "list_models"):
        return backend.model
    models = await backend.list_models()
    backend.model = models[0] if models else "local"
    return backend.model
