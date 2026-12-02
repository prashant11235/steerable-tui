"""steertui: build a terminal UI (or a headless driver) for a local model you can steer mid-task.

Library surface::

    from steertui import Agent, OpenAICompatBackend, ToolRegistry, add_file_tools

    tools = add_file_tools(ToolRegistry())
    agent = Agent(OpenAICompatBackend("http://127.0.0.1:8080/v1"), tools, workdir=".")
    agent.submit("List the files")        # start a task
    agent.submit("Only the .py ones")     # steer it while it runs
    agent.interrupt()                     # stop the stream / running tool
"""

__version__ = "0.1.0"

from .agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentState, InvalidTransition, make_confirm
from .backend import Backend, BackendError, OpenAICompatBackend, Partial
from .builtin_tools import add_file_tools, add_shell_tool, default_registry
from .config import Config, load_config
from .events import Event, EventBus, EventKind
from .history import History
from .steering import SteeringQueue, SteerMode
from .tools import Progress, Tool, ToolContext, ToolError, ToolRegistry
from .transcript import TranscriptWriter, load_transcript, messages_from_transcript

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "Agent",
    "AgentState",
    "Backend",
    "BackendError",
    "Config",
    "Event",
    "EventBus",
    "EventKind",
    "History",
    "InvalidTransition",
    "OpenAICompatBackend",
    "Partial",
    "Progress",
    "SteerMode",
    "SteeringQueue",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "TranscriptWriter",
    "__version__",
    "add_file_tools",
    "add_shell_tool",
    "default_registry",
    "load_config",
    "load_transcript",
    "make_confirm",
    "messages_from_transcript",
    "run_tui",
]


def run_tui(agent: Agent) -> None:
    """Run the Textual app for an agent you built yourself (custom tools, backend, ...)."""
    from .app import SteerApp

    SteerApp(agent).run()
