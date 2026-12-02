"""Loading extra tools from a Python file or module (``--tools my_tools.py``).

The file must define ``register(registry, config)`` (``config`` is optional), which adds tools::

    # my_tools.py
    from steertui import ToolRegistry

    def register(registry: ToolRegistry) -> None:
        @registry.tool
        def shout(text: str) -> str:
            '''Return the text in upper case.'''
            return text.upper()
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import Any

from .tools import ToolRegistry


def load_tool_plugin(spec: str, registry: ToolRegistry, config: Any = None) -> None:
    if spec.endswith(".py") or Path(spec).is_file():
        path = Path(spec).expanduser().resolve()
        mod_spec = importlib.util.spec_from_file_location(f"steertui_plugin_{path.stem}", path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"cannot load tools from {spec}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(spec)
    register = getattr(module, "register", None)
    if register is None:
        raise AttributeError(f"{spec} has no register(registry) function")
    if len(inspect.signature(register).parameters) >= 2:
        register(registry, config)
    else:
        register(registry)
