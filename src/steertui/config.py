"""Configuration: defaults < TOML file < environment variables < command-line flags.

TOML file lookup (first found): ``--config PATH``, ``$STEERTUI_CONFIG``, ``./steertui.toml``,
``$XDG_CONFIG_HOME/steertui/config.toml`` (``~/.config/steertui/config.toml``).
Keys are the field names below, either at top level or under a ``[steertui]`` table.
Environment variables are ``STEERTUI_<FIELD>`` in upper case, e.g. ``STEERTUI_BASE_URL``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def _data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "steertui" / "sessions"


@dataclass
class Config:
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = ""  # empty: ask the server (GET /models) and use the first one
    api_key: str = ""
    server: str = "llama.cpp"  # llama.cpp | ollama | vllm | lmstudio | generic
    workdir: str = "."
    temperature: float = 0.2
    max_tokens: int = 0  # 0 = server default
    context_tokens: int = 8192
    reserve_tokens: int = 1024
    id_slot: int = 0
    preempt: bool = True
    allow_shell: bool = False
    shell_timeout: float = 120.0
    dangerously_skip_shell_confirm: bool = False
    readonly: bool = False  # drop write_file
    transcript: str = ""  # explicit JSONL path
    transcript_dir: str = field(default_factory=lambda: str(_data_dir()))
    no_transcript: bool = False
    system_prompt: str = ""
    tools: list[str] = field(default_factory=list)  # extra tool modules/files (see plugins)

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]


ENV_PREFIX = "STEERTUI_"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


def _coerce(name: str, value: Any) -> Any:
    default = getattr(Config(), name)
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        v = str(value).strip().lower()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
        raise ValueError(f"{name}: expected a boolean, got {value!r}")
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, list):
        if isinstance(value, list):
            return [str(x) for x in value]
        return [x for x in str(value).split(os.pathsep if os.pathsep in str(value) else ",") if x]
    return str(value)


def find_config_file(explicit: str | None = None) -> Path | None:
    candidates = [
        explicit,
        os.environ.get(ENV_PREFIX + "CONFIG"),
        "steertui.toml",
        str(Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "steertui" / "config.toml"),
    ]
    for c in candidates:
        if c and Path(c).expanduser().is_file():
            return Path(c).expanduser()
    if explicit:
        raise FileNotFoundError(f"config file not found: {explicit}")
    return None


def load_config(
    cli: dict[str, Any] | None = None,
    *,
    config_file: str | None = None,
    env: dict[str, str] | None = None,
) -> Config:
    """Merge all sources. ``cli`` holds only the flags the user actually passed."""
    cfg = Config()
    known = set(Config.field_names())
    path = find_config_file(config_file)
    if path:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        data = data.get("steertui", data)
        for k, v in data.items():
            k = k.replace("-", "_")
            if k not in known:
                raise ValueError(f"{path}: unknown setting {k!r}")
            setattr(cfg, k, _coerce(k, v))
    env = os.environ if env is None else env
    for k in known:
        if ENV_PREFIX + k.upper() in env:
            setattr(cfg, k, _coerce(k, env[ENV_PREFIX + k.upper()]))
    if not cfg.api_key and env.get("OPENAI_API_KEY") and cfg.server not in ("llama.cpp", "ollama"):
        cfg.api_key = env["OPENAI_API_KEY"]
    for k, v in (cli or {}).items():
        if v is not None:
            setattr(cfg, k, _coerce(k, v))
    return cfg
