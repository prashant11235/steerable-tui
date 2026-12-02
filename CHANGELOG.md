# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses semantic versioning.

## [0.1.0] - 2026-12-02

First release, extracted from the prototype that accompanies the blog post
"Steering a Local Coding Agent While It Works".

### Added
- `Agent`: a tool-using agent loop written as an explicit state machine (`idle`, `sampling`,
  `tools`) with validated transitions.
- Steering queue with four gestures: steer (next boundary, optional stream preemption),
  interrupt, redirect (`/now`) and follow-up (`/queue`). A race-free end-of-turn check means a late
  steer is never stranded.
- `OpenAICompatBackend` for llama-server, Ollama, vLLM, LM Studio and other OpenAI-compatible
  servers. Cancellation closes the HTTP stream so the server stops generating. `cache_prompt` and
  `id_slot` are sent for llama-server.
- `EventBus` with synchronous listeners and asyncio queue subscribers.
- `ToolRegistry` with a `@registry.tool` decorator that infers JSON schemas from type hints, and
  plugin loading via `--tools file.py`.
- Built-in tools: `list_dir`, `read_file`, `write_file` (confined to the working directory) and an
  opt-in `shell` tool with per-command confirmation, timeouts and process-group kill.
- Append-only, prompt-cache-friendly history with sticky truncation and a warning when the
  context window fills up. Token estimates are calibrated from server-reported prompt sizes.
- JSONL session transcripts.
- Textual TUI: always-live input box, streaming pane, tool-call panel, pending-steer/queue
  indicator, status bar (state, model, tok/s, cache reuse, context use), help and shell
  confirmation dialogs.
- `steertui` command with CLI flags, `STEERTUI_*` environment variables and TOML config, plus a
  `--headless` mode.
- Scripted stub server (`python -m steertui.stub`) for model-free demos and tests.
- Examples, a pytest suite (agent, tools, core, TUI pilot and example tests) and GitHub Actions CI.
