# steertui

Build a terminal UI for a local model that you can **steer while it works**.

You give a local agent a task, and it starts down the wrong path. With most local setups your only
options are Ctrl-C and a restart, which throws away the plan and makes the model re-read every file.
steertui keeps the input box live the whole time. Press Enter to steer, and the message lands at
the next safe point. Esc interrupts. `/now` redirects. `/queue` adds a follow-up. Codex and Claude
Code work this way, and steertui gives you the same controls on top of llama-server, Ollama, vLLM,
LM Studio or any other OpenAI-compatible server.

It works as an app (`steertui`) and as a small library for building your own steerable agent or TUI.

![steertui with a steer pending while a tool runs](docs/img/tui-pending-steer.png)

*A steer typed while the shell tool runs. It waits in the indicator above the status bar and lands
as soon as the tool finishes. The next call in that reply is skipped. Recorded with the bundled stub
server.*

![steertui against a real llama-server after a steer landed](docs/img/real-tui-steer-landed.png)

*The same TUI against a real llama-server (Qwen2.5-1.5B-Instruct Q4_K_M, CPU). The steer "Also read
todo.txt" landed mid-task and the model followed it. The status bar shows that 456 prompt tokens
were reused from the server's cache and only 31 were new. See [docs/real-check.md](docs/real-check.md).*

SVG versions of all screenshots are in [`docs/img/`](docs/img/).

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install steertui            # once published; until then: pip install -e .  (from a clone)
```

**llama-server** (llama.cpp):

```bash
llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf --jinja -c 16384 -np 1 --port 8080
steertui --base-url http://127.0.0.1:8080/v1 --context-tokens 16384 --workdir ~/scratch/project
```

`--jinja` enables the model's tool-call format. With `-np 1` there is one slot, and steertui pins
its requests to it (`id_slot`), so the KV cache stays warm across steers.

**Ollama**:

```bash
ollama pull qwen2.5:7b
steertui --server ollama --base-url http://127.0.0.1:11434/v1 --model qwen2.5:7b --workdir ~/scratch/project
```

Ollama's default context window is small. Raise it (for example `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`)
and pass the same number to `--context-tokens`.

**vLLM** and **LM Studio**:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-auto-tool-choice --tool-call-parser hermes
steertui --server vllm --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-7B-Instruct

steertui --server lmstudio --base-url http://127.0.0.1:1234/v1 --model <loaded model id>
```

**No model at all**: a scripted stub server streams a fixed plan, which is enough to try the controls.

```bash
pip install "steertui[stub]"
python -m steertui.stub --port 8081 --tps 12 --sleep 8 &
mkdir -p /tmp/sandbox && echo hi > /tmp/sandbox/notes.txt
steertui --base-url http://127.0.0.1:8081/v1 --allow-shell --workdir /tmp/sandbox
```

Type `Run the build.`, then type a steer while the fake build runs.

If `--model` is not given, steertui uses the first model the server lists at `GET /v1/models`.

## Steering semantics

| Gesture | How | Where the text goes | What happens to running work |
|---|---|---|---|
| **start** | Enter while idle | First user message of a new turn | - |
| **steer** | Enter while working | Next boundary: a user message appended before the next model call, wrapped in a short "sent while you were working" frame | A running tool finishes. Calls from the same reply that have not started are skipped with a "Not run" result. A streaming reply is cut, kept as partial text and replayed with the steer (turn off with `--no-preempt`). |
| **interrupt** | Esc | Nothing is added | The HTTP stream is closed, so the server stops generating. A running shell command's process group is killed. Pending steers are delivered as the next step, otherwise the turn ends. |
| **redirect** | `/now TEXT` | Same place as a steer | Interrupt and steer in one gesture: the work stops now and TEXT is the next message. |
| **follow-up** | `/queue TEXT` | After the turn ends, as a normal user message with no frame | Nothing. The current turn runs to completion first. |

Several steers sent before a boundary arrive together in one user message. The final "anything
pending?" check and the switch to idle happen without an `await` in between, so a steer that
arrives during the last reply starts another step instead of being lost.

Other keys: `/clear` clears the screen, and also the conversation when the agent is idle.
`/quit` or Ctrl+Q quits. `?`, `/help` or F1 shows help.

## Architecture

```mermaid
flowchart LR
    subgraph UI["Front ends"]
        TUI["SteerApp (Textual)<br/>input box always live"]
        Script["your script / --headless"]
    end
    subgraph Core["steertui core (one asyncio loop)"]
        API["Agent.submit() / interrupt()<br/>synchronous, never await"]
        Q[("SteeringQueue<br/>steers · follow-ups<br/>steer & interrupt events")]
        SM["Agent loop<br/>state machine<br/>idle → sampling ⇄ tools"]
        H["History<br/>append-only, sticky truncation"]
        Bus[["EventBus"]]
        Reg["ToolRegistry<br/>@registry.tool"]
    end
    Backend["Backend adapter<br/>OpenAICompatBackend"]
    Server["llama-server · Ollama · vLLM · LM Studio"]
    Tools["file tools · opt-in shell<br/>your tools"]
    T["TranscriptWriter<br/>session.jsonl"]

    TUI -->|"Enter, Esc, /now, /queue"| API
    Script --> API
    API --> Q
    Q -->|"drained at each step boundary;<br/>events cut streams and tools"| SM
    SM --> H
    H -->|"messages for the request"| Backend
    Backend -->|"POST /chat/completions, stream,<br/>cache_prompt, id_slot"| Server
    Server -->|"SSE deltas, tool calls, timings"| Backend
    SM -->|"run / cancel"| Reg --> Tools
    SM --> Bus
    Bus -->|"text, tool, steer, state events"| TUI
    Bus --> Script
    Bus --> T
```

| Module | Role |
|---|---|
| `agent.py` | `Agent`, the state machine (`AgentState`, `TRANSITIONS`) and the loop |
| `steering.py` | `SteeringQueue`, `SteerMode` and the semantics above |
| `backend.py` | `Backend` protocol, `OpenAICompatBackend`, `Partial` (stream buffer + tok/s) |
| `events.py` | `EventBus`, `Event`, `EventKind` (every event and its payload) |
| `tools.py` | `ToolRegistry`, the `@tool` decorator, `ToolContext` |
| `builtin_tools.py` | `list_dir`, `read_file`, `write_file`, `shell` |
| `history.py` | prompt-cache-friendly history and context-window truncation |
| `transcript.py` | JSONL session transcripts |
| `app.py` | the Textual TUI |
| `config.py`, `cli.py`, `factory.py`, `plugins.py` | configuration, the `steertui` command, wiring |
| `stub.py` | scripted OpenAI-compatible server for demos and tests |

### Prompt cache friendliness

llama-server reuses its KV cache for the longest prefix shared with the previous request. steertui
never edits earlier messages. A cut reply is kept as it was streamed, and a steer is a new message
at the end, so replaying after a steer only evaluates the new tokens. In the real-server check, a
replay after a mid-stream steer reused 336 cached tokens and evaluated 38.

### Context limits

When the estimated prompt passes `--context-tokens` minus `--reserve-tokens`, the oldest messages
after the system prompt and the first task are hidden from requests (never deleted locally). The
model gets a note saying so, and the TUI shows a warning. The cut point is sticky and jumps to 60%
of the budget, so the cache is rebuilt once per truncation instead of on every request. Token
estimates start at 3.5 characters per token and are recalibrated from the prompt sizes the server
reports. This is plain truncation. Summarising compaction is not implemented.

## Configuration

Settings come from, in increasing priority: defaults, a TOML file, `STEERTUI_*` environment
variables, then command-line flags. The TOML file is `--config PATH`, `$STEERTUI_CONFIG`,
`./steertui.toml` or `~/.config/steertui/config.toml`.

```toml
# steertui.toml
base_url = "http://127.0.0.1:8080/v1"
server = "llama.cpp"          # llama.cpp | ollama | vllm | lmstudio | generic
context_tokens = 16384
workdir = "~/scratch/project"
allow_shell = false
shell_timeout = 120
tools = ["examples/my_tools.py"]
```

```bash
STEERTUI_BASE_URL=http://127.0.0.1:11434/v1 STEERTUI_SERVER=ollama STEERTUI_MODEL=qwen2.5:7b steertui
steertui --help     # every flag
```

`--server generic` sends only standard OpenAI fields, for servers that reject unknown ones.
Transcripts go to `~/.local/share/steertui/sessions/session-*.jsonl` (`--transcript PATH`,
`--transcript-dir DIR`, `--no-transcript`). Each line is `{"ts", "kind", "data"}`, and
`steertui.messages_from_transcript(path)` rebuilds the conversation.

`steertui --headless --task "..."` runs without the TUI and prints events. Lines typed on stdin
steer it, with the same `/now` and `/queue` prefixes. An empty line interrupts.

## Adding tools

Decorate a function. Its type hints become the JSON schema, and the first docstring paragraph
becomes the description. Add a parameter annotated `ToolContext` (or named `ctx`) to get the
working directory, a progress buffer and the confirm callback. Sync tools run in a thread. Raise
`ToolError`, or any exception, and the model sees `Error: ...` as the tool result.

```python
from steertui import ToolContext, ToolRegistry, add_file_tools

tools = add_file_tools(ToolRegistry())

@tools.tool
def count_lines(path: str, ctx: ToolContext) -> str:
    """Count the lines in a text file of the project."""
    return str(len(ctx.resolve(path).read_text().splitlines()))
```

There are three ways to use your tools:

1. **A plugin file for the stock app.** Write a module with `register(registry)` and run
   `steertui --tools my_tools.py`. See [`examples/my_tools.py`](examples/my_tools.py).
2. **Your own TUI script.** Build the registry, add tools and call `run_tui(build_agent(config, tools))`.
   See [`examples/custom_tool_tui.py`](examples/custom_tool_tui.py).
3. **Headless, as a library.** See [`examples/headless_minimal.py`](examples/headless_minimal.py).
   It is about 30 lines and steers the agent from code when the first tool call starts.

```python
agent = Agent(OpenAICompatBackend("http://127.0.0.1:8080/v1"), tools, workdir=".")
events = agent.bus.subscribe()
agent.submit("List the files")          # start
agent.submit("Only the .py ones")       # steer
agent.submit("Stop, say hi", "now")     # redirect
agent.submit("Then summarise", "queue") # follow-up
agent.interrupt()                       # Esc
```

A different model API only needs an object with `model`, `async stream(messages, tools, out, on_text)`
and `async aclose()` (see `steertui.backend.Backend`). `stream` must stop promptly when cancelled.

## Safety

- **The shell tool is not a sandbox.** It is off unless you pass `--allow-shell`, and then every
  command needs a yes in a confirmation dialog. Commands run with `sh -c` in the working directory,
  in their own process group, with a timeout (`--shell-timeout`, default 120 s). On interrupt or
  timeout the whole group is killed. A command can still read and write anything your user can, so
  point `--workdir` at a directory you can afford to lose, or run steertui in a container or VM.
  `--dangerously-skip-shell-confirm` removes the prompt. Use it only in throwaway environments.
- File tools resolve paths inside `--workdir` and refuse anything outside it, including through
  symlinks. `write_file` can overwrite files there. Use `--readonly` to drop it.
- Cancelling a synchronous Python tool stops the agent from waiting for it, but the thread runs
  until the function returns. Write long-running tools as `async` functions, or use subprocesses
  that can be killed.
- Tool output and file contents go to the model server. With a local server they stay on your
  machine. Check where a remote `--base-url` sends them.
- Transcripts contain everything the model saw. They are stored under your home directory.
- The shell tool needs a POSIX system (Linux, macOS). The rest has not been tested on Windows.

## Background

steertui grew out of the prototype in the blog post *"Steering a Local Coding Agent While It
Works"*. The post looks at how Codex and Claude Code handle a message typed mid-task, what
llama-server offers (cancel on disconnect, `cache_prompt`, slot pinning), what a steer costs in
re-evaluated prompt, and where steering goes wrong with small models. This repository is the
reusable version of that prototype.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
python -m pytest -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md) and
[docs/real-check.md](docs/real-check.md), which records what was tested against a real model.

## License

MIT. See [LICENSE](LICENSE).
