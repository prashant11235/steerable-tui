# What was tested against a real model

Date: 2 December 2026 (IST). Box: shared 8-core x86-64 VM, CPU only, no GPU.

- Server: llama.cpp `llama-server`, prebuilt CPU build **b12904**, started as
  `llama-server -m qwen15.gguf --jinja -c 8192 -np 1 --port 8093`.
- Model: **Qwen2.5-1.5B-Instruct, Q4_K_M** GGUF (the same server and model used for the blog
  post's measurements).
- steertui 0.1.0 from this repository, Python 3.13.

A 1.5B model is a weak tool user. These runs check that the plumbing (streaming, tool calls,
cancellation, cache reuse, steer delivery and the TUI) works against a real server. They do not
show how well a good model follows steers.

## 1. Headless scenarios (`scripts/real_check.py`)

Raw output: [`real-check-log.txt`](real-check-log.txt). Each scenario uses a fresh temporary project
with `README.txt`, `todo.txt` and `app.py`, the read-only file tools and no shell. The steer is sent
from code when the named event arrives.

| # | Scenario | What happened |
|---|---|---|
| 1 | Steer at a tool boundary: "Also read todo.txt" sent when `list_dir` started | `list_dir` finished. The `read_file README.txt` call from the same reply was skipped with a "Not run" result. The steer landed after the tool results. The model then read `todo.txt` and listed both items. The request after the steer reused 358 cached tokens and evaluated 91. The turn ended 1.9 s after the steer. |
| 2 | Steer while streaming: "Answer in one short sentence" after 15 streamed deltas | The stream was cut mid-sentence. The partial text stayed in the history, and the request was replayed with the steer appended. The replay reused **336** cached tokens and evaluated **38**. The model answered in one sentence. Idle 0.9 s after the steer. |
| 3 | Interrupt (Esc) after 15 streamed deltas | The stream was cut, and the agent was idle **0.00 s** after the interrupt from the client's point of view. The server log shows `srv stop: cancel task` and the slot released **0.03 s** later (see the excerpt below). |
| 4 | `/now` redirect at a tool boundary | The running `list_dir` was cancelled and the remaining call got "Not run: the user interrupted the task." The redirect was delivered, and the model replied "OK" as told. Idle 0.26 s after the redirect. |
| 5 | `/queue` follow-up sent when `list_dir` started | Nothing in the first turn was cut, so both tools ran and the model summarised. Then a second turn started with the follow-up as a plain user message. The model read `app.py` and said it prints "hello". |

Server log excerpt for the cut in scenario 2 (task 454) and the interrupt in scenario 3 (task 491),
from [`real-check-server-log-excerpt.txt`](real-check-server-log-excerpt.txt):

```
0.56.035.629 W srv          stop: cancel task, id_task = 454
0.56.068.719 I slot      release: id  0 | task 454 | stop processing: n_tokens = 337, truncated = 0
0.57.120.552 W srv          stop: cancel task, id_task = 491
0.57.150.180 I slot      release: id  0 | task 491 | stop processing: n_tokens = 335, truncated = 0
```

Observations:

- In scenario 4 the redirect cancelled `list_dir` even though it takes microseconds, because the
  interrupt event was set before the tool's worker thread reported back. This is the documented
  behaviour (a redirect stops whatever is running), and the history stayed valid.
- Generation ran at about 31 to 38 tok/s on this CPU. Cut requests carry no server `timings`, so
  for those the status bar's tok/s is measured on the client.
- In an earlier pass of scenario 3, with a "write a story" prompt, the model refused, so nothing
  was left to interrupt. The prompt was changed to a technical explanation, and the log above is
  from that second pass. All five scenarios in the log come from one run.

## 2. The actual TUI, driven by Textual's pilot (`scripts/real_tui_check.py`)

Raw output: [`real-tui-check-log.txt`](real-tui-check-log.txt). Screenshot:
[`img/real-tui-steer-landed.svg`](img/real-tui-steer-landed.svg) (PNG next to it).

The script starts the real `SteerApp` headlessly (`App.run_test`, 150x42), types a task into the
input box, presses Enter, waits for the first tool call to appear in the tool panel, types a steer
and presses Enter, then waits for the agent to go idle.

- The first tool call appeared after 1.2 s. The input box kept focus while the agent was busy.
- The steer showed up as `you (steer): Also read todo.txt and list its items.` and the model
  followed it. The turn ended 3.4 s after the task was sent.
- Final status bar: `● idle │ model /tmp/llm/qwen15.gguf │ 26.5 tok/s │ cache 456 reused / 31 new │ ctx 487/8.2k`.
  The model name was picked up from `GET /v1/models`.
- The model finished both of its first tool calls in milliseconds, so the steer arrived while the
  next reply was streaming. It cut that stream instead of waiting at a tool boundary, and the
  pending-steer indicator had already cleared when the screen was next checked. The screenshot of
  a steer waiting in the indicator ([`img/tui-pending-steer.png`](img/tui-pending-steer.png)) comes
  from the stub server, whose fake build command takes 1.5 s.

## 3. The `steertui --headless` command and the headless example

- `steertui --headless --readonly --no-transcript --task "List the files and tell me which ones are
  Python files."` ran against the same server. The model called `list_dir`, got the listing, and
  answered. The prompt cache was reused between the two requests (`cache_n` 330, `prompt_n` 39).
- `examples/headless_minimal.py` ran in a temporary directory holding `notes.txt` and `tool.py`
  ([`real-example-headless-log.txt`](real-example-headless-log.txt)). The steer "Only look at Python
  files." was sent when the first tool started. It landed after `list_dir`, and the model's second
  call, `count_lines` on an invented file name, was skipped. After that the 1.5B model invented a
  `python_files/` directory, got errors (the example prints only tool starts), and still claimed
  "The largest file has 100 lines." The steering worked. The answer was wrong because of the model.
  The first version of this example sent the steer on every `list_dir`, and this run found that bug.

## Not tested

- Ollama, vLLM and LM Studio (none installed here). The adapter sends only standard fields for
  them plus `stream_options.include_usage`. Use `--server generic` if a server rejects that.
- Any GPU, and any model good at tool calling.
- The shell tool with a real model (it is covered by the unit and pilot tests with the stub).
- A real session long enough to hit the context limit (truncation is covered by unit tests and an
  agent test with a tiny context window against the stub).
- Cancelling during a long prompt evaluation on a real server. The blog post measured this: the
  slot is released only after the batch in flight finishes. Against the stub, steertui closes the
  connection during prefill (`test_cancelling_during_prefill_closes_the_connection`,
  `test_interrupt_during_prefill_returns_promptly`).
- An interactive human session in a real terminal (the TUI was driven by the pilot only), and Windows.
