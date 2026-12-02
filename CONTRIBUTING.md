# Contributing to steertui

Thanks for helping. Bug reports, small fixes and new backends or tools are all welcome.

## Set up

```bash
git clone <your fork> steer-tui && cd steer-tui
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check .
ruff format --check .      # or `ruff format .` to fix
python -m pytest -q        # about 45 s; no model or GPU needed
```

The tests run against a scripted OpenAI-compatible stub server (`src/steertui/stub.py`). It
streams at a set speed, simulates a one-slot prompt cache and counts cancelled requests, so most
behaviour can be tested without a model. If you change how steering, interrupts or the history
work, please add a test in `tests/test_agent.py` that reproduces the case with the stub.

If you have a llama-server and a small GGUF model at hand, `scripts/real_check.py` and
`scripts/real_tui_check.py` exercise the same paths against a real server. Mention in the pull
request what you ran and against which model.

## Design rules worth keeping

- `Agent.submit()` and `Agent.interrupt()` stay synchronous and never await. That is what makes the
  end-of-turn check race-free on a single event loop.
- The history is append-only. Anything that rewrites earlier messages throws away the server's
  prompt cache, so it needs a good reason and a note in the docs.
- Every assistant message with tool calls must be followed by one tool message per call, in
  order, even when calls are skipped or cancelled. `tests/conftest.py::check_history` checks this.
- The shell tool stays off by default and asks before every command.

## Releasing

1. Update `CHANGELOG.md` and the version in `pyproject.toml` and `src/steertui/__init__.py`.
2. Commit, then `git tag -a vX.Y.Z -m "steertui X.Y.Z"` and push the tag.
3. `python -m build && twine upload dist/*` (see the README).
