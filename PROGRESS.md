# PROGRESS (resume log)

Task: standalone project `steertui` built from the prototype in
/workspace/tech-blogs/posts/steerable-local-agents/code (blog post: "Steering a Local Coding Agent While It Works").

## Log (Asia/Calcutta)
- 2026-12-02 03:35 IST: read post + prototype. PyPI: `steertui` 404 (free), `steer-tui` 404, `steerkit` taken. Chose `steertui`.
  venv at .venv (py3.13, textual 8.2.8). llama-server at /tmp/llm/llama-b12904/llama-server, model /tmp/llm/qwen15.gguf (Qwen2.5-1.5B Q4_K_M).
- 03:40 IST: core library written (events, backend, tools, builtin_tools, history, steering, transcript, agent, config, plugins, factory, app, cli, stub).
- 03:43 IST: 56 tests pass x3 on py3.13. ruff clean (format + lint).
- 03:44-03:50 IST: real checks vs llama-server b12904 + Qwen2.5-1.5B Q4_K_M on port 8093 (started by this task):
  scripts/real_check.py -> docs/real-check-log.txt; scripts/real_tui_check.py -> docs/real-tui-check-log.txt + docs/img/real-tui-steer-landed.svg;
  steertui --headless and examples/headless_minimal.py (found + fixed a bug: example steered on every list_dir). Write-up: docs/real-check.md.
- 03:50 IST: screenshots (stub, via SHOT_DIR pytest run) in docs/img/*.svg, PNGs rendered with headless google-chrome.
- py3.10 and py3.12 (uv venvs in /tmp) : 58 passed each. Wheel+sdist build OK (hatchling).
- Next: final repeated runs, git init/commits/tag v0.1.0, zip, Drive folder steer-tui + upload.
- 03:55 IST: one flaky TUI test seen under heavy box load (typing key-by-key too slow + NoMatches on shutdown). Fixed: tests set Input.value, 30 s waits; pump stops cleanly on NoMatches.
- 04:08 IST: final: 59 tests, 6/6 consecutive runs pass (py3.13), plus 2/2 under 7 busy-loop CPU hogs. py3.10/3.12 earlier: 58/58 (before the CLI test was added).
- Git: 5 commits on main + this log commit, tag v0.1.0, no remote. Local identity Grok Bot <grok-bot@localhost> (same as ssg repo).
- Drive: folder `steer-tui` at My Drive root + steer-tui-v0.1.0.zip and README.md.
