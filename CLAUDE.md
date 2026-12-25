# CLAUDE.md — Argus

Notes for future Claude Code sessions in this repo. The full brief is `prompt.md` (the master prompt).
Progress and open issues: `PROGRESS.md`. Design: `docs/design.md`. Decisions: `docs/adr/`.

> The parent folder's `../CLAUDE.md` / `../CLAUDE.local.md` describe *other* projects (CodeGraphContext, Julia).
> Their remotes, branch rules and commands do **not** apply here.

## Rules
- **Run everything in the project venv** `.venv` (Python 3.12). Start every shell command with
  `source .venv/bin/activate &&` (the tool shell does not keep state between commands), or use `uv run …`.
  Never use the system Python or install globally.
- Work **one phase at a time**: plan → build → test → stop at the Phase Gate and wait for the user.
- **Don't invent APIs:** check the installed version and source before using a library. Record changes in an ADR.
- **Don't invent results:** numbers only from `runs/<run_id>/metrics.json` with the config hash. Otherwise `TBD`.
- Every LLM call goes through `argus/gateway/`. **`ARGUS_BUDGET_USD=0`: free tiers only** (Gemini, Groq,
  OpenRouter `:free`, local Ollama). Respect per-provider RPM/RPD/TPM/TPD, cache every call, and estimate quota
  before every run (ADR-0006). Backbone and judge calls never silently switch provider.
- No secrets in git: `.env` is ignored, `.env.example` is committed. Keys: `GEMINI_API_KEY`, `GROQ_API_KEY`,
  `OPENROUTER_API_KEY`.
- **Never run `git init`, `git commit` or `git push`.** The user runs git. At each milestone, give the user the exact
  commands (Conventional Commits) to run.
- Licence: MIT.
- Every module starts with a docstring explaining *why* it exists.

## Verified library facts (2026-12-15, see docs/research/notes.md §7)
- MCP SDK **v2** (`mcp 2.3.0`): `from mcp.server.mcpserver import MCPServer` (FastMCP is gone).
- LangGraph 1.x (`1.3.3`): build `StateGraph`s by hand. `create_react_agent` is deprecated.
- OTel GenAI semconv pinned to **v0.1.0** (repo `open-telemetry/semantic-conventions-genai`, tagged 2026-11-21).
- LiteLLM (`1.113.5`) has no reliable logprob capability flag, and it drops logprobs for `ollama`/`ollama_chat`.
  Use our own probed capability registry. Logprob judge = **local Ollama on CPU** via native `/api/chat` (no vLLM, no GPU).
- DeepEval (`4.3.7`): `SingleTurnParams` (not `LLMTestCaseParams`).

## Commands
```bash
source .venv/bin/activate && make setup        # fresh clone: venv + install from requirements.lock + code-runner image
source .venv/bin/activate && make lint          # ruff check + ruff format --check + mypy --strict
source .venv/bin/activate && make test          # pytest + coverage gate (>=85% on argus/core and argus/gateway)
source .venv/bin/activate && make demo          # keyless end-to-end demo of every stage (scripted models; not results)
make serve                                      # trace viewer http://127.0.0.1:8000 ; labelling UI at /label
argus tasks build|validate|stats                # regenerate/validate data/tasks (gold = oracle runs)
argus reference build                           # data/reference (oracle trajectories)
argus run CONFIG [--estimate-only|--resumable]  # agents x tasks x seeds from a resumable queue (quota estimate first)
argus eval RUN [-e outcome -e security ...]     # programmatic graders (outcome@2, tool_calls@1, trajectory@1, claims@2, efficiency@1, security@1)
argus judge RUN --judges configs/judges.yaml    # G-Eval / Agent-as-a-Judge / panels / DeepEval -> reports/judge_costs.json
argus label plan RUN | label synth RUN | label serve
argus meta RUN --labels FILE                    # judge reliability, bias probes, corrected rates
argus leaderboard RUN | report RUN | robustness --faults RUN --injection RUN
argus ci-gate --baseline runs/fixtures/ci-lite-* --candidate RUN
argus power ... | irt RUN... --k 30 --save data/argus_lite.json | tables RUN | query RUN "SQL" | canary P M
argus gateway ledger | probe P M | discover <groq|openrouter|gemini> [--probe MODEL]
make jaeger-up / ollama-up / demo-trace         # Jaeger 2.23 (/api/v3), Ollama (compose profile "judge")
```
State lives in `.argus_cache/` (cache, ledger, quota counters: delete only on purpose). Real runs need `.env` keys.

## Architecture
- `argus/core`: trajectory schema (3 evidence channels, content-addressed ID), `RunConfig` (pre-registration, agents,
  faults, task_suite), write-once `RunStore` (+ `get_eval`, `read_evals`, manifest).
- `argus/gateway`: only path to models (cache -> budget -> quota -> backend), role-based rotation, capability registry,
  provider discovery.
- `argus/tracing`: semconv v0.1.0 spans, bucketed exporter, spans -> Trajectory (`actor`/`text_step_kind` hints).
- `argus/envs`: `base.py` (audited `@tool`s, MCP wrapper, fault hook), `retail/`, `workspace/`, `tasks.py` (TaskSpec,
  gold), `taskgen_*`, `build.py`, `artifacts.py`, `faults.py`, `canary.py`. Data: `data/tasks`, `data/tasks_injection`,
  `data/reference`, `data/golden`, `data/corpus`.
- `argus/agents`: react, plan_execute, supervisor (LangGraph), oracle, scripted test model, prompts (hashed).
- `argus/runner`: episode (channels assembled here), run (queue, estimate, metrics), reference.
- `argus/evaluators`: programmatic/, geval/ (judge, scoring, render, pairwise, deepeval_baseline, fake_judge),
  agent_judge/, panel/, jev_judge.py (TypeSafe Jev, paid), golden.py, judge_config.py, replay.py.
- `argus/meta`: agreement, bias_correction (Lee et al. port), perturb, bias_probes, labels, report.
- `argus/stats`: bootstrap, reliability, significance, power, variance, irt.
- `argus/robustness`: injection, adversary, sanitize, report, canary_check. `argus/reporting`: leaderboard, report,
  ci_gate, tables. `argus/server`: app (viewer), labeling.
- Decisions: ADR-0001..0016. Exploits: `docs/exploits.md`.

## Gotchas
- Graders are versioned; behaviour changes bump the ID (`outcome@2`, `claims@2`, judge template v2).
- Changing a task file changes its hash: rebuild `argus reference build` and `data/golden` (tests compare them).
- Scripted/fake models are test scaffolding only; never report their numbers as results.
- TypeSafe Jev (`typesafe/jev-1.14.0`) is PAID ($0.042/1M input tokens): refused at `ARGUS_BUDGET_USD=0`.
- `build_gateway(backends=...)` *adds* overrides to the real backends; never replace them.
