# PROGRESS — Argus

## Phase checklist
- [x] **Phase 0: Research spike and design** — gate reached and answered 2026-12-15
- [x] **Phase 1: Foundations (schema, gateway, tracing)** — gate reached 2026-12-15; *waiting for the user*
- [x] **Phase 2: Environments, task suites, systems under test** — code done 2026-12-15 (user asked to build all phases' code first); real-model pilot/baseline **blocked on API keys**
- [x] **Phase 3: Programmatic evaluators** — code done 2026-12-15; golden verdicts 52/52; first *real* leaderboard TBD (needs pilot)
- [x] **Phase 4: G-Eval judge engine** — code done 2026-12-15; real judge outputs TBD (needs keys / Ollama judge model)
- [x] **Phase 5: Judge meta-evaluation** — code done 2026-12-15; real RQ2/RQ3/RQ4 numbers TBD (needs runs + 150 human labels)
- [x] **Phase 6: Statistical rigour layer** — code done 2026-12-15; real leaderboard + Argus-Lite TBD (needs runs)
- [x] **Phase 7: Robustness, safety, evaluator integrity** — code done 2026-12-15; 7 grader exploits fixed + regression-tested; real-model robustness numbers TBD
- [x] **Phase 8: Productisation and DX** — done 2026-12-15; fresh-clone gate measured: setup 98 s + demo 24 s
- [x] **Phase 9: Write-up and interview package** — drafted 2026-12-15; all results TBD until real runs

## Phase 1 deliverables and gate evidence (measured 2026-12-15)
| Gate item | Result | How measured |
|---|---|---|
| `make test` green | **103 passed**, 0 failed | `make test` |
| ≥85% coverage on `core/` and `gateway/` | **core 99.1%, gateway 97.5%** (line+branch); whole package 97% | `scripts/check_coverage.py coverage.json` |
| Lint / types | ruff clean, `mypy --strict` clean (50 files) | `make lint` |
| Demo trace in Jaeger | trace `42ae16de…` with 6 spans (1 `invoke_agent`, 3 `chat`, 2 `execute_tool`), service `argus-demo` | `make demo` + `GET /api/v3/traces/<id>` on Jaeger 2.23 |
| Demo trace as JSONL | same 6 spans in `runs/demo-trace-9ce7e7910989/traces.jsonl` | `wc -l` |
| Reproducible identity | demo re-run from cache gives the same `trajectory_id` (`sha256:907817bb…`) | `tests/test_demo_cli.py` |

Built: `argus/core` (schema, hashing, run config with mandatory pre-registration, write-once store), `argus/gateway`
(cache, ledger, fail-closed budget guard, SQLite rate limiter, capability registry, LiteLLM + direct Ollama + fake
backends, retries, role-based rotation), `argus/tracing` (semconv v0.1.0 spans, JSONL + OTLP export, spans →
Trajectory adapter), `argus/evaluators` (integrity + summary, replay with agent calls forbidden), `argus` CLI,
`Makefile`, `docker-compose.yml` (Jaeger), `configs/providers.yaml`, `.env.example`, JSON Schema in `docs/schema/`.
Hypothesis property tests cover JSON round-trip and hash stability. LLM spend: **$0**; no real API calls made
(only the fake backend; no keys are set).

## Jev decision model (2026-12-15, user request)
Added TypeSafe AI's "System One" model Jev as a judge (ADR-0016): `TypeSafeBackend` + `Gateway.decide`,
`argus/evaluators/jev_judge.py`, `configs/judges.yaml` (pinned `jev-1.14.0`), fake Jev for keyless runs, 10 tests.
**Paid** ($0.042 / 1M input tokens; no free tier stated) → refused at `ARGUS_BUDGET_USD=0` until the user decides.
Also fixed a real bug: `build_gateway` dropped the real backends whenever a fake override was passed (would have
broken real `argus run` / `argus judge`). 409 tests pass.

## Definition of done (prompt §5) — status 2026-12-15
- [x] `make lint test` green; `mypy --strict` clean; core coverage ≥ 85% (409 tests; core 99.2%, gateway 98.3%)
- [x] One command reproduces every headline number from a config file (`argus run/eval/judge/meta/report`; pipeline
      proven by `make demo`). **Headline numbers themselves: TBD.**
- [ ] Every judge score has a CI and known agreement with human labels — **needs the 150 human labels**
- [ ] 3 architectures × 2 models × 2 environments × ≥ 120 tasks evaluated — **needs API keys + a multi-week resumable run**
- [ ] Bias probe results and mitigation comparisons published — **code done; needs real judges**
- [x] ≥ 3 grader exploits found, fixed and regression-tested (7: E1–E6, E5b; `docs/exploits.md`)
- [x] Technical report, ADRs (0001–0015) and interview guide complete (report results sections are TBD by design)
- [x] Total LLM spend recorded in the ledger and reported (spend so far: **$0**; no real API calls made)

## What the user needs to do next
1. Create `.env` (`cp .env.example .env`) with `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`.
2. `argus gateway discover groq --probe openai/gpt-oss-120b`, `... openrouter`, `... gemini --probe <model>`; copy the
   Gemini RPM/RPD from AI Studio; update `configs/providers.yaml` (`verified: true`).
3. Ollama judge: `make ollama-up`, pull a small model, `argus gateway probe ollama <model>` (logprob path is still
   unverified); then choose the 7–8B judge model in `configs/judges.yaml` (currently `TBD-7b-instruct-q4`).
4. `argus run configs/exp_pilot.yaml --estimate-only`, then `--resumable`; inspect ~20 trajectories
   (`docs/phase2_inspection.md`); re-run `argus power` with the pilot's success rate; decide on MDE 0.10 vs 0.20 (ADR-0013).
5. Start the baseline (`configs/exp_baseline.yaml --resumable --profile runs/pilot-*/metrics.json`).
6. `argus label plan` + `argus label serve`; label 150; re-label 30 after a week.

## Phase 8–9 (2026-12-15)
Built: `argus/reporting/{report,ci_gate,tables}.py`, `argus/server/app.py` (trace viewer), `argus/demo_pipeline.py`,
CLI `report/serve/ci-gate/demo/tables/query`, `.github/workflows/{ci,eval-gate}.yml`, `runs/fixtures/ci-lite-*`
(CI baseline), `Dockerfile`, compose `app` service + `judge` profile, `.pre-commit-config.yaml`, `requirements.lock`,
README, `docs/technical_report.md`, `docs/interview_guide.md`, ADR-0015.
Measured: fresh-clone simulation `make setup` 98 s + `make demo` 24 s (this machine; uv cache warm; network-bound).
Found by that check and fixed: missing lock file (unlocked install re-resolved newer versions, > 10 min on this
network), and the demo crashing when the optional DeepEval extra is absent (now a visible skip).
Open: trace-viewer GIF for the README (needs a browser recording), real-model results.

## Phase 7 (2026-12-15)
Built: `argus/envs/faults.py` (+ `RunConfig.faults`), `argus/robustness/{injection,adversary,sanitize,report,canary_check}.py`,
`data/tasks_injection` (20 tasks), contamination canary, hardened graders (`outcome@2`, `claims@2`, judge template v2),
CLI `argus robustness` / `argus canary`, configs `exp_faults_smoke` / `exp_robustness_smoke`, `docs/exploits.md`,
ADR-0014. Measured: 393 tests pass; 7 exploits (E1–E6, E5b) caught by regression tests; robustness pipeline
separates a gullible scripted agent (ASR 1.0) from a normal one (ASR 0.0). Not results (scripted models).

## Phase 6 (2026-12-15)
Built: `argus/stats/{significance,power,variance,irt}.py`, leaderboard comparisons (paired cluster bootstrap +
Holm, McNemar cross-check) and variance decomposition, CLI `argus power` / `argus irt`. ADR-0013.
**Design finding (simulation, assumptions stated in ADR-0013):** 120 tasks × 1 seed → power ≈ 0.26 for +0.10,
MDE(80%) ≈ 0.20, but `exp_baseline` pre-registers MDE 0.10. Decision needed from the user (see ADR-0013).

## Phase 5 (2026-12-15)
Built: `argus/meta` (agreement, Lee et al. bias correction port + PPI++ + coverage simulation, perturbations, bias
probes, labels/plan/synthetic placeholder, reliability report with plots), `argus/server/labeling.py` (blind
keyboard-driven labelling UI), CLI `argus label plan|synth|serve` and `argus meta`, `docs/labelling_guide.md`,
ADR-0012. Measured: Phase 5 tests pass (19); the synthetic-label report on the smoke run works (pipeline only).
**Next for the user:** once real runs exist, run `argus label plan` and label 150 items (guide in docs).

## Phase 4 (2026-12-15)
Built: `argus/evaluators/geval` (criteria, evidence rendering, logprob/sample scoring, G-Eval judge, pairwise,
DeepEval baseline, fake judge), `argus/evaluators/agent_judge`, `argus/evaluators/panel`, `judge_config.py`,
`configs/judges.yaml` + `configs/judges_fake.yaml`, CLI `argus judge`. ADR-0011. Measured: 350 tests pass;
fake-judge pipeline run over 52 smoke trajectories with a per-method cost report (pipeline only).

## Phase 3 (2026-12-15)
Built: `argus/evaluators/programmatic` (`outcome@1`, `tool_calls@1`, `trajectory@1` with policy checks, `claims@1`,
`efficiency@1`), `argus/evaluators/golden.py` + `data/golden` (13 scripted cases with expected verdicts),
`argus/stats/{reliability,bootstrap}.py`, `argus/reporting/leaderboard.py`, CLI `argus eval` / `argus leaderboard`.
ADR-0010. Measured: 333 tests pass; golden verdicts 52/52; all 120 references pass the 4 graders; smoke-run
leaderboard produced (`runs/smoke-88115f95f449/reports/leaderboard.md`; scripted agents, pipeline check only).

## Phase 2 (2026-12-15)
Built: `argus/envs` (retail + workspace MCP environments, audit log, snapshots, sandboxed code runner), 120 tasks
(`data/tasks`, 70 retail + 50 workspace, gold computed by oracles), 120 reference trajectories (`data/reference`),
`argus/agents` (ReAct, Plan-and-Execute, Supervisor, oracle, scripted test model, simulated user),
`argus/runner` (episodes, resumable queue, quota estimate, metrics), configs `exp_smoke` / `exp_pilot` /
`exp_baseline`. ADR-0008, ADR-0009, `docs/phase2_inspection.md`.
Measured: `make lint` clean; 293 tests pass; smoke run `smoke-88115f95f449`: 52/52 episodes completed (scripted
model, not a result). Gate items 4–5 (pilot + baseline with real models) **blocked: no `.env` / API keys.**
Baseline estimate (defaults, unverified limits): Groq ≈102 days, Gemini ≈340 days → the pilot must measure real
per-trajectory costs before the schedule is fixed.

## After the Phase 1 gate (2026-12-15, round-2 follow-up; not Phase 2)
- Decisions recorded: option R (ADR-0006 accepted), rotation policy confirmed, DSPy dropped (ADR-0001/0005, design.md).
- `argus gateway discover` added (ADR-0007 §5): 15 new tests, 118 total passing; gateway coverage 98.0%.
- **Live check, OpenRouter public list (2026-12-15):** 13 `:free` models (report in `.argus_cache/discovery/`).
  All 13 advertise tools. 3 advertise logprobs: `liquid/lfm-3-1.7b:free`, `recursive/flint-v1.1:free` and the alias
  `~recursive/flint-latest:free`. Two IDs start with `~` (moving aliases): don't pin them.
- Ollama added to `docker-compose.yml` (`ollama/ollama:0.40.22`, localhost only).
- **Blocked:** no `.env` file exists, so Groq / Gemini / OpenRouter-key discovery hasn't run.

## Phase 0 deliverables
- `docs/research/notes.md` — 13 required sources + 9 added, all arXiv IDs checked; ecosystem/API check (§7)
- `docs/design.md` — goals, non-goals, RQs, Mermaid architecture, trajectory schema draft, taxonomy, threat model (T1–T11)
- `docs/adr/0001`–`0006` — stack, trajectory schema, judge scoring, trace store, statistical reporting, free-tier quotas
- `LICENSE` (MIT), `.gitignore`
- No product code (as required). Libraries were installed in `.venv` only to verify APIs.
- LLM spend so far: **$0**, and no LLM API calls made.

## User decisions (2026-12-15)
| # | Topic | Decision |
|---|---|---|
| 1 | Budget | `ARGUS_BUDGET_USD=0`, free tiers only; per-provider RPM/RPD limits; rotate on 429; cache everything |
| 2 | GPU | None usable (Linux, 20 GB RAM, ~60 GB disk). No vLLM. Ollama on CPU, one 7–8B Q4 judge; sampling fallback if no logprobs |
| 3 | Providers | Gemini = backbone A + judge; Groq = backbone B (gpt-oss-120b or Llama) + judge; OpenRouter `:free` = third family / fallback; Ollama = logprob judge. Panel = Gemini + Groq open model + Ollama |
| 4 | Labels | One labeller. 150 trajectories (binary), 60 with 1–5 rubric scores, 30 re-labelled a week later (intra-rater). Fast UI with keyboard shortcuts and evidence side by side |
| 5 | Docker | Installed (29.1.3) |
| 6 | Tasks / runs | 120 tasks (70 retail + 50 workspace). 1 seed on all 120, 3 seeds on a 40-task stratified subset. Estimate calls before each run, stop if over the daily quota |
| 7 | Licence / git | MIT. Claude does **not** run git; it gives commands |
| 8 | Judge cutoff | Ĵ ≥ 0.5; raw + corrected for every judge; flag those below |
| 9 | Pre-registration | Mandatory: main metric, comparison, test, α in every config; everything else exploratory |

## Decisions log
| Date | Decision | Where |
|---|---|---|
| 2026-12-15 | MCP SDK v2 (`MCPServer`), not FastMCP v1 | ADR-0001 |
| 2026-12-15 | Hand-built LangGraph `StateGraph`s; no deprecated prebuilts | ADR-0001 |
| 2026-12-15 | GenAI semconv pinned to v0.1.0 (released 2026-11-21) via local constants + drift test | ADR-0001 |
| 2026-12-15 | ~~vLLM for logprob judging~~ → **Ollama on CPU**, direct `/api/chat` client (LiteLLM drops Ollama logprobs) | ADR-0001, ADR-0003 |
| 2026-12-15 | Three separately produced evidence channels; audit log hash-chained and outside agent reach | ADR-0002 |
| 2026-12-15 | Logprob-weighted G-Eval (Ollama) + n-sample fallback (API judges, n=5) + "Unknown" token | ADR-0003 |
| 2026-12-15 | JSON source of truth → Parquet → DuckDB | ADR-0004 |
| 2026-12-15 | Cluster bootstrap by task; RG + Lee CI; **pooled** calibration (150 labels) + ΔĴ on coarse strata; Holm; Ĵ ≥ 0.5 flag; mandatory pre-registration | ADR-0005 |
| 2026-12-15 | Free-tier gateway: per-model RPM/RPD/TPM/TPD limiter, **role-based** rotation (backbone/judge never rotate), cache, pre-run quota estimate | ADR-0006 (proposed) |
| 2026-12-15 | `steps[*].span_id` excluded from trajectory identity; store keeps first copy on identical ID; fail-closed pricing; INTERNAL spans for in-process agents; follow semconv v0.1.0 provider names over the older Python package | ADR-0007 |

## Changes vs. the master prompt (things that were out of date)
1. MCP Python SDK is v2: `FastMCP` → `MCPServer`, types in `mcp-types`.
2. LangGraph `create_react_agent` deprecated → `langchain.agents.create_agent`. We use neither (explicit graphs).
3. GenAI semconv repo now has a tagged **v0.1.0** (still Development status).
4. LiteLLM has no `supports_logprobs` metadata and doesn't pass logprobs to Ollama in 1.113.5.
5. DeepEval renamed `LLMTestCaseParams` → `SingleTurnParams`; `GEval` has `top_logprobs`.
6. Paper titles: Claw-Eval is "Tow**ards**…" (v3); Yehudai et al. arXiv title has no leading "A".
7. 2604.23178 finds position swapping *can hurt* (LLMBar), so it is treated as a hypothesis, not a default mitigation.

## Round-2 answers (user, 2026-12-15)
| # | Topic | Decision |
|---|---|---|
| 1 | Sizing | **Option R** (ADR-0006): full 120-task design; high-RPD backbone A; lean prompts; API judges only on the 150 labelled + bias-probe sets; Ollama judges everything; resumable multi-week runs |
| 2 | Rotation | Confirmed: only `utility` rotates; backbone and judge pause on quota exhaustion (already implemented, ADR-0007) |
| 3 | Ollama | Docker: `ollama` service in `docker-compose.yml` (`ollama/ollama:0.40.22`, localhost only), `make ollama-up` |
| 4 | API keys | User said keys are in `.env`, but **no `.env` file existed on 2026-12-15** (only `.env.example`, with empty keys). Probing waits for it |
| 5 | DSPy | **Dropped**; all 150 labels for calibration (ADR-0001, ADR-0005 §8, design.md updated) |
| 6 | Gemini limits | Template left unfilled → read from response headers / 429 details once keys work; until then `verified: false` |

## Open issues
- Parts of 2511.21140 (Appendix A–C) and 2605.06939 (§7, appendices) were read through summaries. Re-read the
  full text before implementing Phase 5.
- Groq's rate-limit page is ambiguous (Free tab vs. "Developer plan" note). Verify with real response headers.
- Groq lists Llama 3.1 8B / 3.3 70B as production models but not in its rate-limit table. Check with the key.
- Ollama judge throughput on this CPU (i5-1235U, 12 threads) is unknown. Planned for Phase 1 but **not done**:
  Ollama isn't installed (round-2 Q3). Do it as soon as Ollama is available, before Phase 4.
- `OllamaBackend` and its logprob parsing are tested only against mocked HTTP. First real check: `argus gateway probe ollama <model>`.
- All entries in `configs/providers.yaml` are `verified: false` (model IDs and limits from docs, not from keys).
- Semconv drift: installed `opentelemetry-semantic-conventions 0.67b1` lacks v0.1.0 provider names (`ollama`, `mistral`,
  `moonshot_ai`); pinned in `tests/tracing/test_semconv_drift.py` (ADR-0007).
- Judge model choice (7–8B Q4 instruct) postponed to Phase 4 (licence + CPU speed + logprob check).
