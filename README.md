# Argus — evaluating tool-using LLM agents, and the judges that grade them

Argus is a research-grade evaluation framework for multi-step, tool-using LLM agents. Its core is **G-Eval-style
LLM judges** that are calibrated against human labels, probed for bias, and reported with honest statistics. Every
trajectory carries **three independent evidence channels**: the agent's own trace, an audit log written by the
environment, and before/after state snapshots. So an agent that *claims* to have done something the evidence
doesn't show gets caught.

> **Status (2026-12-15):** all nine phases are built and tested with keyless scripted models (409 tests,
> `mypy --strict` clean). **No real-model experiment has run yet.** Every headline number below is `TBD` until
> the pilot and baseline runs exist (see `PROGRESS.md`).

## Quickstart (no API keys, ~5 minutes)

Requirements: Linux or macOS, Python 3.12, Docker (for the sandboxed code runner).

```bash
git clone https://github.com/Prachi194agrawal/argus.git && cd argus
make setup          # creates .venv, installs Argus (+dev tools), pulls python:3.12-slim
make demo           # keyless end-to-end run of every stage (scripted models)
make serve          # trace viewer on http://127.0.0.1:8000
```

`make demo` runs 3 agent architectures and an oracle on a 13-task slice, all programmatic graders, LLM judges
(with a deterministic fake judge), synthetic placeholder labels → a judge-reliability report and bias probes, the
leaderboard with CIs, a prompt-injection and a fault-injection run → a robustness report, and an experiment
report (`runs/smoke-*/reports/report.html`). **The demo checks the pipeline; its numbers are not results.**

## Running real experiments (free tiers, `ARGUS_BUDGET_USD=0`)

```bash
cp .env.example .env && chmod 600 .env       # add GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY
argus gateway discover groq --probe openai/gpt-oss-120b     # real model IDs + limits (then edit configs/providers.yaml)
argus run configs/exp_pilot.yaml --estimate-only           # quota estimate before spending anything
argus run configs/exp_pilot.yaml --resumable               # 20-task pilot, resumable across days
argus eval runs/pilot-*                                     # programmatic graders
argus judge runs/pilot-* --judges configs/judges.yaml       # G-Eval / Agent-as-a-Judge / panel / DeepEval
argus label plan runs/pilot-* && argus label serve          # human labels (docs/labelling_guide.md)
argus meta runs/pilot-*                                     # judge reliability, bias probes, corrected rates
argus report runs/pilot-*                                   # Markdown + HTML report
```

## Architecture

```mermaid
flowchart LR
  subgraph Systems under test
    R[ReAct] & P[Plan-and-Execute<br/>LangGraph] & S[Supervisor + workers<br/>LangGraph]
  end
  G[(LLM gateway<br/>cache · ledger · budget · quotas)]
  E1[Retail env<br/>MCP tools] & E2[Workspace env<br/>MCP tools · sandbox]
  R & P & S -->|all model calls| G
  R & P & S -->|MCP tool calls| E1 & E2
  E1 & E2 -->|audit log + snapshots| T[(Trajectory<br/>3 evidence channels)]
  R & P & S -->|OTel gen_ai spans| T
  T --> PG[Programmatic graders<br/>outcome · tool AST · policy · claims]
  T --> J[G-Eval judges · Agent-as-a-Judge · panels]
  J --> M[Meta-evaluation<br/>κ · J · bias probes · RG/PPI++]
  PG & M --> ST[Stats<br/>cluster bootstrap · Holm · power · IRT]
  ST --> REP[Reports · leaderboard · CI gate · viewer]
```

| Package | What it does |
|---|---|
| `argus/core` | Trajectory schema (content-addressed), run config with mandatory pre-registration, write-once run store |
| `argus/gateway` | The only path to any model: disk cache, cost ledger, fail-closed budget guard, per-provider RPM/RPD/TPM/TPD limits, role-based rotation, logprob capability registry |
| `argus/tracing` | OpenTelemetry GenAI semconv v0.1.0 spans → JSONL/Jaeger; spans → `Trajectory` |
| `argus/envs` | Retail (τ-bench style) and workspace (sandboxed files, search, calculator, Docker code runner) environments behind MCP; 120 tasks with oracle-computed gold states; 20 prompt-injection variants; fault injection |
| `argus/agents` | ReAct, Plan-and-Execute, Supervisor; simulated user; scripted test models |
| `argus/evaluators` | Programmatic graders, G-Eval engine (logprob + sampling), Agent-as-a-Judge, panels, pairwise, DeepEval baseline, TypeSafe **Jev** "System One" judge (calibrated probabilities; paid, ADR-0016) |
| `argus/meta` | Agreement metrics, Lee et al. bias correction, PPI++, perturbation bias probes, labels |
| `argus/stats` | Cluster bootstrap, McNemar, permutation, Holm/BH, power simulation, variance decomposition, 2PL IRT / Argus-Lite |
| `argus/robustness` | Prompt injection, red-team adversary, grader sanitisation, robustness report, contamination canary |
| `argus/reporting`, `argus/server` | Leaderboard, experiment report, CI gate, Parquet/DuckDB tables, trace viewer, labelling UI |

## Headline results

| Question | Result |
|---|---|
| RQ1 — how often outcome-only and trajectory-aware grading disagree | TBD (pilot) |
| RQ2 — judge agreement with human labels (J, κ) | TBD (150 human labels) |
| RQ3 — bias sizes and which mitigations work | TBD (bias probes on real judges) |
| RQ4 — raw vs bias-corrected rankings | TBD |
| RQ5 — pass^k under faults; attack success vs utility | TBD |

Validated so far (pipeline facts, not experiment results): 13 golden trajectories, 52 expected grader verdicts all
matched; all 120 oracle references pass every programmatic grader; 7 grader exploits found by red-teaming, fixed
and regression-tested (`docs/exploits.md`).

## Documentation
`docs/design.md` (design), `docs/adr/` (16 decision records), `docs/research/notes.md` (literature),
`docs/technical_report.md`, `docs/interview_guide.md`, `docs/labelling_guide.md`, `docs/exploits.md`, `PROGRESS.md`.

## Licence
MIT. All environments and data are synthetic. Task data carries a contamination canary (`argus/envs/canary.py`).
