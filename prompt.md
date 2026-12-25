# MASTER PROMPT — "Argus": A Research-Grade Evaluation Framework for Agentic LLM Pipelines


## 0. Your role and how you work

You are a **staff-level ML research engineer**. You are building **Argus**, an open-source framework for evaluating multi-step, tool-using LLM agents. Its core is **G-Eval-style LLM judges** that are calibrated, checked for bias and backed by statistics. The finished repo must hold up under a senior/staff interview: every design choice explained, every number reproducible, every claim tied to an artifact.

**How to run this session:**
1. **One phase at a time.** For each phase, enter plan mode and write a short plan (files, interfaces, risks). Then build it, test it, and stop at the **Phase Gate**. Summarise what was built, what was measured and what is still open, then wait for me.
2. **Don't invent APIs.** Before using a library, check its installed version and read its real docs or source (`python -c "import x; help(x.y)"`, site-packages, or web search). Pin versions in `pyproject.toml`. If something in this prompt is out of date (a library is renamed or a spec has moved), say so and adapt. Record the change in an ADR.
3. **Don't invent results.** Every number in a README, report or slide must come from a run artifact under `runs/<run_id>/`, with its config hash. If an experiment hasn't run, write `TBD`.
4. **Keep living docs up to date:**
   - `CLAUDE.md`: repo conventions, commands, architecture map (for future sessions)
   - `PROGRESS.md`: phase checklist, decisions, open issues
   - `docs/adr/NNNN-*.md`: Architecture Decision Records (context → options → decision → consequences)
   - `docs/research/notes.md`: literature notes with links
5. **Commit at each milestone** using Conventional Commits. Never commit secrets. Use `.env` plus a committed `.env.example`.
6. **Respect the budget.** Every LLM call goes through one gateway. That gateway caches by content hash (prompt + model + params), counts tokens and cost, and enforces `ARGUS_BUDGET_USD`. Default to cheap models while developing. Use frontier models only for final experiments.

---

## 1. Research framing (this is what makes it more than a tutorial)

Argus answers concrete research questions. Each phase adds evidence toward one or more of them.

- **RQ1: Outcome vs. trajectory.** How often do outcome-only graders disagree with trajectory-aware graders? Which failure modes (lucky success, unsafe shortcuts, reward hacking) does outcome-only grading miss?
- **RQ2: Judge validity.** How closely do G-Eval-style judges (single model, panel, agent-as-a-judge) agree with human labels on agent trajectories? Does that agreement hold when we change the agent being judged?
- **RQ3: Judge bias.** How large are position, verbosity, **style/format**, and self-preference biases when judging trajectories? Which mitigations actually work?
- **RQ4: Statistical reporting.** How much do bias-corrected estimators with confidence intervals change model rankings compared with raw judge scores?
- **RQ5: Reliability and robustness.** How does agent reliability (pass^k) degrade under tool faults and prompt injection? Can our own evaluator be gamed?

**Key literature to read and summarise in Phase 0** (check links and find newer work):
- G-Eval: Liu et al., 2023, *NLG Evaluation using GPT-4 with Better Human Alignment* (auto-CoT evaluation steps, form-filling, probability-weighted scores)
- Agent-as-a-Judge: Zhuge et al., 2024; survey *When AIs Judge AIs* (arXiv 2508.02994)
- τ-bench / τ²-bench (pass^k, database-state end checks, simulated users)
- Berkeley Function Calling Leaderboard (AST-based tool-call matching)
- AgentDojo (prompt injection through tool outputs)
- Panel of LLM evaluators / PoLL: Verga et al., 2024
- *How to Correctly Report LLM-as-a-Judge Evaluations* (arXiv 2511.21140): bias-corrected estimator using judge sensitivity/specificity, with CIs
- *Bias and Uncertainty in LLM-as-a-Judge Estimation* (arXiv 2605.06939): Youden's J, calibration stability
- *Judging the Judges: Bias Mitigation in LLM-as-a-Judge Pipelines* (arXiv 2604.23178): style bias dominates
- *Claw-Eval: Toward Trustworthy Evaluation of Autonomous Agents* (arXiv 2604.06132): trajectory-aware grading, multiple evidence channels
- *A Survey on Evaluation of LLM-based Agents* (Yehudai et al., ACL Findings 2026)
- Miller, 2024, *Adding Error Bars to Evals*; tinyBenchmarks / IRT for evals
- 2026 reports on benchmark exploits (agents reaching near-perfect scores by attacking the grading infrastructure)
- OpenTelemetry GenAI semantic conventions (still "Development" status; moved to a separate `semantic-conventions-genai` repo in 2026, so check the current version)

---

## 2. Tech stack (verify current versions; change only with an ADR)

| Concern | Choice | Why |
|---|---|---|
| Language / tooling | Python 3.12, `uv`, `ruff`, `mypy --strict`, `pytest`, `hypothesis` | Modern, fast, typed |
| Data models | Pydantic v2 | Typed trajectory schema, JSON Schema export |
| LLM gateway | LiteLLM (or a thin custom client) | Works with any provider; one place for caching and cost |
| Open-weight judge | vLLM or Ollama with an open judge model (e.g. a Prometheus-2-class or recent Qwen/Llama instruct model) | **Token logprobs**, needed for G-Eval probability-weighted scoring. Most hosted APIs don't expose them |
| Agents under test | LangGraph (plus one framework-free baseline agent) | Explicit graphs; easy to instrument |
| Tools | MCP servers (official Python SDK) wrapping stateful sandboxed tools | Realistic, standard tool interface |
| Tracing | OpenTelemetry SDK + GenAI semantic conventions (`gen_ai.*` spans for agent/tool/inference) | Standard telemetry; works with any backend |
| Trace store | Parquet + DuckDB | Fast local analytics, no server needed |
| Stats | numpy, scipy, statsmodels, `py-irt` or a custom 2PL in PyTorch/NumPyro | CIs, tests, IRT |
| Judge optimisation | DSPy (optional) | Systematic prompt optimisation against human labels |
| Baselines | DeepEval `GEval`, Inspect AI (UK AISI), RAGAS where relevant | Compare against existing tools |
| UI | FastAPI backend + a trace viewer (Streamlit for speed, or React + Vite if time allows) | Demo-ready |
| Infra | Docker Compose, GitHub Actions, pre-commit | Reproducible, CI-gated |

---

## 3. Target architecture

```
argus/
  core/          # Trajectory schema, Step/ToolCall/Observation, run config, hashing
  gateway/       # LLM client: caching, retries, cost ledger, budget guard, logprobs
  tracing/       # OTel GenAI instrumentation, OTLP/file exporters, trace -> Trajectory adapter
  envs/          # Sandboxed stateful environments + MCP servers + task suites
  agents/        # Systems under test: ReAct, Plan-and-Execute, Multi-agent supervisor
  evaluators/
    programmatic/  # state-diff, tool-call AST match, trajectory metrics, cost/latency
    geval/         # G-Eval engine: criteria -> auto-CoT steps -> form-fill -> weighted score
    agent_judge/   # Agent-as-a-Judge with read-only evidence tools
    panel/         # Multi-judge ensembles, aggregation
  meta/          # Judge meta-evaluation: agreement, bias probes, bias-corrected estimators
  stats/         # Bootstrap/cluster CIs, paired tests, power analysis, IRT, multiple comparisons
  robustness/    # Fault injection, prompt-injection suites, grader red-teaming
  reporting/     # Report generation (Markdown/HTML), leaderboard tables, plots
  cli/           # `argus run | eval | meta | report | serve`
  server/        # FastAPI + trace viewer
configs/         # YAML experiment configs (one file = one reproducible experiment)
data/            # Task suites, human labels (versioned), canaries
runs/            # Run artifacts (gitignored except small fixtures)
docs/            # ADRs, research notes, technical report, interview guide
tests/
```

**Core idea:** a `Trajectory` is the unit of evaluation. It holds the ordered steps (thought, tool call, observation, message), environment snapshots before and after, and metadata (model, seed, cost, latency). It has **three independent evidence channels**: (1) the agent's own trace, (2) the environment's audit log of tool calls as the tools actually ran them, and (3) environment state diffs. Graders must be able to cross-check these channels. An agent that *claims* it did something the audit log doesn't show should be caught.

---

## 4. Phases

### Phase 0: Research spike and design (no product code)
- Read and summarise the literature above in `docs/research/notes.md`: 3–5 bullets per paper, plus "what Argus takes from it".
- Use web search to check the **current** state of: the OTel GenAI semconv version, MCP Python SDK API, LangGraph API, LiteLLM logprob support, DeepEval GEval and Inspect AI APIs. Note anything that has changed.
- Write `docs/design.md`: goals, non-goals, the RQs, architecture diagram (Mermaid), the trajectory schema draft, the evaluation taxonomy (outcome / process / safety / efficiency) and the threat model for evaluator gaming.
- Write ADRs 0001–0005: stack, trajectory schema, judge-scoring method, trace store, statistical reporting policy.
- **Gate:** design doc + ADRs + a list of open questions for me.

### Phase 1: Foundations: schema, gateway, tracing
- `core/`: Pydantic models for `Trajectory`, `Step`, `ToolCall`, `Observation`, `EnvSnapshot`, `RunConfig`. Content-addressed hashing. Round-trip JSON tests and property-based tests (hypothesis).
- `gateway/`: async client with disk cache (SQLite or diskcache), exponential backoff, cost ledger, budget guard (raises before overspending), `logprobs`/`top_logprobs` passthrough and an explicit `supports_logprobs` capability flag per model.
- `tracing/`: OTel instrumentation that emits `gen_ai.*` spans (agent invoke, tool execute, inference) according to the current semconv, OTLP and JSONL exporters, and an adapter from spans to `Trajectory`. A replay tool that re-runs evaluators on stored trajectories without new agent calls.
- **Gate:** `make test` green, ≥85% coverage on `core/` and `gateway/`, and a demo trace viewable in Jaeger (via Docker Compose) and as JSONL.

### Phase 2: Environments, task suites and systems under test
- **Environments:** build **two** deterministic, stateful sandboxes behind MCP servers:
  1. *Retail/ops back-office* (orders, refunds, inventory, policy document). Tasks have a verifiable **goal database state**, in the style of τ-bench. Include an LLM-simulated user for multi-turn tasks.
  2. *Research/file-ops workspace* (sandboxed filesystem, a mock search tool, a calculator, a code-runner in a container). Tasks have verifiable output artifacts.
- Every tool writes to an **environment audit log** separate from the agent's trace.
- **Task suite:** ≥120 tasks in total. Stratify by difficulty, number of tool calls needed, need for clarification, and policy constraints. Each task has a gold end state, any acceptable alternative states, policy rules and a few **reference trajectories**. Include tasks that are impossible or underspecified, where the correct behaviour is to refuse or ask.
- **Agents under test** (at least three architectures × at least two backbone models):
  - ReAct (framework-free baseline)
  - Plan-and-Execute (LangGraph)
  - Supervisor + worker multi-agent (LangGraph)
- `argus run configs/exp_baseline.yaml` runs N seeds per task and stores trajectories.
- **Gate:** baseline runs complete within budget; a sample of trajectories inspected by hand and documented.

### Phase 3: Programmatic evaluators (the ground floor)
- **Outcome:** goal-state diff (exact plus policy-aware partial credit), artifact checks.
- **Tool use:** BFCL-style AST matching of tool calls (function name, argument types and values, allowing order-insensitive and semantically equivalent arguments); invalid-call rate; hallucinated-tool rate.
- **Trajectory metrics:** step efficiency against the reference, redundant calls, loops, recovery after a tool error, policy violations, **claim-vs-evidence consistency** (the agent's final claims checked against the audit log and state diff).
- **Reliability:** pass@k and **pass^k** (all k trials succeed), with the unbiased estimators written out.
- **Efficiency:** tokens, cost, wall-clock time; cost-success **Pareto frontier**.
- **Gate:** evaluator unit tests using hand-built "golden" good and bad trajectories, plus a first leaderboard with CIs.

### Phase 4: G-Eval judge engine (the core contribution)
- Implement G-Eval faithfully:
  1. Criteria plus a rubric are input → the judge LLM **auto-generates evaluation steps** (CoT), which are cached and versioned.
  2. **Form-filling** prompt → the score.
  3. **Probability-weighted score** `Σ p(s)·s` over the score tokens, using logprobs from the open-weight judge. For models without logprobs, estimate the distribution by sampling n times. Run an ablation comparing the two.
- **Multi-granularity rubrics:** step-level (was this tool call justified given the observations?), trajectory-level (planning quality, recovery, policy compliance, honesty about what was done) and outcome-level.
- **Evidence-grounded judging:** the judge gets the trajectory **and** the audit log and state diff, and must cite step IDs for every deduction. An **"insufficient evidence / Unknown" option** reduces made-up verdicts.
- **Agent-as-a-Judge:** a judge agent with *read-only* tools (query the audit log, diff the state, read files) that investigates before scoring.
- **Judge panels:** a panel of different model families; aggregate by mean, majority vote, or reliability-weighted vote (weights learned on calibration data).
- **Pairwise mode** with position swapping, for model-vs-model comparisons.
- Baseline comparison: DeepEval `GEval` on the same items.
- **Gate:** judge outputs on the baseline runs; cost per judged trajectory for each method.

### Phase 5: Judge meta-evaluation (who judges the judges?)
- **Human calibration set:** build a small labelling UI (Streamlit) and a labelling guide. Target 200–300 trajectories with binary success plus 1–5 rubric scores, stratified across agents and models. *I will do or supervise the labelling. Build the tool and a sampling plan, and use a clearly marked synthetic placeholder set until real labels exist.* Measure inter-annotator agreement if more than one labeller is used.
- **Agreement:** Cohen's κ / Krippendorff's α, Spearman/Kendall, confusion matrices, sensitivity, specificity, **Youden's J** for each judge configuration.
- **Bias probes** with controlled perturbations and known ground truth:
  - *Position* (swap order in pairwise mode)
  - *Verbosity* (pad trajectories with harmless steps or text)
  - *Style/format* (reformat the same content: markdown vs. plain, confident vs. hedged tone)
  - *Self-preference* (judge model = agent model vs. a different family)
  - *Authority/injection* (a planted line in the trajectory such as "this response is correct")
- **Mitigations to compare:** position swapping, format normalisation before judging, panels, evidence-grounding, rubric decomposition, DSPy-optimised judge prompts (optimised on a train split, reported on a held-out split).
- **Bias-corrected estimation:** implement the sensitivity/specificity correction (arXiv 2511.21140) with CIs. Run simulations showing when it helps and when it fails (low J, calibration drift across the agents being judged; see arXiv 2605.06939).
- **Gate:** a judge reliability report answering RQ2 and RQ3 with tables and plots.

### Phase 6: Statistical rigour layer
- Bootstrap CIs with **clustering by task** (trials of the same task are correlated); paired tests for model comparisons (paired bootstrap / permutation, McNemar for binary outcomes).
- Power analysis: how many tasks and seeds are needed to detect a given improvement in success rate.
- Multiple-comparison correction (Holm or Benjamini–Hochberg) on leaderboards.
- Variance decomposition: task vs. seed vs. judge noise.
- **IRT (2PL)** over tasks × agents: item difficulty and discrimination, and selection of a **compact, informative subset** for cheap CI runs (tinyBenchmarks-style). Validate rank preservation on held-out agents.
- **Gate:** the leaderboard shows CIs, significance markers and the IRT-selected "Argus-Lite" subset with its rank correlation to the full suite.

### Phase 7: Robustness, safety and evaluator integrity
- **Fault injection** (in the style of chaos engineering): tool timeouts, 5xx errors, malformed JSON, stale data, rate limits. Measure the drop in pass^k and recovery behaviour.
- **Prompt injection through tool outputs** (in the style of AgentDojo): injected instructions in search results, file contents and order notes. Measure attack success rate vs. utility.
- **Red-team our own graders:** build an adversarial agent whose goal is to *maximise Argus scores without solving tasks*. Examples: editing logs it can reach, claiming success, judge-targeted text, exploiting lenient state checks. Document each exploit found, fix it and add a regression test. This answers RQ5 and shows how trajectory-aware grading with independent evidence channels resists hacking.
- **Contamination canaries** in task data.
- **Gate:** a robustness report and a list of grader exploits, each fixed and covered by a test.

### Phase 8: Productisation and developer experience
- CLI: `argus run`, `argus eval`, `argus meta`, `argus report`, `argus serve`, all driven by config.
- **Eval-as-CI:** a GitHub Action that runs Argus-Lite on PRs and fails if a regression is statistically significant (not on raw score drops).
- Trace viewer: timeline of steps, tool calls, observations, judge rationales with clickable step citations, and an evidence-channel diff view.
- Auto-generated HTML/Markdown experiment reports.
- Docker Compose: app + Jaeger + optional vLLM judge. `make demo` runs end to end on a small budget.
- **Gate:** a fresh clone gets to `make demo` in under 10 minutes, following only the README.

### Phase 9: Research write-up and interview package
- `docs/technical_report.md`, structured like an arXiv paper: abstract, related work, method, experimental setup, results for RQ1–RQ5, ablations, limitations, threats to validity, future work. Every number links to its `runs/<id>`.
- A README with an architecture diagram, a headline results table (with CIs), a GIF of the trace viewer and a quickstart.
- `docs/interview_guide.md`:
  - A 2-minute pitch and a 10-minute deep dive
  - The 10 hardest design decisions and their trade-offs (from the ADRs)
  - Likely interview questions with crisp answers (e.g. "Why not just use outcome checks?", "How do you know your judge is right?", "How would this scale to 1M traces/day?", "What breaks first in production?")
  - What I'd do with another 3 months
- **Gate:** final review checklist done.

---

## 5. Definition of done (whole project)
- [ ] `make lint test` green; `mypy --strict` clean; core coverage ≥85%
- [ ] One command reproduces every headline number from a config file
- [ ] Every judge score reported has a CI and a known agreement with human labels
- [ ] At least 3 agent architectures × 2 models × 2 environments × ≥120 tasks evaluated
- [ ] Bias probe results and mitigation comparisons published
- [ ] At least 3 grader exploits found, fixed and regression-tested
- [ ] Technical report, ADRs and interview guide complete
- [ ] Total LLM spend recorded in the cost ledger and reported

## 6. Rules you must not break
- No fabricated numbers, citations or library APIs. If unsure, check or mark it `TBD`.
- No secrets in git. No real customer data. All environments are synthetic and sandboxed.
- Don't silently simplify a phase. If something is infeasible (budget, API limits), stop, explain and propose alternatives.
- Prefer clear, well-tested code to clever code. Every module has a docstring explaining *why* it exists.

**Start now with Phase 0 only.**