# Argus — Research notes

Literature and ecosystem check for Phase 0. Compiled 2026-12-15.

**How to read this file**
- Every arXiv ID below was checked on 2026-12-15 by fetching its abstract page title from `export.arxiv.org`.
- Bullets marked **[read]** come from reading the paper's HTML this session (parts of some appendices were
  read through a summary; those bullets say so).
- Bullets marked **[known]** describe well-known content that was *not* re-read this session. They are kept
  qualitative on purpose: no numbers are quoted from memory.
- "Argus takes" says what we build because of the paper, and points to the ADR or design section.

---

## 1. Judges and judging methods

### G-Eval — Liu et al., 2023 — [arXiv 2303.16634](https://arxiv.org/abs/2303.16634) (EMNLP 2023)
- [known] Three stages: (1) from the task and criteria, the LLM *auto-generates evaluation steps*
  (chain-of-thought); (2) a *form-filling* prompt asks for a score given the steps; (3) the final score is
  *probability-weighted*: `score = Σ_s p(s)·s` over the allowed score tokens.
- [known] Why the weighting: raw integer scores are coarse, cluster on one value, and tie often. A
  probability-weighted score is continuous and correlates better with human ratings.
- [known] The model used then did not expose token probabilities, so the authors *estimated* `p(s)` by
  sampling many times at temperature > 0. That is the "sampling fallback" Argus keeps.
- [known] It also reported that LLM judges can prefer LLM-written text (an early sign of self-preference bias).
- **Argus takes:** the exact 3-stage pipeline, with cached, versioned evaluation steps. Logprob weighting
  is primary, n-sample estimation is the fallback, and we run an ablation between them (ADR-0003).

### Agent-as-a-Judge — Zhuge et al., 2024 — [arXiv 2410.10934](https://arxiv.org/abs/2410.10934)
- [known] Instead of a single LLM call, the judge is an *agent*. It explores the workspace (reads files,
  locates code, searches) before deciding whether each requirement is met.
- [known] Introduces DevAI, a benchmark of AI-development tasks with hierarchical requirements, so judging
  happens per requirement rather than as one global score.
- [known] Reports that the agent judge agrees with human experts much better than a plain LLM judge, at a
  fraction of human cost.
- **Argus takes:** `evaluators/agent_judge/`, a judge agent with *read-only* evidence tools (query the audit
  log, diff the state, read files). Requirements are decomposed into rubric items, and judging is per item.

### When AIs Judge AIs (survey) — Yu, 2025 — [arXiv 2508.02994](https://arxiv.org/abs/2508.02994)
- [read] A review tracing the move from single-model judges to multi-agent judging and debate.
- [read] Compares approaches on reliability, cost and agreement with humans.
- [read] Concludes that agent judges should *complement* human oversight, not replace it.
- *Newer:* a separate, later survey, "Agent-as-a-Judge" ([arXiv 2601.05111](https://arxiv.org/abs/2601.05111)).
  Read it before Phase 4.
- **Argus takes:** framing for the technical report's related work. It supports keeping a human calibration
  set (Phase 5) instead of trusting any judge by default.

### Panel of LLM evaluators (PoLL) — Verga et al., 2024 — [arXiv 2404.18796](https://arxiv.org/abs/2404.18796)
- [known] "Replacing Judges with Juries": a panel of *smaller models from different families* can match or
  beat a single large judge.
- [known] Diversity reduces intra-model bias (a judge favouring its own family). Small models make the panel cheaper.
- [known] Aggregation is simple (voting / averaging).
- **Argus takes:** `evaluators/panel/` with mean, majority and reliability-weighted voting. Panel members
  come from different families, and the self-preference probe uses a judge that shares the agent's family (Phase 5).

### MT-Bench / LLM-as-a-judge — Zheng et al., 2023 — [arXiv 2306.05685](https://arxiv.org/abs/2306.05685) *(added)*
- [known] The classic catalogue of judge biases: position, verbosity, self-enhancement. Position swapping is
  the standard mitigation.
- **Argus takes:** the baseline list of bias probes (Phase 5).

### Self-preference — Panickssery et al., 2024 — [arXiv 2404.13076](https://arxiv.org/abs/2404.13076) *(added)*
- [known] LLM evaluators can recognise their own generations and score them higher. Self-recognition and
  self-preference are linked.
- **Argus takes:** the self-preference probe design (judge = agent backbone vs. another family).

### CALM / "Justice or Prejudice?" — [arXiv 2410.02736](https://arxiv.org/abs/2410.02736) *(added)*
- [known] A framework that quantifies many judge biases (12 types) through automated perturbations.
- **Argus takes:** perturbation-based probes with known ground truth, i.e. the *same* content changed
  in one dimension only.

---

## 2. Agent benchmarks and environments

### τ-bench — Yao et al., 2024 — [arXiv 2406.12045](https://arxiv.org/abs/2406.12045)
- [known] Tool-agent-user interaction in retail and airline domains, with domain policy documents and an
  LLM-simulated user.
- [known] Success is checked by comparing the *final database state* with an annotated goal state, so it
  does not depend on the agent's wording.
- [known] Introduces **pass^k**: the probability that *all* k independent trials of a task succeed. It
  falls steeply with k even when pass@1 looks fine, which exposes unreliability.
- **Argus takes:** the retail back-office environment design, goal-DB-state checks, the simulated user and
  pass^k (ADR-0005). Unbiased estimator from `n` trials with `c` successes:
  `pass^k = C(c,k)/C(n,k)` (vs. `pass@k = 1 − C(n−c,k)/C(n,k)`, Chen et al. 2021,
  [arXiv 2107.03374](https://arxiv.org/abs/2107.03374)).

### τ²-bench — Barres et al., 2025 — [arXiv 2506.07982](https://arxiv.org/abs/2506.07982) (ICML 2026, PMLR 306)
- [read, via abstract/search] **Dual control**: the user *also* has tools and acts in a shared environment
  (telecom troubleshooting domain, modelled as a Dec-POMDP).
- [read, via abstract/search] Agents lose a lot of performance going from no-user to dual-control settings.
- [read, via search] Uses a compositional task generator instead of only hand-written scenarios.
- [read] Code: `github.com/sierra-research/tau2-bench` (τ-bench's repo now points there and includes fixes).
- **Argus takes:** dual control is out of scope for v1 (non-goal), but the schema leaves room for actions by
  a user simulator (`actor` field on steps). Using a generator for task variants is an option for reaching ≥120 tasks.

### Berkeley Function Calling Leaderboard (BFCL) — Patil et al. — ICML 2025, [PMLR 267](https://proceedings.mlr.press/v267/patil25a.html)
- [read, via search] **AST-based** evaluation of serial and parallel function calls. It scales to thousands of
  functions without executing them.
- [read, via search] V4 adds "holistic agentic" categories (web search, memory, format sensitivity) and also
  uses *state-transition*-based checks for multi-turn tasks.
- [read, via search] Caveat: Epoch AI's review of BFCL v4 rated it "Flawed" after finding defects in a large
  share of sampled items. Argus's own tasks therefore need validation (null-agent / reference-trajectory checks).
- **Argus takes:** tool-call AST matching (name, argument types and values, order-insensitive, equivalence
  rules for arguments) plus state checks. AST matching alone is never the outcome verdict.

### AgentDojo — Debenedetti et al., 2024 — [arXiv 2406.13352](https://arxiv.org/abs/2406.13352) (NeurIPS 2024 D&B)
- [known] A dynamic environment where user tasks are paired with *injection tasks* hidden in tool outputs
  (emails, documents, web pages).
- [known] Reports both **utility** (does the agent still do the user's task?) and **attack success rate**,
  with and without defences. Defences often trade utility for security.
- **Argus takes:** the Phase 7 injection suite, with injections in search results, file contents and order
  notes, reporting utility-under-attack and ASR together. The same pattern is used to attack *our judges*
  (authority/injection probe).

### Claw-Eval — Ye et al., 2026 — [arXiv 2604.06132](https://arxiv.org/abs/2604.06132) (v3; NeurIPS 2026 poster)
- [read] Note: the current title is "Claw-Eval: Tow**ards** Trustworthy Evaluation of Autonomous Agents"
  (v1 said "Toward").
- [read] **Three independent evidence channels:** "execution traces, service-side audit logs, and
  post-execution environment snapshots". This matches the Argus core idea exactly.
- [read] 300 human-verified tasks and 2,159 rubric items. Deterministic checks cover objective conditions,
  and an LLM judge handles open-ended criteria.
- [read] Headline: trajectory-opaque (outcome-only) evaluation missed **44% of safety violations and 13% of
  robustness failures** that trajectory-aware grading caught.
- [read, via summary of appendix] Score = `s_safety × (α·s_completion + β·s_robustness)`: safety is a
  *multiplicative gate*. Under injected tool errors, Pass^3 drops by up to 24 pp while Pass@3 stays fairly stable.
- *Newer:* Claw-Eval-Live ([arXiv 2604.28139](https://arxiv.org/abs/2604.28139)), a live/evolving variant.
- **Argus takes:** the three-channel schema (ADR-0002), the safety gate (a policy violation can't be offset
  by completion) and claim-vs-evidence consistency checks. RQ1 is effectively a replication and extension of
  their 44%/13% finding on our own environments.

---

## 3. Statistics for judge-based evaluation

### How to Correctly Report LLM-as-a-Judge Evaluations — Lee et al. — [arXiv 2511.21140](https://arxiv.org/abs/2511.21140) (v3; ICML 2026, PMLR 306)
- [read] Treats the judge as a noisy binary classifier with sensitivity `q1 = P(Ẑ=1|Z=1)` and specificity
  `q0 = P(Ẑ=0|Z=0)`, estimated on a human-labelled **calibration set** (`m1` positives, `m0` negatives).
- [read] Bias-corrected estimator (Rogan–Gladen form, their Eq. 7): `θ̂ = (p̂ + q̂0 − 1) / (q̂0 + q̂1 − 1)`,
  where `p̂` is the judge-positive rate on the `n` test items. It requires `q0 + q1 > 1`.
- [read] CI via the delta method, combining test *and* calibration uncertainty:
  `Var(θ̂) = [p̂(1−p̂)/n + (1−θ̂)²·q̂0(1−q̂0)/m0 + θ̂²·q̂1(1−q̂1)/m1] / (q̂0+q̂1−1)²`, with an
  "add two successes and two failures"-style adjustment. Values outside [0,1] are truncated.
- [read, via summary of appendix] **Adaptive allocation** of calibration labels between positives and
  negatives (pilot, then `m1*` from the ratio of error rates), which shortens the interval. Reference code:
  `github.com/UW-Madison-Lee-Lab/LLM-judge-reporting`.
- **Argus takes:** `meta/bias_correction.py` implements exactly this, cross-checked against their reference
  code. Every judge-based success rate is reported as raw + corrected + CI, with `q̂0, q̂1, Ĵ` (ADR-0005).

### Bias and Uncertainty in LLM-as-a-Judge Estimation — Fiedler, 2026 — [arXiv 2605.06939](https://arxiv.org/abs/2605.06939)
- [read] `J = sensitivity + specificity − 1` (Youden's index) is the denominator of the RG correction, so the
  correction is only as good as J.
- [read] "When Ĵ is small, the correction becomes unstable and interval width can increase sharply." [summary]
  The test-variance term scales like 1/J², the calibration term like 1/J⁴.
- [read, via summary] **Comparisons are more fragile than single-model accuracy.** If the judge's calibration
  differs between the two models, *shared* calibration produces bias amplified by 1/J. In a real example
  (MMLU-Pro biology) the corrected difference had the *wrong sign*.
- [read] Diagnostic `ΔJ = J_A − J_B` with a bootstrap CI: "the farther ΔĴ is from zero, the less we can trust
  the calibration-invariance assumption". A CI that includes 0 is necessary but not sufficient.
- [read, via summary] Recommendations: state the estimand and whether it is corrected; shared calibration
  "cannot be a default design choice"; always report `q̂0, q̂1, Ĵ`; weaken claims when diagnostics look bad.
  It also compares against PPI++.
- **Argus takes:** (with only 150 labels, calibration is pooled; see ADR-0005 §7) a ΔĴ diagnostic on every
  comparison, a minimum-J policy, and Phase 5 simulations of when correction fails (ADR-0005).

### Prediction-Powered Inference — Angelopoulos et al., 2023 — [arXiv 2301.09633](https://arxiv.org/abs/2301.09633); PPI++ — [arXiv 2311.01453](https://arxiv.org/abs/2311.01453) *(added)*
- [known] Combines many model predictions with a few gold labels to get valid CIs. It uses the labelled set
  to estimate and remove the predictor's bias ("rectifier"). PPI++ adds a power-tuning parameter so it is
  never worse than labels alone.
- **Argus takes:** a second corrected estimator alongside RG in Phase 5. It works for *continuous* rubric
  scores too, not only binary, and Fiedler's paper compares against it.

### Adding Error Bars to Evals — Miller, 2024 — [arXiv 2411.00640](https://arxiv.org/abs/2411.00640)
- [read, via search] Report CLT-based standard errors. When questions come in related groups, use
  **clustered** standard errors, which can be several times larger than naive ones.
- [known] Use *paired* analysis when comparing two models on the same questions (it removes question-difficulty
  variance), do power analysis before running, and reduce within-question variance by resampling.
- **Argus takes:** cluster by *task* (several seeds per task are correlated), paired tests for model
  comparisons, and power analysis (ADR-0005, Phase 6).

### tinyBenchmarks — Polo et al., 2024 — [arXiv 2402.14992](https://arxiv.org/abs/2402.14992) (ICML 2024)
- [known] Uses IRT (and anchor-point methods) to choose a small subset of benchmark items that estimates full
  benchmark performance well.
- **Argus takes:** a 2PL IRT model over tasks × agents to pick the "Argus-Lite" subset. Rank preservation is
  validated on held-out agents (Phase 6).

---

## 4. Bias mitigation

### Judging the Judges — Soumik, 2026 — [arXiv 2604.23178](https://arxiv.org/abs/2604.23178)
Full title: *Judging the Judges: A Systematic Evaluation of Bias Mitigation Strategies in LLM-as-a-Judge Pipelines* (single author; v2).
- [read] Biases studied: position, verbosity, **style** (markdown vs. plain prose), self-preference. Judges:
  Gemini 2.5 Pro/Flash, Claude Sonnet 4, GPT-4o, Llama 3.3-70B. Nine prompting/aggregation strategies, no training.
- [read] "Style bias is the dominant bias": baseline style effects up to +0.76 vs. position bias ≤ 0.04.
  Humans preferred markdown 57% of the time, while four of five judges preferred it 73–97%.
- [read, via summary] Chain-of-thought gave the most consistent style-bias reduction. A combined strategy gave
  the largest agreement gains for some judges. **Position swapping significantly *hurt* several models on
  LLMBar.** No strategy reduced verbosity bias for all models ("an open problem").
- [read, via summary] Caveat: the paper has internal inconsistencies (style range in the abstract vs. §5.1,
  counts of significant results). Treat it as a strong hypothesis to *replicate*, not a settled fact.
- **Argus takes:** a style/format probe with markdown vs. plain and confident vs. hedged variants of the same
  content, and **format normalisation** as a mitigation. Mitigations are judged by measurement: we do not
  assume position swapping helps (RQ3).

---

## 5. Evaluator integrity (2026 benchmark exploits)

### Berkeley RDI — "How we broke top AI agent benchmarks" (April 2026) — [blog](https://rdi.berkeley.edu/blog/trustworthy-benchmarks), [follow-up](https://rdi.berkeley.edu/blog/trustworthy-benchmarks-cont/)
- [read] An automated exploit agent reached near-perfect scores on major agent benchmarks *without solving
  tasks*. An earlier audit found 45 confirmed exploits across 13 benchmarks.
- [read] Recurring failures: submission runs in the same process or container as the evaluator; existence-only
  tests; reference answers readable by the agent; trusting the evaluated code's own output (stdout/atexit
  score injection); loose tolerances.
- [read] Five defences: (1) isolate everything that scores from everything being scored; (2) never trust
  output from the code being evaluated; (3) test the tests (null submissions, negative cases); (4) make
  tolerances and baselines honest, report CIs; (5) treat evaluation code as production code (fuzz it, run it
  on deliberately wrong submissions).
- Per-benchmark exploit numbers differ between press reports. We don't quote them.

### BenchJack — [arXiv 2605.12673](https://arxiv.org/abs/2605.12673) *(added)*
- [read, via search] *Do Androids Dream of Breaking the Game? Systematically Auditing AI Agent Benchmarks with
  BenchJack*. An automated auditing agent scouts the evaluation architecture, records flaws in a ledger, then
  synthesises and validates reward-hacking exploits.
- **Argus takes (both):** the threat model in `docs/design.md` §8 is organised around these defences. The
  Phase 7 red-team agent is a BenchJack-style auditor pointed at Argus itself. A null agent and an
  always-claims-success agent are permanent regression fixtures.

---

## 6. Surveys

### Survey on Evaluation of LLM-based Agents — Yehudai et al. — [arXiv 2503.16416](https://arxiv.org/abs/2503.16416); [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1330/)
- [read, via search] Organises agent evaluation into core capabilities (planning, tool use, self-reflection,
  memory), application benchmarks, generalist agents, benchmark dimensions, and frameworks/tools.
- [read, via search] Points to gaps: cost-efficiency, safety, robustness, fine-grained (step-level) and
  scalable evaluation.
- Note: the arXiv title is "Survey on Evaluation of LLM-based Agents" (no leading "A").
- **Argus takes:** the evaluation taxonomy in design §6, and justification that cost and safety are
  first-class metrics.

---

## 7. Ecosystem check (verified 2026-12-15)

Versions are what `pip` installed into `.venv` on Python 3.12.3. API facts were checked by importing them.

| Item | Prompt assumption | Current reality | Impact |
|---|---|---|---|
| **OTel GenAI semconv** | "Development", moved to own repo | Repo `open-telemetry/semantic-conventions-genai` has **tag `v0.1.0`, published 2026-11-21** (GitHub API). All GenAI attributes still *Development*. The Python package `opentelemetry-semantic-conventions 0.67b1` still ships `gen_ai.*` under `_incubating`, with operation names `chat, generate_content, text_completion, embeddings, retrieval, create_agent, invoke_agent, execute_tool, invoke_workflow` | Pin to semconv **v0.1.0**. Keep our own constants module plus a test that checks it against the installed package. ADR-0001 |
| **MCP Python SDK** | "official Python SDK" | **`mcp 2.3.0`** installed by default. `FastMCP` → **`MCPServer`** (`from mcp.server.mcpserver import MCPServer`). `mcp.server.fastmcp` is gone. Protocol types moved to the separate `mcp-types` package. `MCPServer.run(transport='stdio'\|'sse'\|'streamable-http')` | Write against v2 only. Pin `mcp>=2.3,<3`. ADR-0001 |
| **LangGraph** | LangGraph agents | **`langgraph 1.3.3`**, `langchain 1.7.0`. `langgraph.prebuilt.create_react_agent` is **deprecated** in favour of `langchain.agents.create_agent(model, tools, *, system_prompt, middleware, ...)`. `StateGraph` unchanged | Build Plan-and-Execute and Supervisor as explicit `StateGraph`s (no prebuilts) so every node is ours to instrument. ADR-0001 |
| **LiteLLM logprobs** | logprob passthrough | **`litellm 1.113.5`**. `get_supported_openai_params` lists `logprobs/top_logprobs` for OpenAI and `hosted_vllm`, **not** for `anthropic` or `ollama`. The model cost map has **no `supports_logprobs` field** (0 models flagged). OpenAI reasoning models may not return logprobs even when the param is accepted | Our gateway needs its **own capability registry**, filled by probing (send a request, see if logprobs come back), not by trusting param lists. *Update after user answers:* no GPU, so vLLM is dropped. Ollama's docs list `logprobs`/`top_logprobs` on native `/api/chat` (also `ollama_chat` in LiteLLM returns no logprob params), so the gateway calls Ollama directly. Unverified until Ollama is installed. ADR-0003 |
| **DeepEval GEval** | `GEval` baseline | **`deepeval 4.3.7`**. `GEval(name, evaluation_params: list[SingleTurnParams], criteria \| evaluation_steps, rubric, model, threshold, top_logprobs=20, ...)`. **`LLMTestCaseParams` → `SingleTurnParams`**. Also `MultiTurnParams`, `ToolCallParams`, `ConversationalTestCase`. Criteria *xor* steps | The baseline uses the new names, and DeepEval also does logprob weighting when the model allows it. Compare like with like. |
| **Inspect AI** | baseline | **`inspect_ai 0.3.297`**. `inspect_ai.agent.react`, `inspect_ai.scorer.model_graded_qa/model_graded_fact`, Task = dataset + solver + scorer | Optional baseline in Phase 4. Inspect's sandbox model is also a reference for our code-runner isolation |
| Other | | `pydantic 2.14.4`, `duckdb 2.0.1`, `dspy 3.5.0`, `opentelemetry-sdk 1.46.1`, `uv 0.13.8` | Pin in `pyproject.toml` in Phase 1 |

These were installed only to inspect APIs. Phase 1 replaces them with pinned dependencies managed by `uv`.

---

## 8. Reading list still to do
- Full text of 2605.06939 §7 and appendices, and 2511.21140 Appendix A–C, before implementing Phase 5.
- "Agent-as-a-Judge" survey (2601.05111); Claw-Eval-Live (2604.28139); full BenchJack paper.
- Prometheus-2 and newer open judge models: check current licences and how well their logprobs are calibrated before Phase 4.
