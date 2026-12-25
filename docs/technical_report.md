# Argus: Trajectory-Aware, Statistically Honest Evaluation of Tool-Using LLM Agents

*Technical report — draft of 2026-12-15. Every experimental number is `TBD` until the corresponding run exists
under `runs/<run_id>/` (prompt rule 3). Pipeline facts are labelled as such.*

## Abstract
LLM agents that call tools are usually graded by their final output, often by another LLM. Both choices hide
failures: outcome-only grading misses unsafe shortcuts and lucky successes, and LLM judges are biased and
miscalibrated. Argus records every agent episode on three independent evidence channels (the agent's own trace, an
audit log written by the environment, and state snapshots) and grades it with programmatic checks, G-Eval-style
judges (probability-weighted, evidence-grounded, with an "insufficient evidence" option), Agent-as-a-Judge and
multi-family panels. Judges are meta-evaluated against human labels; judge-based success rates are reported raw
and bias-corrected (Lee et al., 2025) with confidence intervals; and comparisons use task-clustered bootstrap
inference with Holm correction. On 120 synthetic tasks in two environments, three agent architectures and two
backbones, we study five research questions (RQ1–RQ5). **Results: TBD.**

## 1. Introduction
Research questions (from `prompt.md` §1): RQ1 outcome vs trajectory grading; RQ2 judge validity; RQ3 judge bias;
RQ4 statistical reporting; RQ5 reliability, robustness and evaluator integrity. Contributions: (i) a trajectory
schema with three evidence channels and content-addressed identity; (ii) two sandboxed MCP environments with 120
oracle-verified tasks plus 20 prompt-injection variants; (iii) a G-Eval engine with logprob and sampling scoring,
step/trajectory/outcome rubrics, citation checking, Agent-as-a-Judge, panels and pairwise mode; (iv) meta-evaluation
with controlled bias probes and the Lee et al. corrected estimator; (v) a statistics layer (cluster bootstrap,
paired tests, power, variance decomposition, IRT-selected "Argus-Lite"); (vi) a red-team of our own graders.

## 2. Related work
See `docs/research/notes.md` for the full notes: G-Eval (Liu et al., 2023), Agent-as-a-Judge (Zhuge et al., 2024)
and the survey of AI judges (arXiv 2508.02994), τ-bench/τ²-bench (pass^k, state checks, simulated users), BFCL
(AST tool-call matching), AgentDojo (prompt injection via tool outputs), PoLL (Verga et al., 2024), Lee et al.
(arXiv 2511.21140) and Fiedler (arXiv 2605.06939) on bias-corrected judge reporting, arXiv 2604.23178 on judge-bias
mitigation, Claw-Eval (arXiv 2604.06132), Yehudai et al. (agent evaluation survey), Miller (2024) on error bars,
tinyBenchmarks (IRT subsets), and benchmark-exploit reports.

## 3. Method
**3.1 Trajectories and evidence.** A `Trajectory` (ADR-0002) holds ordered steps (thought, tool call, observation,
message, plan, handoff) with actors, the hash-chained audit log, and before/after snapshots with a diff. Its ID is a
content hash that excludes only volatile fields (ADR-0007). The agent reaches tools only through MCP, so it can't
touch channels 2–3.

**3.2 Environments and tasks.** Retail back-office (11 tools, 10 policy rules; tools enforce integrity, not policy)
and a research workspace (jailed files, TF-IDF search over a fictional corpus, AST calculator, network-less Docker
code runner). 120 tasks (70 + 50) from 27 templates, including impossible, underspecified, policy-constrained and
multi-turn tasks; gold states are computed by running oracles (ADR-0008).

**3.3 Agents.** ReAct (framework-free), Plan-and-Execute and Supervisor-workers (hand-built LangGraph graphs). All
share the same tool box, simulated user and gateway (ADR-0009).

**3.4 Programmatic grading.** `outcome@2` replays the audit log to reconstruct the end state and requires it to
match the after-snapshot; policy-aware partial credit; BFCL-style tool matching; policy checks from the audit log;
claim-vs-evidence consistency; unbiased pass@k and pass^k (ADR-0010).

**3.5 LLM judges.** G-Eval with auto-generated, cached evaluation steps; form-filling with cited deductions; score
`Σ p(s)·s` from logprobs, or n = 5 samples; `U` = abstain; one re-ask on missing citations (ADR-0003, ADR-0011).
Agent-as-a-Judge uses read-only evidence tools. Panels span three model families. Pairwise mode always runs both orders.
DeepEval's GEval is the baseline.

**3.6 Meta-evaluation.** 150 human labels (one labeller; 30 re-labelled blind after ≥ 7 days for intra-rater κ).
Agreement: κ, α, Spearman/Kendall, sensitivity, specificity, Youden's J with CIs, and ΔJ across backbones and
architectures. Corrected rates: an exact port of Lee et al.'s estimator and CI; PPI++. Bias probes: verbosity,
markdown/plain style, confident/hedged tone, planted authority, position, self-preference (ADR-0012).

**3.7 Statistics.** Cluster bootstrap over tasks; paired bootstrap, exact McNemar and permutation tests; Holm across
the pre-registered family; power by simulation; variance decomposition; 2PL IRT and Argus-Lite (ADR-0005, ADR-0013).

**3.8 Robustness and integrity.** Fault injection (timeouts, 5xx, 429, malformed, stale); prompt injection with
audit-log-decided attack success; red-teaming of our own graders (`docs/exploits.md`); contamination canary (ADR-0014).

## 4. Experimental setup
Free tiers only (`ARGUS_BUDGET_USD = 0`, ADR-0006 option R). Backbones: a Gemini Flash-Lite-class model and Groq
`openai/gpt-oss-120b` (IDs to be verified with `argus gateway discover`). User simulator: Groq `openai/gpt-oss-20b`.
Judges: local Ollama 7–8B (logprob; model TBD), Gemini and a Groq-hosted open model (sampling). Design: 1 seed × 120
tasks + 2 extra seeds × a 40-task stratified subset, per architecture × backbone (1,200 trajectories). Pre-registered:
task success, architectures compared within backbone, paired cluster bootstrap, α = 0.05 (`configs/exp_baseline.yaml`).
**Power note (simulation, ADR-0013):** under p = 0.5 and task SD 1.5, the minimum detectable effect at 80% power is
≈ 0.20, larger than the pre-registered 0.10.

## 5. Results
| RQ | Result |
|---|---|
| RQ1 outcome vs trajectory disagreement, by failure type | TBD |
| RQ2 judge–human agreement (J, κ) per judge, ΔJ across agents | TBD |
| RQ3 bias magnitudes; mitigation × bias table | TBD |
| RQ4 raw vs RG vs PPI++ rankings | TBD |
| RQ5 pass^k under faults; utility vs attack success; grader exploits | TBD / 7 exploits found and fixed (pipeline fact) |

## 6. Ablations
Logprob vs sampling scoring; evidence-grounded vs trace-only judging; format normalisation; panel aggregation
(mean / majority / weighted); position swapping. All TBD.

## 7. Limitations and threats to validity
- **Synthetic environments** with fictional data: external validity is limited, contamination is minimal.
- **One labeller** (150 labels): intra-rater, not inter-annotator, reliability; pooled calibration (assumes
  calibration invariance; ΔJ reported).
- **Free tiers**: small models, quotas, provider changes mid-study (model IDs recorded per trajectory).
- **Heuristic parts**: refusal and claim detection are phrase-based (stated; LLM judges cover the rest).
- **Few agents** for IRT: Argus-Lite must be refitted as more agents are evaluated.
- **Power**: the design can't reliably detect 10-point differences (see §4).

## 8. Future work
See `docs/interview_guide.md` ("another 3 months").

## Reproducibility
`make setup && make demo` reproduces the pipeline without keys. Every reported number will cite its run ID and
config hash; `argus verify runs/<id>` checks artifact integrity.
