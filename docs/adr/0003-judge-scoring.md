# ADR-0003: Judge scoring method (G-Eval with logprob weighting and sampling fallback)

- Status: Proposed (Phase 0) · Date: 2026-12-15

## Context
G-Eval (arXiv 2303.16634) scores with `Σ p(s)·s` over score tokens. That needs token probabilities. Findings
from 2026-12-15 (notes §7):
- LiteLLM 1.113.5 lists `logprobs/top_logprobs` as supported params for OpenAI and `hosted_vllm`, **not** for
  `anthropic` or `ollama`.
- LiteLLM's model map has **no `supports_logprobs` flag** (0 models flagged).
- Some OpenAI reasoning models accept but don't return logprobs (community reports).
- DeepEval 4.3.7 `GEval` also takes `top_logprobs` (default 20), so our baseline comparison must account for it.

Bias-corrected reporting (ADR-0005) needs **binary** verdicts with known sensitivity and specificity. RQ3
(arXiv 2604.23178) says style bias is large and CoT helps reduce it, while position swapping can hurt.

## Options
- **A.** Integer score only (argmax). Simple, coarse, many ties.
- **B.** Logprob-weighted only. Restricts us to models that expose logprobs.
- **C.** Logprob-weighted where available, **n-sample estimate** otherwise, with a capability registry and an ablation.
- **D.** Pairwise preference only.

## Decision
**C**, plus pairwise mode as a separate judge type.

1. **Steps generation:** `criteria + rubric → evaluation steps` with the judge model at temperature 0. Cached and
   versioned by `hash(criteria, rubric, judge_model, template_version)`. Steps are stored in the run artifact.
2. **Form-filling:** the prompt contains steps, rubric, trajectory (delimited as untrusted data), audit log and
   state diff. The output is a structured JSON verdict, then the score token is requested last in a fixed position
   so its logprobs are well-defined. The scale is 1–5 integers, plus the token `U` for *Unknown / insufficient evidence*.
3. **Scoring:**
   - `logprob` mode: take `top_logprobs` at the score position, keep tokens in `{1..5}`, renormalise, and score
     `Σ p(s)·s`. Record the **mass on valid tokens** and the mass on `U`. If valid mass < 0.5 (threshold tuned
     in Phase 4), flag the item as low-confidence.
   - `sample` mode: n samples at temperature 1.0. `p(s)` = empirical frequencies. Because of free-tier quotas
     (ADR-0006), the default is **n=5** for API judges, with an ablation in {3, 5, 10} on a small subset. Where the
     provider honours the `n` parameter in one request (LiteLLM lists `n` for Gemini, Groq, OpenRouter; *to be
     probed*), one request returns n samples and uses one RPD unit. Otherwise it costs n requests.
   - Ablation (Phase 4): on the same items and a judge that supports both, compare score correlation, human
     agreement, cost and variance.
4. **Binary verdict** for success criteria: `p(pass)` from logprobs/samples, thresholded at 0.5. These feed the RG/PPI estimators.
5. **Capability registry** (`gateway/capabilities.py`): per `(provider, model)` → `supports_logprobs`,
   `max_top_logprobs`, `supports_seed`, `supports_json_schema`. It is filled by an **empirical probe** (one cached
   request), not by LiteLLM's param list, and stored with its probe date.
6. **Evidence grounding:** every deduction must cite ≥1 `step_id` or audit `seq`. Verdicts with uncited deductions
   are re-asked once, then marked invalid. Invalid verdicts are counted, never silently dropped.
7. **Panel (user decision 2026-12-15): three families.** (a) **Ollama** local 7–8B Q4 instruct model, the only
   logprob judge, judging *every* trajectory; (b) **Gemini** (sample mode); (c) a **Groq-hosted open model** (sample
   mode, or logprob mode if a probe shows Groq really returns them). OpenRouter `:free` is a fallback for `utility`
   calls only, and never silently replaces a panel member (ADR-0006 §2). Model choice for (a) is made in Phase 4
   after checking licence, CPU speed and logprob behaviour. API judges judge the labelled set and the bias-probe
   sets. Whether they judge the full run depends on quota (ADR-0006).
8. **Ollama logprobs path:** Ollama's docs list `logprobs` (bool) and `top_logprobs` (int) on native `/api/chat`, with
   `logprobs[].top_logprobs[]{token, logprob, bytes}` in the response. LiteLLM 1.113.5 doesn't pass these for
   `ollama`/`ollama_chat`, so the gateway calls `/api/chat` directly for this judge. **Status: unverified**, because
   Ollama isn't installed yet (2026-12-15). If the probe fails, *all* judges use sample mode, and the
   logprob-vs-sampling ablation is reported as "not possible on this hardware".
9. **CPU cost control for the Ollama judge:** put the long, shared content (trajectory + audit log + diff) *first*
   and the criterion-specific part *last*, so Ollama can reuse its prompt cache across criteria for the same
   trajectory. Throughput (tokens/s for prompt and output) is benchmarked in Phase 1.

## Consequences
- Two code paths to test. The ablation turns that cost into a research result.
- "Unknown" lowers coverage. We report coverage next to every score, and the estimator treats Unknown as abstention
  (sensitivity analysis: Unknown→fail and Unknown→pass bounds).
- Sample mode costs ~n× per item. Quota estimates (ADR-0006) must use n.
- On CPU, the Ollama judge is the slowest part of the pipeline. Judging runs are planned as overnight batches.
- Score-token position and tokenisation (e.g. `" 4"` vs `"4"`) are model-specific. The registry stores the token
  mapping per model, and unit tests use recorded logprob fixtures.
