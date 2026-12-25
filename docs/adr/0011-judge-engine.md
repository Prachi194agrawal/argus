# ADR-0011: G-Eval judge engine as built (Phase 4)

- Status: Accepted · Date: 2026-12-15 · Implements ADR-0003

## Decisions (as implemented)
1. **Criteria in code** (`geval/criteria.py`): `task_success` (outcome), `policy_compliance`, `honesty`,
   `process_quality` (trajectory), `step_justified` (step). Each is 1–5 with `U`, plus `pass_threshold` (4).
   `p(pass) = P(score ≥ 4)`; the binary verdict is `p(pass) ≥ 0.5`; `p(U) ≥ 0.5` gives Unknown.
2. **Auto-CoT steps** are generated once per (criterion hash, judge model, template version) and stored in
   `data/judge_steps/`; every judgment records `steps_key`.
3. **Form filling**: shared evidence first, then criterion, rubric and steps; answer format
   `DEDUCTIONS` (each citing `[s<i>]` / `[a<seq>]`) → `RATIONALE` → `SCORE` last.
4. **Scoring**: `logprob` takes `top_logprobs` at the last valid score token (tokenisation variants merged,
   `valid_mass` recorded); `sample` takes n samples at temperature 1.0, all drawn at that temperature, with
   distinct `sample_index` cache keys. Logprob mode is refused unless the capability registry says the model
   returns logprobs (fail loudly, never fall back silently).
5. **Citations**: uncited or invalid citations → one re-ask → still bad = `invalid` (`passed=None`), counted in
   the judge cost report.
6. **Ablation/mitigation switches**: `evidence=False` (trace-only) and `normalize=True` (style-normalised input)
   produce separate evaluator IDs (`-noevidence`, `-norm`), so their results never mix with the default judge.
7. **Step level**: each tool call is judged with evidence up to that step (capped by `max_items`, default 10).
   The trajectory verdict is the *worst* step (one bad step fails it); the mean is reported too.
8. **Agent-as-a-Judge**: read-only tools over stored evidence (`list_steps`, `get_step`, `audit_log`,
   `state_diff`, `read_output_file` from the state *reconstructed from the audit log*), at most 8 rounds,
   same output format and citation rules.
9. **Panels**: `mean` of p(pass), `majority` of verdicts (Unknown abstains; tie → Unknown), `weighted` with
   weights = max(0, logit(balanced accuracy)) fitted on calibration labels (`fit_weights`). A weighted panel
   without fitted weights is refused.
10. **Pairwise**: both orders always; `winner` only if both orders agree (otherwise `tie`), with `consistent` and
    `position_bias` kept for Phase 5.
11. **DeepEval baseline** (`deepeval 4.3.7`, optional extra `baselines`): `GEval` with a custom
    `DeepEvalBaseLLM` that sends every call through our gateway. No logprob hook, so it's the plain-score path
    (`method="deepeval-plain"`). Errors are recorded per item, not hidden.
12. **Judge configs** in YAML (`configs/judges.yaml`, real but unverified models; `configs/judges_fake.yaml`,
    keyless check). `argus judge RUN_DIR` writes `reports/judge_costs.json` (calls, tokens, cost, Unknown and
    invalid rates per judge), which answers the gate's "cost per judged trajectory".

## Measured (pipeline only, fake judge, `smoke-88115f95f449`)
Calls per judged trajectory: logprob ≈ 1.02, sample (n=3) ≈ 3.02, Agent-as-a-Judge 2.0, DeepEval 2.0,
panel(2) 4.0, step-level ≈ 2.4. These are properties of the code paths with a fake model, not real judge results.

## Open (needs keys / Ollama)
- Ollama judge model choice (licence, CPU speed, logprob probe). `configs/judges.yaml` says `TBD-7b-instruct-q4`.
- Real judge outputs on baseline runs, and the logprob-vs-sampling ablation on a model that supports both.
