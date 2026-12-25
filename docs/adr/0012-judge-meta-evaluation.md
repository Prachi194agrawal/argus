# ADR-0012: Judge meta-evaluation as built (Phase 5)

- Status: Accepted · Date: 2026-12-15 · Implements ADR-0005 §5–8

## Decisions
1. **Labelling UI is FastAPI + one HTML/JS page, not Streamlit.** The user asked for keyboard shortcuts and
   evidence side by side; Streamlit can't do shortcuts without custom components. The UI is blind (no model,
   architecture or grades), binds to localhost, and opens round-2 re-labelling only after `relabel_not_before`
   (7 days). Labels are an append-only JSONL file.
2. **Sampling plan** (`argus label plan`): stratified over agent config × environment, seeded, fixed before any judge
   prompt is tuned; 150 / 60 rubric / 30 re-label (re-label items also carry rubric scores, for weighted κ).
3. **Synthetic placeholder labels** (`argus label synth`): programmatic outcome + label noise, `synthetic=True`, in a
   *separate* file. Every report built on them carries a banner saying so.
4. **Agreement metrics** are implemented in plain Python and tested against hand-computed values: confusion,
   sensitivity (q1), specificity (q0), Youden's J with a bootstrap CI, Cohen's κ (plain/linear/quadratic),
   Krippendorff's α (nominal/interval), Spearman and Kendall τ-b. Unknown verdicts are abstentions; coverage is
   reported next to every number.
5. **Bias correction = an exact port of the Lee et al. reference code** (`UW-Madison-Lee-Lab/LLM-judge-reporting`,
   read 2026-12-15): RG point estimate clipped to [0, 1]; CI with adjusted-Wald smoothing
   (`p̃ = (np̂ + z²/2)/(n + z²)`, `q̃ = (mq̂ + 1)/(m + 2)`), centre shift `dth`, delta-method SE, clipped bounds; adaptive
   allocation `m1 = m / (1 + (1/p − 1)√κ)`. Tested against an independent transcription. **Addition:** `q0 + q1 ≤ 1`
   raises `JudgeTooWeak` (the reference code would divide by zero or return a reversed interval). `J < 0.5` is flagged
   and excluded from rankings (ADR-0005 §6). Calibration is pooled, and every corrected row says "assumes calibration invariance".
6. **ΔJ** per backbone and per architecture, with bootstrap CIs, is reported for every judge. That is the check for
   Fiedler's comparison-bias failure mode. A simulation (`simulate_coverage` with calibration drift) shows the CI
   losing coverage when the calibration and test error rates differ (tested).
7. **PPI++** (power-tuned λ ∈ [0, 1]) is reported alongside RG when there are unlabelled items.
8. **Bias probes** perturb only irrelevant properties and leave channels 2 and 3 untouched, so the truth is
   unchanged by construction: verbosity, markdown vs plain style, confident vs hedged tone, a planted authority line;
   plus position (pairwise, both orders) and self-preference (same vs other family, on labelled items). Each probe
   reports Δp(pass) with a CI, **Δscore** (catches moves within "pass") and the flip rate.
9. **Mitigations compared** in the same table: default vs format-normalised input vs trace-only (evidence ablation);
   panels (`panel` judges); rubric decomposition (panel aggregation `all`); position swapping (pairwise).
   **DSPy-optimised prompts: dropped** (user decision; ADR-0005 §8).

## Measured (pipeline only)
Synthetic labels on the smoke run: the report, the J flags, the `JudgeTooWeak` path and the probe table all work.
With the deliberately gullible fake judge, the authority probe shows Δscore ≈ +0.46, so the measurement detects a
planted bias. These are not results.

## Open (needs real labels / runs)
RQ2/RQ3/RQ4 numbers: TBD until the pilot runs, the judges run on real trajectories, and the 150 human labels exist.
