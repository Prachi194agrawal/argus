# ADR-0005: Statistical reporting policy

- Status: Proposed (Phase 0) · Date: 2026-12-15

## Context
Raw judge "success rates" are biased by judge error (Lee et al., arXiv 2511.21140). Correcting them with a
shared calibration can *flip the sign* of model comparisons when the judge's error rates differ across models
and Youden's J is small (Fiedler, arXiv 2605.06939). Trials of the same task are correlated, so naive SEs are too
small (Miller, arXiv 2411.00640). Leaderboards compare many pairs (multiplicity).

## Decision

**1. Units and clustering.** The task is the cluster. All CIs use the **cluster bootstrap over tasks** (B = 10,000,
percentile; BCa as a check), with cluster-robust SE (CR1) as a cross-check. Default CI = 95%.

**2. Reliability.** Report pass@k and pass^k with the unbiased estimators from `n` trials, `c` successes per task:
`pass@k = 1 − C(n−c,k)/C(n,k)`, `pass^k = C(c,k)/C(n,k)`, averaged over tasks, with cluster-bootstrap CIs. `k ≤ n` always.

**3. Paired comparisons.** Agents are compared on the same tasks: paired cluster bootstrap of the difference; exact
McNemar for binary per-task outcomes (one trial or majority-of-trials); permutation test as a check.

**4. Multiplicity.** Holm correction across all pairwise leaderboard comparisons. BH (FDR) only for exploratory
screens (e.g. per-task analyses), and labelled as such.

**5. Judge-based rates.** Always report three numbers:
- raw `p̂` (judge-positive rate),
- **RG-corrected `θ̂ = (p̂ + q̂0 − 1)/(q̂0 + q̂1 − 1)`** with the Lee et al. CI (delta method including calibration
  variance; adjusted Wald; clipped to [0,1]),
- the calibration diagnostics `q̂0, q̂1, Ĵ, m0, m1`.

Implementation is cross-checked against the authors' reference code (`UW-Madison-Lee-Lab/LLM-judge-reporting`).

**6. Minimum-J policy (user-confirmed 2026-12-15).** Cutoff **Ĵ ≥ 0.5**. Raw *and* corrected estimates are reported
for **every** judge. Judges below the cutoff are **flagged** ("Ĵ below 0.5, corrected estimate unreliable") and left
out of rankings. The cutoff may be revisited after the Phase 5 simulations, and any change is a new ADR.

**7. Human labels: one labeller, 150 trajectories (user decision 2026-12-15).**
- 150 trajectories, stratified across the 6 agent configs (≈ 25 each) and both environments. All get a binary
  success label, and **60** also get 1–5 rubric scores.
- **Intra-rater reliability** replaces inter-annotator agreement: the user re-labels **30** of them about a week
  later, blind to the first labels. We report Cohen's κ (binary) and weighted κ / Spearman (rubric) with CIs. This
  measures the labeller's own consistency, *not* agreement between people. The limitation is stated in every report.
- **Consequence for calibration:** ≈ 25 labels per config is too few to estimate `q0, q1` per config with useful
  precision. So **shared (pooled) calibration is forced**. That is exactly the setting where Fiedler warns about
  comparison bias. Mitigations: (a) compute `ΔĴ` with bootstrap CIs on **coarser strata** with enough labels
  (per backbone ≈ 75, per architecture ≈ 50); (b) mark every corrected comparison "assumes calibration invariance";
  (c) report PPI++ (arXiv 2311.01453) alongside RG; (d) never claim a ranking from corrected estimates when the ΔĴ CI
  excludes 0.
- Expect **wide CIs**: with `m0 + m1 ≈ 150` the calibration-variance terms in the Lee et al. formula dominate. That is
  an honest result, and part of the RQ4 story.

**8. Calibration-set design.** Use adaptive positive/negative allocation (Lee et al.) after a pilot of ~20 labels.
Calibration items are chosen by a stratified random sample fixed *before* any judge prompt is tuned. They are kept
out of the judge-tuning data and reported separately from the unlabelled test set (the Lee et al. CI assumes the two
sets are independent). DSPy prompt optimisation would need its own labelled train split, and 150 labels can't spare one, so **DSPy is
dropped** (user, 2026-12-15): all 150 labels are used for calibration and meta-evaluation.

**9. Power.** Every experiment config states the minimum detectable effect, and a power analysis (simulation using
the clustered design) sets tasks × seeds before spending quota. The user fixed the design at 1 seed × 120 tasks plus
3 seeds × a 40-task stratified subset (pass^k uses only the subset, so k ≤ 3), and the power analysis reports what
effect sizes this design can detect.

**10. Pre-registration (user-confirmed 2026-12-15).** Every experiment config must declare, *before it runs*:
`primary_metric`, `comparison`, `test`, `alpha`. `argus run` refuses a config without them, and the config hash fixes
them. Anything not declared is reported as **exploratory**.

**11. Rendering rule.** Reports render numbers *only* from `runs/<id>/metrics.json`. A missing value renders as
`TBD`. Each table footnote cites run ID and config hash. Pre-registered primary metrics are marked; everything else is "exploratory".

## Consequences
- With 150 labels from one person, calibration is pooled. Comparison claims are weaker and carry an explicit assumption.
- Some judge configurations will be excluded from rankings by the J threshold. That is a result, not a failure.
- Reports get wider intervals than typical leaderboards. That is the point (RQ4).
- Statistical code needs its own tests: estimator unbiasedness by simulation, CI coverage checks (target 93–97% for nominal 95%).
