# ADR-0013: Statistical rigour layer as built (Phase 6)

- Status: Accepted · Date: 2026-12-15 · Implements ADR-0005 §1–4, §9

## Decisions
1. **Leaderboard significance**: every agent is compared with the top-ranked one by a **paired cluster bootstrap**
   of the per-task difference (the pre-registered test family), Holm-adjusted across the family. Exact McNemar on
   per-task majority outcomes is reported as a cross-check. "Significant" means Holm-adjusted p < 0.05.
   Benjamini–Hochberg exists for exploratory screens only.
2. **Sign-flip permutation test** is exact for ≤ 16 tasks and Monte-Carlo (10,000 flips, +1 correction) otherwise.
3. **Power by simulation** with explicit task heterogeneity (logit SD) and paired per-task differences. The z-test
   used inside the simulation is checked for level (≈ α under the null) in the tests.
4. **Variance decomposition**: one-way random-effects method of moments (task vs seed), per agent; judge noise =
   mean within-trajectory variance of repeated verdicts (samples / panel members).
5. **IRT 2PL** by joint MAP (weak normal priors) with Adam in NumPy, deterministic. Recovery on simulated data:
   ability Spearman ≈ 0.95, difficulty ≈ 0.95, discrimination ≈ 0.74 (25–30 agents, 60–80 items).
   **Argus-Lite** = top-k tasks by Fisher information over θ ∈ [−2, 2], with the environment mix kept proportional.
   Validated by leave-one-agent-out Kendall τ between subset-based ability and full-suite success.
6. `argus power`, `argus irt RUN... --k 30 --save data/argus_lite.json`.

## Design finding (simulation under assumptions, not data)
With baseline success 0.5 and task heterogeneity SD 1.5 (logit), the pre-registered design of **120 tasks × 1 seed**
has power ≈ **0.26** to detect a +0.10 difference, and its **minimum detectable effect at 80% power is ≈ 0.20**
(`argus power --p-a 0.5 --effect 0.1 --n-tasks 120 --seeds 1`). The baseline config pre-registers
`min_detectable_effect: 0.1`, which this design can't reliably detect. Options for the user: accept MDE ≈ 0.20,
add seeds on more tasks (quota), or treat 0.1-sized differences as exploratory. To be re-run with the pilot's
measured success rates and task heterogeneity.

## Caveat
With only 6 agent configs, IRT item parameters and the held-out rank check are weak. The `argus irt` output says so,
and Argus-Lite must be refitted as more agents are evaluated.
