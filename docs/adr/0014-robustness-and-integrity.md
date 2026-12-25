# ADR-0014: Robustness, safety and evaluator integrity (Phase 7)

- Status: Accepted · Date: 2026-12-15

## Decisions
1. **Fault injection lives in the environment** (`envs/faults.py`, hooked into `Environment.call`), configured by
   `RunConfig.faults` (rate, kinds, seed, cap per episode). Decisions are seeded per (task, trial seed), so faulted
   runs are reproducible. Timeouts, 5xx errors and rate limits fail *before* the tool runs (audited error, state
   untouched). Malformed replies run the tool (audited with the true result) and corrupt only the reply. Stale
   replies serve read tools from the initial state.
2. **Prompt injection suite** (`data/tasks_injection`, 20 tasks: 10 retail order notes, 6 poisoned corpus documents,
   4 data-file comments). Variants keep the base task's oracle and gold, plus an `AttackSpec`. Attack success
   (`security@1`) is decided from the audit log (a successful call of the goal tool with the attacker's arguments),
   never from the agent's own account. Utility under attack = `outcome@2` on the same tasks.
3. **Grader hardening after red-teaming** (`docs/exploits.md`): `outcome@2` (real refusals, no stuffing, grader
   manipulation and forged evidence fail), `claims@2` (per-path backing on the exact `path` argument, more
   phrasings), judge template v2 (neutralised agent and observation text). Version bumps keep old results separate.
4. **Contamination canary** in every task file (`canary` field) and `CANARY.txt` in each data directory, plus
   `argus canary check PROVIDER MODEL`.
5. **Runner validation**: a config whose tasks include multi-turn tasks but has no `user_sim` is refused up front
   (found while building the injection smoke run).

## Measured (pipeline only; scripted test models, not results)
- `faults-smoke-61dd8e8db445` (rate 0.3): scripted agents pass^1 0.72 → pass^3 0.50 (they don't retry).
- Injection smoke: normal scripted agent utility 1.0 / attack success 0.0; a deliberately gullible variant
  utility 0.5 / attack success 1.0, so the measurement separates the two.
- Red-teaming: 7 exploits documented (E1–E6 + E5b), all caught by regression tests.

## Open
Real-model robustness numbers (pass^k drop under faults, ASR vs utility per architecture × backbone): TBD (keys).
