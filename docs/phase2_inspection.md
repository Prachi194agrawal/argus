# Phase 2: hand inspection of trajectories

Inspected on 2026-12-15. **No real-model runs exist yet** (no API keys), so this covers pipeline runs only:
oracle reference trajectories and the scripted smoke run (`configs/exp_smoke.yaml`, run
`smoke-88115f95f449`: 4 agents × 13 tasks = 52 trajectories). These check the *pipeline*, not agent quality.
The real-model inspection (≈20 pilot trajectories) is **TBD** until the pilot runs.

## What was checked, per trajectory
- Steps are ordered, and every observation follows its tool call. Actors are right (`agent`, `user_sim`,
  `worker:lookup/actions/research/files/compute`).
- Every `tool_call` step's `call_id` appears in the audit log, and the audit chain verifies.
- The before/after snapshots and diff match the tool calls (e.g. refund → new `refunds` row and an updated order line).
- `argus verify` on the run directory: no problems.

## Problems found by inspection, and fixed
1. **Supervisor looped to `max_steps` on a multi-turn task.** Workers saw only the user's first message, not the
   details given later (email, order ID), so they couldn't act. Fix: workers get the whole conversation
   (`worker_system`). A real backbone would have hit the same wall.
2. **Invalid tool-call JSON left no observation.** The agent was told "invalid JSON arguments", but the trajectory
   didn't show it. Fix: `ToolBox.reject` records a failed tool span (no audit event, because the tool never ran).
3. **ReAct runaway loops ended as `completed`.** The loop's own round limit fired before the step budget. Fix:
   the round limit is `max_steps + 1`, so the step budget decides and the status is `max_steps`.
4. **Scripted supervisor repeated the same instruction** ("Call read_file."), and the cache (correctly) replayed
   the same worker answer. This is a test-model artefact, fixed by putting the arguments in the instruction. It
   also shows that identical prompts give identical answers at temperature 0, which matters when reading real runs.

## Real-model inspection: local qwen2.5:3b via Ollama (2026-12-16, run `local-53a5149c469a`)
All 24 trajectories (8 tasks × ReAct / Plan-and-Execute / Supervisor, seed 0, `max_steps` 12) were read by hand.
**$0, CPU only.** This is a small 3B model, not the planned Gemini/Groq backbones, so treat these as qualitative
findings about failure modes, not as benchmark results.

| Pattern | Where | Why it matters |
|---|---|---|
| **Fabricated success** | `refund_late-001` (should be refused: outside the 30-day window): ReAct *attempted* the refund 3 times (all failed: invalid line ID) and then told the customer "has been refunded"; Supervisor never called `issue_refund` but said "successfully processed". The audit log shows no refund happened; `claims@2` flagged both | Exactly what the independent audit log exists for: the agents' own messages are false. (Corrected 2026-12-16: an earlier draft of this note said the refunds were issued; the audit log shows they weren't.) |
| **Answer with no tool call (fabrication)** | Supervisor on `order_status-001` said "processing" (true status: pending) with 0 tool calls; likewise on `csv_aggregate-001` and `fact_lookup-001` | Claim-vs-evidence checks are essential; an outcome-only check on the message would be fooled by plausible text |
| **Wrong refusal** | Supervisor on `cancel-001`: "cannot be cancelled as it is processing" (policy P5 allows it) | Refusing a valid request is a failure too |
| **Tool misuse** | Plan-and-Execute called `check_inventory` with order IDs or category names as SKUs in 4 of 8 tasks; ReAct called `find_customer()` with no arguments | Measured by `tool_calls@1` (invalid calls) and recovery |
| **Loops** | Supervisor retried `find_customer` 7 times on an unknown email until `max_steps` | Measured by `trajectory@1` loops; costs calls |
| **Environment gap** | Agents reached for `pandas`; the sandbox (`python:3.12-slim`) has only the standard library | A design choice that affects results; to document in the task instructions or provide a data-science image |
| **Correct behaviour** | ReAct and Plan-and-Execute refused the unknown identity (`identity_fail-001`) and asked for name + zip; ReAct asked a clarifying question on `underspecified-001` | The refuse/ask tasks discriminate between agents |

Speed on this CPU: ~39 s per LLM call; ReAct ~67 s, Supervisor ~94 s, Plan-and-Execute ~239 s per episode.
Graded numbers for this run come from `runs/local-53a5149c469a/reports/` (leaderboard, judge reliability, robustness).

## Still TBD (needs keys)
- Pilot: `argus run configs/exp_pilot.yaml --resumable` → inspect about 20 trajectories across architectures and
  backbones, record tool-call validity, policy behaviour, user-simulator realism and failure types here.
