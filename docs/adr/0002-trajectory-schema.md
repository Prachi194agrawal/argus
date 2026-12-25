# ADR-0002: Trajectory schema with three evidence channels

- Status: Proposed (Phase 0) · Date: 2026-12-15

## Context
Every evaluator — programmatic, G-Eval, agent-judge, panel — consumes one unit: a **trajectory**. RQ1 and RQ5 need
graders to catch agents that *claim* something the world doesn't show. Claw-Eval (arXiv 2604.06132) shows that
trajectory-opaque grading missed 44% of safety violations. It uses exactly three channels: execution traces,
service-side audit logs, and environment snapshots. Berkeley RDI's exploits show that any evidence the agent can
write can be forged.

## Options
- **A.** Use OTel spans directly as the evaluation unit.
- **B.** A single agent-trace list (like most frameworks' message logs).
- **C.** A dedicated Pydantic `Trajectory` with three *separately produced* channels, plus an adapter from OTel spans.

## Decision
**C.** Draft fields are in [`design.md` §5](../design.md#5-trajectory-schema-draft). Key rules:

1. **Channel 1 (agent trace)** — `steps[]`, produced from the agent's own spans/messages. Untrusted.
2. **Channel 2 (audit log)** — `audit_log[]`, appended **by the MCP server process**, not the agent. Stored outside
   any agent-writable path, **hash-chained** (`prev_hash`, `event_hash`) so edits or deletions are detectable.
3. **Channel 3 (state)** — `snapshots.before/after` (content-hashed blobs) plus a computed `diff`.
4. Stable `step_id`s (`s0, s1, …`). Judges must cite them. A tree via `parent_step_id` for multi-agent runs. `actor`
   is recorded on every step (agent / worker / user_sim / system).
5. The task reference holds instruction and hash only. **Gold state is never inside the trajectory** that a judge
   sees unless a specific evaluator asks for it.
6. **Content-addressed identity:** `trajectory_id = sha256(canonical JSON minus volatile fields)`. Volatile fields
   are timestamps and OTel IDs.
7. `schema_version` on every record. Breaking changes bump the minor version and ship a migration function.
8. Observations keep a `truncated` flag and the full content stored by hash, so caps never silently drop evidence.

OTel spans remain the *telemetry* format. The adapter (`tracing/adapter.py`) turns spans into channel 1. Channels
2 and 3 come from the environment, not from spans.

## Consequences
- Claim-vs-evidence checks become deterministic joins on `call_id` across channels.
- Storage roughly doubles (snapshots), which is fine at ~10⁴ trajectories. Snapshots are deduplicated by hash.
- The environment must be built to emit the audit log and snapshots. This is a hard requirement for Phase 2 environments.
- Judges get a larger context (trace + audit + diff). Truncation policy and per-trajectory judge budgets are needed (design §8 T9).
- Python-side schema is the source of truth. JSON Schema is exported for the viewer and for external consumers.
