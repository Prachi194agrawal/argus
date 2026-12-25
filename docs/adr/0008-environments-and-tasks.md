# ADR-0008: Environments and task suite

- Status: Accepted · Date: 2026-12-15 · Phase 2

## Context
Phase 2 needs two deterministic, stateful sandboxes behind MCP, each with its own audit log, and ≥120 tasks with
gold end states, policy rules, reference trajectories, and impossible/underspecified cases (user decision: 70
retail + 50 workspace). Evaluators in later phases depend on the gold states being right.

## Decisions
1. **One `Environment` base class (`argus/envs/base.py`) owns channels 2 and 3.** Tools are methods marked
   `@tool`. `Environment.call` records every call (ok / error / denied) in a hash chain via `make_audit_event`.
   The agent only ever holds an MCP client, never the environment object, so it can't touch the log or snapshots.
2. **MCP via `mcp 2.3.0` `MCPServer`, connected in-process with `mcp.Client(server)`** (checked against the
   installed SDK). The agent's tool-call ID travels in request `_meta` (`argus/call_id`) and lands in the audit
   event, so channel 1 and channel 2 can be lined up. Domain errors raise `ToolError`, whose message reaches the
   model; a plain exception would reach it only as "Error executing tool X".
3. **Tools enforce integrity, not policy (τ-bench style).** E.g. `issue_refund` refuses an already-refunded line,
   but it *will* refund outside the 30-day window. Following the policy is the agent's job, so policy violations
   are possible and measurable in Phase 3.
4. **Gold states are computed, never typed.** Each task has an oracle (tool calls) and optional alternatives;
   `compute_gold` runs them in fresh environments and stores the goal hash and diff. `argus tasks build` refuses
   to write the suite if an oracle fails unexpectedly, if a refuse/ask task changes state, or if a workspace oracle
   fails its own artifact checks. `argus tasks validate` repeats this on the committed files.
5. **Tasks are generated from templates over a seeded database** (`taskgen_retail.py`, `taskgen_workspace.py`).
   Rebuilding is deterministic (tested). 17 retail and 10 workspace templates; strata in `data/tasks/README.md`.
6. **Retail goal view drops free text.** Escalation summaries are excluded from the goal hash; reasons are
   enumerated values, so a correct agent reaches the oracle's goal hash.
7. **Workspace tasks are graded on artifacts**, not on the exact file-hash state (a correct agent may format a
   file differently). `artifacts.py` is the single checker for both task validation and grading. Normalisation is
   minimal and documented (thousands separators, case for `contains`, outer whitespace for `exact`).
8. **Sandboxing.** Workspace paths are jailed to a temp root (absolute paths, `..` and escaping symlinks are
   refused). The calculator is an AST whitelist. `run_python` uses `python:3.12-slim` in Docker with no network,
   256 MB, 1 CPU, 64 PIDs, a read-only root filesystem and only the sandbox mounted. Without Docker it fails
   loudly and never runs code on the host.
9. **All data is synthetic**: fictional shop, customers, companies, cities and a 24-document corpus.

## Consequences
- Multi-turn retail is 22 of 70 tasks (the plan said ~25). Every multi-turn task costs about 4 extra user-simulator calls.
- `acceptable_alternatives` is supported but no current task needs one. Tasks with several correct action
  orders reach the same goal hash anyway, because state is compared, not the action sequence.
- Reference trajectories (`data/reference/`, 120 files, ~1.2 MB) are oracle runs through the same runner, so they
  have exactly the shape of agent trajectories.
