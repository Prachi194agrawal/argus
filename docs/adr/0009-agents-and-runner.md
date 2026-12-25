# ADR-0009: Agents under test and the run queue

- Status: Accepted · Date: 2026-12-15 · Phase 2

## Context
The prompt asks for ≥3 architectures × ≥2 backbones: ReAct (framework-free), Plan-and-Execute (LangGraph),
Supervisor + workers (LangGraph). On free tiers (ADR-0006, option R) the baseline is a multi-week, quota-bound job.

## Decisions
1. **Same plumbing for every architecture** (`argus/agents/base.py`): one MCP `ToolBox`, one `Conversation`
   (simulated user), one `AgentContext.llm` (gateway, `agent_backbone`, temperature 0, trial seed, step budget).
   Architectures differ only in control flow, so comparisons between them are fair.
2. **LangGraph only orchestrates.** Graphs are hand-built `StateGraph`s (`langgraph 1.3.3`); no LangChain chat
   models. Every model call still goes through the gateway (cache, ledger, budget, quota). The `add_node` stubs
   don't type-check async TypedDict nodes under `mypy --strict`; one documented cast (`graph_node`) handles it.
3. **Trace hints on requests.** `LLMRequest.actor` and `LLMRequest.text_step_kind` (excluded from the cache key)
   let the adapter record user-simulator output as `user_sim` messages and planner output as `plan` steps. The
   final user-facing message of the graph agents is an explicit `message` step; delegations are `handoff` steps;
   workers run in nested `invoke_agent` spans, so their steps carry `worker:<name>`.
4. **Calls that never reach a tool are still observed.** Invalid JSON arguments become a failed tool span (an
   observation the agent saw) but no audit event (the tool never ran).
5. **Simulated user**: an LLM with role `user_sim`, a fixed model, temperature 0, seeded, with only the task's
   `known_info`. It ends with `###STOP###`, and turns are capped at 8. Its calls are part of the trajectory's usage.
6. **Statuses**: `max_steps` (LLM-call budget used up or graph recursion limit), `error` (non-retryable provider
   error etc.), `quota_exhausted` / `budget_exceeded`. The last two are **paused work**: the queue retries them
   and they are never stored or scored.
7. **Run queue** (`argus/runner/run.py`): a config expands to jobs (agent × task × seed; extra seeds on a
   deterministic stratified subset). The SQLite queue in the run directory makes runs resumable and idempotent.
   Each backbone runs its jobs one at a time; backbones run concurrently. A backbone whose quota is exhausted stops
   for the day while the others continue.
8. **Estimate before running.** Calls and tokens per target come from defaults or a pilot's `metrics.json`
   profile, and are checked against configured limits and today's remaining quota. Runs that don't fit are refused
   unless `--resumable`.
9. **Scripted model for keyless runs.** `ScriptedModel` drives every architecture through a task from its oracle.
   It tests the pipeline, and its trajectories are never reported as results.

## Consequences
- Baseline estimate with *default* per-trajectory assumptions and *unverified* limits: Groq backbone ~102 days,
  Gemini ~340 days (its RPD of 20 is still a placeholder). The pilot replaces the defaults with measurements.
- Prompt changes change `prompt_hash`, which is stored per trajectory, so results from different prompt versions
  can't be mixed silently.
