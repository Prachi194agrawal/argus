# ADR-0007: Phase 1 implementation decisions (schema identity, gateway, tracing)

- Status: Accepted · Date: 2026-12-15
- Refines: ADR-0001 (stack), ADR-0002 (trajectory schema), ADR-0004 (trace store), ADR-0006 (free tiers)

## Context
Phase 1 built `argus/core`, `argus/gateway` and `argus/tracing`. Building them uncovered details that the
Phase 0 ADRs did not decide. This ADR records them so later phases do not reopen them by accident.

## Decisions

### 1. Trajectory identity (refines ADR-0002)
- `trajectory_id = sha256(canonical_json(trajectory minus volatile fields))`.
- Volatile fields (not hashed): `trajectory_id`, `otel`, `timestamps`, `usage.wall_clock_s`,
  `usage.n_cache_hits`, and **`steps[*].span_id`**.
- Why `span_id`: OTel span IDs are random. With them in the hash, re-running the same episode from a full
  cache gave a different ID (found by running the demo twice). The trace link is still kept in the record;
  it just doesn't define identity.
- Everything else is hashed, including token counts and cost, so a tampered field fails validation.

### 2. Store keeps the first copy (refines ADR-0004)
- `RunStore.put_trajectory` re-validates any existing file with the same ID and then **keeps it** (no
  overwrite). Same ID means same content apart from volatile fields, so the first copy is as good as the
  second. Eval results stay strictly write-once: different content under the same key raises
  `ImmutableArtifactError`.
- `MANIFEST.json` (sha256 of every file) plus `argus verify` detects edits, deletions and extra files.

### 3. Gateway behaviour (refines ADR-0006)
- **Order in `_complete_one`:** capability check → cache → offline guard → budget guard → rate limiter →
  backend call with retries. The cache comes before the budget and the limiter, so replays cost nothing
  and use no quota.
- **Fail closed:** a non-free model with no price in `configs/providers.yaml` is refused (`BudgetExceeded`).
  At `ARGUS_BUDGET_USD=0` only `free: true` models (or providers with `free_by_default`, i.e. local
  Ollama and the test fake) can run.
- **Rotation is role-based:** only `utility` calls rotate (on `QuotaExhausted` or after a rate-limited
  `ProviderError` uses up its retries). `agent_backbone` and `judge` never rotate; they raise and the run
  pauses. Tests cover both cases. This is the recommended default from PROGRESS round-2 Q2. If the user
  disagrees, it is one function (`ProvidersConfig.rotation_targets`).
- **Rate limiter** is persisted in SQLite, so separate processes on the same state directory share one
  quota. Minute windows **wait** (up to `max_wait_s`). Day windows **raise** `QuotaExhausted(retry_at=…)`
  using each provider's own day boundary (`day_reset_tz`; Gemini resets at midnight Pacific).
- **Retries:** exponential backoff with jitter; a provider's `Retry-After` is honoured. If it is longer
  than `max_delay_s`, the call raises `QuotaExhausted` instead of sleeping for an hour.
- **Logprobs** need an explicit `supports_logprobs=True` in our capability registry
  (`.argus_cache/capabilities.json`), set by `argus gateway probe` or by hand. Unknown means refused.
  LiteLLM has no such flag (ADR-0001).
- **Ollama** goes through a direct `/api/chat` client (`OllamaBackend`), because LiteLLM 1.113.5 drops
  Ollama logprobs. **Not yet tested against a real Ollama** (it isn't installed); the request/response
  shape follows Ollama's API docs and is covered by mocked HTTP tests only.
- LiteLLM's own retries are switched off (`num_retries=0`) so there is one retry policy, ours.
- `LITELLM_LOCAL_MODEL_COST_MAP=True` so cost lookups never touch the network. That cost is only the
  *hypothetical* list price (recorded as `hypothetical_cost_usd`). Free-tier calls are charged `0`.

### 4. Tracing (refines ADR-0001)
- Span kinds per semconv-genai v0.1.0: `chat {model}` is **CLIENT**; `invoke_agent {name}` and
  `execute_tool {tool}` are **INTERNAL** (the agent runs in-process). A LangGraph graph run uses
  `invoke_workflow`.
- Steps that are not LLM outputs or tool calls (plan, handoff, user_sim messages) are recorded as
  `argus.step` span events. The adapter turns them back into steps.
- **Semconv drift found:** the installed Python package `opentelemetry-semantic-conventions 0.67b1` predates
  semconv-genai v0.1.0. Its provider-name enum has `mistral_ai`, while v0.1.0 has `mistral`, `moonshot_ai` and
  `ollama`. We follow v0.1.0 (`WELL_KNOWN_PROVIDERS_V0_1_0` in `argus/tracing/semconv.py`), and
  `tests/tracing/test_semconv_drift.py` pins the exact difference so any change in either is noticed.
  All attribute *names* we use match the package exactly (tested).
- OpenRouter has no well-known provider name and uses the custom value `openrouter`, which the spec allows.
- Exporters: JSONL (always, `runs/<run_id>/traces.jsonl`, source for the adapter and replay) and OTLP/HTTP
  (optional, to Jaeger).
- **Jaeger 2.23 note:** the old `/api/services` and `/api/traces/<id>` endpoints return 404. Use the v3 API
  (`/api/v3/services`, `/api/v3/traces/<id>`) or the UI (`/trace/<id>`).

### 5. Provider discovery (added 2026-12-15, after the round-2 answers)
- `argus gateway discover <provider> [--probe MODEL]` lists real model IDs and reads limits, and writes a dated
  report to `.argus_cache/discovery/`. It **never edits** `configs/providers.yaml`; a person reviews the report and
  sets `verified: true`.
- Where limits come from (provider docs, checked 2026-12-15):
  - **Groq:** headers on every response. `x-ratelimit-limit-requests` = **requests/day**, `x-ratelimit-limit-tokens` =
    **tokens/minute**. RPM and TPD are not in headers; they stay as documented values until a 429 tells us otherwise.
  - **OpenRouter:** `GET /api/v1/key` → `data.free_model_daily_requests {used, limit, remaining}`, one shared pool
    for all `:free` models, per UTC day. RPM (20) is not reported.
  - **Gemini:** Google documents **no** rate-limit headers and publishes no free-tier text-model numbers. Limits
    are shown only in AI Studio (aistudio.google.com/rate-limit), per project. A probe records any rate-limit-like
    headers that do appear, so the claim gets checked.
- A probe (`Gateway.probe_limits`) bypasses the cache (a cached response has no live headers) but still goes through
  the budget guard, the rate limiter and the ledger. Response headers are never stored in the cache.
- Model list endpoints: Groq `GET /openai/v1/models` (Bearer), OpenRouter `GET /api/v1/models` (public),
  Gemini `GET /v1beta/models` with header `x-goog-api-key` (the header LiteLLM uses).

## Consequences
- Re-running an episode from a full cache reproduces the same `trajectory_id` (tested in `tests/test_demo_cli.py`).
- Budget and quota mistakes stop the run instead of spending money or silently swapping the model under test.
- Two things remain unverified until the user adds keys and Ollama: real model IDs/limits and Ollama logprobs.
