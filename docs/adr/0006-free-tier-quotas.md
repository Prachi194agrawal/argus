# ADR-0006: Zero-budget operation on free tiers (rate limits, rotation, caching, run sizing)

- Status: **Accepted — option R** (user, 2026-12-15) · Date: 2026-12-15
- Rotation policy confirmed by the user: only `utility` calls rotate; `agent_backbone` and `judge` calls pause on
  quota exhaustion and never switch provider (implemented and tested in Phase 1, ADR-0007 §3).

## Context
User decision: `ARGUS_BUDGET_USD=0`. Free tiers only: Gemini (Google AI Studio), Groq, OpenRouter `:free`, and local
Ollama on CPU. The gateway must enforce per-provider requests-per-minute and requests-per-day limits, rotate to the
next provider on HTTP 429, cache everything, estimate the calls for each run, and refuse runs that would exceed the
daily quota.

### Free-tier quotas as published (checked 2026-12-15, *not yet verified with the user's keys*)

| Provider | Source | What it says |
|---|---|---|
| Groq | [console.groq.com/docs/rate-limits](https://console.groq.com/docs/rate-limits) | `openai/gpt-oss-120b` and `openai/gpt-oss-20b`: **10 RPM, 100 RPD, 8K TPM, 200K TPD**. The page labels the tab "Free Plan" but also says the values are "base limits for the Developer plan", which is ambiguous. Llama 3.1 8B / 3.3 70B are on the models page as production but **missing from the rate-limit table** |
| Gemini | [aistudio.google.com/docs/rate-limits](https://aistudio.google.com/docs/rate-limits) | **No free-tier numbers for text models on the page.** Limits "can be viewed in Google AI Studio" per project. Third-party reports (unverified) give Flash-class ≈ 20 RPD and Flash-Lite-class ≈ 500 RPD. Pricing page lists several Flash / Flash-Lite models as "Free of charge" on the free tier |
| OpenRouter | [openrouter.ai/docs/api-reference/limits](https://openrouter.ai/docs/api-reference/limits) | `:free` models: **20 RPM, 50 RPD in total** (1000 RPD after ≥ $10 lifetime credit purchase, not allowed at $0) |
| Ollama | local | No quota. Limited by CPU throughput (to be benchmarked in Phase 1) |

### The run the user asked for, sized (estimate; every input is an assumption to measure in Phase 1–2)
- Agents: 3 architectures × 2 backbones = **6 configs**.
- Trajectories per config: 120 tasks × 1 seed + 40-task subset × 2 extra seeds = **200** → **1,200 trajectories**.
- Assumed agent LLM calls per trajectory: ~10 on average (ReAct fewer, Supervisor more, plus the simulated user on
  multi-turn retail tasks) → **~6,000 calls per backbone**.
- Assumed ~3K tokens per call (the prompt grows with history) → ~18M tokens per backbone.

| Backbone | Binding limit | Calls/day achievable | Days for ~6,000 calls |
|---|---|---|---|
| B = Groq `gpt-oss-120b` | 200K TPD ÷ ~3K tokens ≈ 66 calls (RPD 100 is not reached) | ~66 | **~90 days** |
| A = Gemini Flash-Lite-class (if ~500 RPD is real) | RPD | ~500 | ~12 days |
| A = Gemini Flash-class (if ~20 RPD is real) | RPD | ~20 | ~300 days |

Judges add more load on the **same** quotas: 1,200 trajectories × ~4 criteria = 4,800 judge calls *per judge* in
single-call mode, and n× that in sampling mode. OpenRouter's 50 RPD shared across all free models can't carry a panel
seat for the full set (~100 days for 4,800 calls).

**Conclusion: the full design does not fit in the free quotas in a reasonable time.** Per prompt §6 ("don't silently
simplify"), this goes to the user with options (see "Options"). The numbers above are estimates; Phase 1 replaces
them with measured calls per trajectory and tokens per call.

### A conflict in "rotate to the next provider on 429"
The backbone model is the **system under test**, and each judge model is the **measurement instrument**. Silently
rotating either one changes what is being measured: a Gemini-backbone trajectory that finished on Groq is no longer a
Gemini trajectory. That would break RQ2–RQ4 without anyone noticing.

## Decision (proposed)

1. **Rate limiter** in `gateway/`: a token bucket per `(provider, model)` for RPM, RPD, TPM and TPD. Limits come from
   `configs/providers.yaml`, filled with the numbers *observed in the user's own console/headers*, not from blogs.
   Counters are stored on disk (SQLite) so they survive restarts. Day boundaries follow each provider (Gemini RPD
   resets at midnight Pacific per Google; OpenRouter at midnight UTC per its docs).
2. **Rotation policy by role.** Every call carries a `role`:
   - `agent_backbone`, `judge`: **never rotate.** On 429, back off and honour `retry-after`. If the daily quota is
     used up, **pause the run and resume next window** (the run queue is resumable).
   - `utility` (e.g. claim extraction helpers, task-authoring assistance, smoke tests): rotate through the
     configured fallback list.
   - Every call records the model that actually answered. A trajectory or verdict whose model differs from its
     config is marked `model_mismatch` and excluded from primary analyses.
3. **Cache everything.** Key = `sha256(provider, model, messages, params)` on disk. A repeated call is free and
   doesn't use quota. Temperature-0 calls and seeded calls are cache-reusable. Sampled judge calls include the
   sample index in the key so n samples are n distinct entries, but re-runs reuse them.
4. **Pre-run estimate and refusal.** `argus run` / `argus eval` first compute expected calls and tokens per
   `(provider, model)` from the config and the measured per-trajectory averages (pilot run). If the run cannot finish
   within **today's remaining quota**, it refuses by default and prints the estimate and the number of days needed.
   `--resumable` opts in to a multi-day run that stops cleanly at each day's limit and resumes from the queue.
5. **Ledger.** Every call is logged with tokens, latency, cache hit, provider/model and the "$ cost if paid" (from
   LiteLLM's price map, where present). Actual spend stays $0, and the hypothetical cost is reported for context.

## Options for the user (sizing; recommendation first) — **user chose R on 2026-12-15**
- **R (recommended).** Keep the full 120-task suite and the 1 seed + 3-seed subset design, but:
  (a) pick a backbone A with a high free RPD (Flash-Lite-class, verified in AI Studio);
  (b) keep agent prompts lean (cap tool-output length, cap steps) to lower tokens per call for Groq's TPD;
  (c) **API judges (Gemini, Groq) judge only the 150 labelled trajectories plus the bias-probe sets.** The
      **Ollama judge judges everything** (no quota, runs overnight);
  (d) run as a resumable multi-week schedule. Expected calendar time: TBD after the Phase 1 pilot.
- **S.** Smaller main grid: run 3 architectures × 2 backbones only on a 60-task stratified half, and run the other 60
  tasks with one config. This weakens the Definition of Done (≥120 tasks evaluated for every config).
- **T.** Swap backbone B to a model with a bigger free daily token allowance, if one is found when checking with your keys.

## Consequences
- The gateway is more complex than in the prompt (limiter + role policy + resumable queue). Phase 1 scope grows a bit.
- Results arrive over weeks, not hours. Every report states run dates, since free models can change underneath us.
- Free models can be retired at short notice (e.g. Groq Llama entries, OpenRouter `:free` list). Each run records
  exact model IDs, and a model change mid-study splits the study.
