# ADR-0016: TypeSafe Jev as a "System One" judge

- Status: Accepted (integration built; not yet run on real data) · Date: 2026-12-15

## Context
The user asked to add "Jev, a System One decision model from TypeSafe AI". Verified from the vendor docs
(docs.typesafe.ai: models, api, quickstart; read 2026-12-15) and gateway listings (Cloudflare, Vercel):
- `POST https://api.typesafe.ai/v1/systemone`, `Authorization: Bearer $TYPESAFE_API_KEY`.
- Request: `model`, `state` (text/JSON), `questions` keyed by name; types `noul` (yes/no probability), `choice`
  (distribution over named options), `score` (distribution over ordered levels, 0-based), `box` (images, 1.14).
- Response: `model` (versioned, e.g. `jev-1.14.0`), `answers` (per question: probability / distribution /
  confidence), `usage`. No text, no rationale.
- Models: `jev-1.14.0` (current), `jev-1.13.0`; aliases `jev-latest`, `jev-preview`. 64k-token context per request.
- **Price: $0.042 per 1M input tokens; output free. No free tier stated.** Most performance claims are vendor-reported.

## Decision
1. **Use Jev as a judge, not as an agent** (it doesn't write or use tools). It complements the G-Eval judges: those
   are "System 2" (reason in text, cite evidence); Jev is "System 1" (fast, calibrated probabilities, no rationale).
2. **Through the gateway like every model**: a `typesafe` backend (`TypeSafeBackend`) and `Gateway.decide(...)`,
   carried as an `LLMRequest` whose content is the JSON body, so caching, the budget guard, quotas, retries (429 /
   5xx), the ledger and tracing all apply unchanged.
3. **Judge design** (`argus/evaluators/jev_judge.py`, `jev-<criterion>-<name>@1`): the same evidence rendering as
   G-Eval (comparable in meta-evaluation); typed questions `passes` (noul → p(pass)), `rubric` (score over the five
   rubric levels → weighted 1–5 score), `insufficient_evidence` (noul ≥ 0.5 → Unknown), and for task success
   `failure_type` (choice over the labelling failure types). `method = "decision"`.
4. **Pinned version** `jev-1.14.0` in `configs/judges.yaml`; `jev-latest` is a moving alias and isn't used for experiments.
5. **Budget**: the price is in `configs/providers.yaml`. With `ARGUS_BUDGET_USD=0` (the project rule) the gateway
   refuses Jev calls (fail-closed, tested). Using it needs a deliberate budget decision by the user.

## Consequences
- Jev's calibrated `p(pass)` feeds the same J / Lee et al. / PPI++ pipeline as the other judges; its bias can be
  probed with the same perturbations.
- No citations or rationale: the evidence-grounding rule (ADR-0003 §6) can't apply. Reports label Jev results
  `method = decision`.
- Cost estimate (assumption, not measured): ~5k input tokens per judged trajectory × 3 criteria × 1,200 trajectories
  ≈ 18M tokens ≈ $0.76 at the listed price.
- Found while integrating: `build_gateway` replaced the real backends whenever a caller passed an override (as
  `argus run` / `argus judge` do), which would have broken real runs. Overrides now merge with the defaults (tested).
