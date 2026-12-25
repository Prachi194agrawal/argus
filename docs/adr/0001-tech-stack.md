# ADR-0001: Technology stack

- Status: Proposed (Phase 0) · Date: 2026-12-15

## Context
The master prompt fixes a stack (prompt §2) but asks us to check current versions and record any change.
On 2026-12-15 we installed the candidates into `.venv` (Python 3.12.3) and imported them. Findings are in
[`docs/research/notes.md` §7](../research/notes.md#7-ecosystem-check-verified-2026-12-15). Three assumptions in
the prompt are out of date:

1. **MCP Python SDK is now v2** (`mcp 2.3.0`). `FastMCP` was renamed `MCPServer`, `mcp.server.fastmcp` no longer
   exists, and protocol types live in the separate `mcp-types` package.
2. **LangGraph 1.x deprecates `create_react_agent`** in favour of `langchain.agents.create_agent` (middleware-based).
3. **OTel GenAI conventions** now live in `open-telemetry/semantic-conventions-genai`, which tagged **v0.1.0 on
   2026-11-21**. They are still *Development* status. The Python package `opentelemetry-semantic-conventions
   0.67b1` still exposes `gen_ai.*` attributes under `_incubating`.

## Options
- **A.** Follow the prompt literally (FastMCP, LangGraph prebuilts, semconv constants from the Python package).
- **B.** Keep the prompt's choices but adapt to current APIs: MCP v2, hand-built `StateGraph`s, semconv pinned to
  v0.1.0 through our own constants module.
- **C.** Swap frameworks (e.g. FastMCP 3/4 standalone, a different agent framework).

## Decision
**B.**

| Concern | Choice | Pin (Phase 1) | Notes |
|---|---|---|---|
| Python / env | CPython **3.12**, project venv at `.venv`, managed with **uv** (`uv 0.13.8` available) | `requires-python = ">=3.12,<3.13"` | All commands run in `.venv` (`uv run` or `.venv/bin/python`) |
| Lint/type/test | ruff, mypy `--strict`, pytest, hypothesis, pytest-cov | latest at Phase 1 | |
| Data models | Pydantic v2 | `pydantic>=2.14,<3` | JSON Schema export of `Trajectory` |
| LLM gateway | **LiteLLM** for hosted providers + a small direct **Ollama `/api/chat` client**, both behind our own `gateway/` (cache, ledger, budget, rate limiter, capability registry) | `litellm>=1.113,<1.114`* | *Tight pin: LiteLLM releases very often. LiteLLM 1.113.5 drops `logprobs` for `ollama` and `ollama_chat` (`get_supported_openai_params` returns none), so logprob requests to Ollama bypass LiteLLM |
| Providers (budget = $0) | **Free tiers only:** Gemini (AI Studio), Groq, OpenRouter `:free`, local Ollama. See ADR-0006 | | Model IDs and quotas are verified with the user's keys in Phase 1, not hard-coded from docs |
| Open-weight judge | **Ollama on CPU**, one 7–8B instruct model, Q4 (~5 GB). **vLLM dropped** (no usable GPU) | Ollama version pinned (Docker image tag or recorded binary version) | Ollama docs list `logprobs` + `top_logprobs` on `/api/chat`. **Not yet verified on this machine:** Ollama isn't installed (2026-12-15). If logprobs don't come back, every judge uses the sampling fallback (ADR-0003) |
| Agents under test | ReAct (no framework); Plan-and-Execute and Supervisor as **explicit `langgraph.graph.StateGraph`s**, no prebuilts | `langgraph>=1.3,<2` | We need every node visible for tracing. Prebuilts are deprecated and hide control flow |
| Tools | MCP servers on **`mcp` v2** (`from mcp.server.mcpserver import MCPServer`) | `mcp>=2.3,<3` | stdio transport in tests, streamable-http in compose |
| Tracing | OTel SDK + **GenAI semconv v0.1.0** via `argus/tracing/semconv.py` constants | `opentelemetry-sdk>=1.46,<2` | A test asserts our constants match the installed `_incubating` names, so drift fails CI |
| Trace store | JSON artifacts + Parquet + DuckDB | `duckdb>=2.0,<3` | See ADR-0004 |
| Stats | numpy, scipy, statsmodels; IRT: custom 2PL (NumPyro or PyTorch, decided in Phase 6) | | |
| Judge optimisation | ~~DSPy (optional)~~ **dropped** (user, 2026-12-15) | — | all 150 labels kept for calibration (ADR-0005 §8) |
| Baselines | DeepEval `GEval` (`deepeval 4.3.7`, uses `SingleTurnParams`), Inspect AI (`0.3.297`, optional) | | Baselines live in an optional extra (`.[baselines]`) so the core install stays small |
| UI | FastAPI + Streamlit | | React only if time allows |
| Infra | Docker Compose (app, Jaeger, Ollama), GitHub Actions, pre-commit | | Docker 29.1.3 is installed |
| Licence | **MIT** | | User decision 2026-12-15 |

## Consequences
- MCP v1 tutorials and examples don't apply. Code reviewers must check against the v2 migration guide.
- Hand-built graphs cost more code than prebuilts but give exact control over steps, which the trajectory schema needs.
- GenAI semconv is still unstable. Isolating names in one module plus the spans → `Trajectory` adapter limits the
  damage of a future rename.
- No GPU (user, 2026-12-15): the logprob judge runs on CPU through Ollama (i5-1235U, 20 GB RAM). Judge
  throughput is slow and must be benchmarked in Phase 1 before any judging run is planned.
- Hosted models are free-tier only, which makes quotas the main constraint on the whole project (ADR-0006).
- The tight LiteLLM pin means deliberate upgrades with a re-run of gateway tests.
