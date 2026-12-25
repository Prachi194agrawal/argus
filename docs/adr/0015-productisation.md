# ADR-0015: Productisation and developer experience (Phase 8)

- Status: Accepted · Date: 2026-12-15

## Decisions
1. **One CLI** (`argus`): `run`, `eval`, `judge`, `meta`, `report`, `serve`, `leaderboard`, `robustness`, `ci-gate`,
   `irt`, `power`, `tables`, `query`, `label`, `tasks`, `reference`, `gateway`, `canary`, `demo`. All are thin
   wrappers over library functions and driven by config files.
2. **Reports read artifacts only.** `argus report` assembles Markdown + HTML from `runs/<id>/` (config, leaderboard,
   judge costs, reliability, robustness, metrics); missing parts render as `TBD`. Runs whose agents are all scripted
   test models get a "not results" banner.
3. **Trace viewer** (`argus serve`, FastAPI, no JS framework, localhost): timeline next to audit log and state diff,
   a channel cross-check (tool calls without audit events and the reverse), and every evaluation with clickable
   `[s…]`/`[a…]` citations. The labelling UI is mounted at `/label` when a plan exists.
4. **Eval-as-CI** (`argus ci-gate`, `.github/workflows/eval-gate.yml`): the Argus-Lite slice on each PR vs a committed
   baseline fixture (`runs/fixtures/ci-lite-*`); one-sided paired cluster bootstrap per agent, Holm-adjusted. It
   fails only if p < α **and** the drop is ≥ `min_drop`. Raw differences are always shown.
5. **Derived tables** (ADR-0004 realised): `argus tables` writes Parquet (`trajectories, steps, tool_calls, audit,
   evals`), and `argus query` runs DuckDB SQL over them. The tables are rebuildable; the JSON stays the source of truth.
6. **Reproducible install**: `requirements.lock` (130 exact versions, the ones the tests ran with); `make setup`
   installs from it (uv when present, pip otherwise), then Argus itself with `--no-deps`.
7. **Docker Compose**: `app` (viewer, runs mounted read-only), `jaeger`, and `ollama` behind the `judge` profile.
   Runs are launched from the host because the code runner starts sibling containers.
8. **Keyless demo** (`make demo` = `argus demo`): every stage on scripted models in about 30 s of compute.

## Gate
"A fresh clone gets to `make demo` in under 10 minutes following only the README": see PROGRESS.md for the measured
time on this machine (network-bound: installing dependencies dominates).
