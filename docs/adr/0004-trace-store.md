# ADR-0004: Trace store (JSON artifacts → Parquet → DuckDB)

- Status: Proposed (Phase 0) · Date: 2026-12-15

## Context
We need (a) exact, immutable, content-addressed records for reproducibility and the trace viewer, and (b) fast
analytics over ~10⁴ trajectories × many evaluator results, with no server to run. OTel traces also go to Jaeger
for viewing. Jaeger is a viewer, not our system of record.

## Options
- **A.** Postgres / ClickHouse. Powerful, but a server to run and more setup for a fresh clone.
- **B.** SQLite only. Row-oriented, weaker for analytical scans and nested data.
- **C.** JSON per trajectory (source of truth) + derived Parquet tables + DuckDB for queries.
- **D.** Jaeger/OTLP backend as the store. Wrong shape (no audit log or snapshots), and retention is not under our control.

## Decision
**C.** Layout per run:

```text
runs/<run_id>/                     # run_id = short hash of RunConfig + timestamp label
  config.yaml, config.hash
  trajectories/<trajectory_id>.json      # source of truth, immutable, written once
  blobs/<sha256>                          # snapshots, large observations
  traces.jsonl                            # raw OTel spans (JSONL exporter)
  evals/<evaluator_id>/<trajectory_id>.json
  tables/{trajectories,steps,tool_calls,audit,evals}.parquet   # derived, rebuildable
  metrics.json                            # all reported numbers come from here
  ledger.parquet                          # cost ledger for this run
  MANIFEST.json                           # file → sha256, for integrity checks
```

- Parquet tables are **derived** and can always be rebuilt from JSON (`argus index runs/<id>`).
- DuckDB queries Parquet in place (`read_parquet('runs/*/tables/*.parquet')`). No database file is the source of truth.
- `MANIFEST.json` + hashes allow `argus verify` to detect any edited artifact.
- `runs/` is gitignored except `runs/fixtures/` (small, for tests and docs).

## Consequences
- No server needed. Works offline and in CI.
- Writes go through one module (`core/store.py`) to keep files immutable and manifests consistent.
- JSON is verbose. Fine at our scale, and the "1M/day" interview answer is: same schema, Parquet partitioned by
  date/run in object storage, plus a query engine.
- DuckDB is `2.0.1` here. Pin a major version.
