# All targets run inside the project venv (.venv). Create it once with: python3.12 -m venv .venv
VENV ?= .venv
PY   := $(VENV)/bin/python
BIN  := $(VENV)/bin

.PHONY: help setup install lint format typecheck test cov jaeger-up jaeger-down ollama-up ollama-down demo demo-trace demo-offline serve schema clean

help:
	@echo "setup | install | lint | typecheck | test | demo | serve | demo-trace | demo-offline | jaeger-up | jaeger-down | ollama-up | ollama-down | schema | clean"

# Fresh clone: create the venv and install (uses uv when available, pip otherwise).
setup:
	test -d $(VENV) || python3.12 -m venv $(VENV)
	$(MAKE) install
	-docker pull python:3.12-slim

# Installs the exact versions in requirements.lock (tested), then Argus itself without re-resolving.
install:
	@if command -v uv >/dev/null 2>&1; then \
		uv pip install --python $(PY) -r requirements.lock && uv pip install --python $(PY) --no-deps -e . ; \
	else $(PY) -m pip install --upgrade pip && $(PY) -m pip install -r requirements.lock && $(PY) -m pip install --no-deps -e . ; fi

lint:
	$(BIN)/ruff check argus tests
	$(BIN)/ruff format --check argus tests
	$(BIN)/mypy

format:
	$(BIN)/ruff format argus tests
	$(BIN)/ruff check --fix argus tests

typecheck:
	$(BIN)/mypy

# Phase 1 gate: tests green and >= 85% coverage on core/ and gateway/.
test:
	$(PY) -m pytest -q --cov=argus --cov-report=term --cov-report=json:coverage.json
	$(PY) scripts/check_coverage.py coverage.json --min 85 argus/core argus/gateway

jaeger-up:
	docker compose up -d jaeger
	@echo "Jaeger UI: http://localhost:16686"

jaeger-down:
	docker compose stop jaeger

ollama-up:
	docker compose up -d ollama
	@echo "Ollama API: http://localhost:11434  (pull: docker compose exec ollama ollama pull <model>)"

ollama-down:
	docker compose stop ollama

# Keyless end-to-end demo of every stage (scripted models; a pipeline check, not results). Phase 8 gate.
demo:
	$(BIN)/argus demo

# Trace viewer on http://127.0.0.1:8000
serve:
	$(BIN)/argus serve

# Phase 1 demo trace -> Jaeger (needs `make jaeger-up`) + runs/<id>/traces.jsonl
demo-trace:
	$(BIN)/argus demo-trace --otlp-endpoint http://localhost:4318/v1/traces

# Same demo without Jaeger (JSONL only)
demo-offline:
	$(BIN)/argus demo-trace

schema:
	$(BIN)/argus schema docs/schema/trajectory.schema.json

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache coverage.json .coverage htmlcov
