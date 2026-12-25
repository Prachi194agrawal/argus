"""Tracer provider setup: OTLP (Jaeger etc.), JSONL file and in-memory exporters.

Why this module exists: runs, tests and the demo need different exporter combinations, but always
the same resource attributes and processors. One function builds them so spans look identical in
Jaeger, in ``traces.jsonl`` and in tests. A dedicated (non-global) ``TracerProvider`` is returned by
default, so tests and parallel runs don't leak spans into each other.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from argus import __version__
from argus.tracing.jsonl import JsonlSpanExporter, SpanRecord, span_to_record
from argus.tracing.semconv import SEMCONV_GENAI_VERSION


class BucketSpanExporter(SpanExporter):
    """Keeps finished spans grouped by trace ID, so concurrent episodes can each take only their own spans."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, list[SpanRecord]] = {}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            for s in spans:
                rec = span_to_record(s)
                self._buckets.setdefault(rec.trace_id, []).append(rec)
        return SpanExportResult.SUCCESS

    def pop(self, trace_id: str) -> list[SpanRecord]:
        with self._lock:
            return self._buckets.pop(trace_id, [])

    def shutdown(self) -> None:
        with self._lock:
            self._buckets.clear()


@dataclass
class TracingHandle:
    provider: TracerProvider
    tracer: Tracer
    memory: InMemorySpanExporter | None = None
    jsonl_path: Path | None = None
    buckets: BucketSpanExporter | None = None

    def shutdown(self) -> None:
        self.provider.force_flush()
        self.provider.shutdown()


def configure_tracing(
    service_name: str = "argus",
    *,
    jsonl_path: str | Path | None = None,
    otlp_endpoint: str | None = None,
    in_memory: bool = False,
    set_global: bool = False,
    bucketed: bool = False,
) -> TracingHandle:
    """Create a tracer provider with the requested exporters.

    ``otlp_endpoint`` is the OTLP/HTTP traces URL, e.g. ``http://localhost:4318/v1/traces`` for the
    Jaeger service in ``docker-compose.yml``.
    """
    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": __version__,
            "argus.semconv_genai.version": SEMCONV_GENAI_VERSION,
        }
    )
    provider = TracerProvider(resource=resource)
    memory = None
    if in_memory:
        memory = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(memory))
    buckets = None
    if bucketed:
        buckets = BucketSpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(buckets))
    jpath = Path(jsonl_path) if jsonl_path is not None else None
    if jpath is not None:
        provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(jpath)))
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    if set_global:
        trace.set_tracer_provider(provider)
    return TracingHandle(
        provider=provider,
        tracer=provider.get_tracer("argus"),
        memory=memory,
        jsonl_path=jpath,
        buckets=buckets,
    )
