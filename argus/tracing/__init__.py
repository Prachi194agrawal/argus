"""Tracing: GenAI-semconv spans, exporters (OTLP, JSONL) and the spans -> Trajectory adapter.

Why this package exists: telemetry must be standard (viewable in any OTel backend such as Jaeger)
while evaluation needs Argus's own ``Trajectory`` record. This package produces the former and
converts it into the latter. See ADR-0001 (semconv v0.1.0) and ADR-0002.
"""

from argus.tracing.adapter import AdapterError, spans_to_steps, spans_to_trajectory
from argus.tracing.instrument import AgentTracer, ToolSpan
from argus.tracing.jsonl import JsonlSpanExporter, SpanRecord, read_spans, span_to_record
from argus.tracing.setup import TracingHandle, configure_tracing

__all__ = [
    "AdapterError",
    "AgentTracer",
    "JsonlSpanExporter",
    "SpanRecord",
    "ToolSpan",
    "TracingHandle",
    "configure_tracing",
    "read_spans",
    "span_to_record",
    "spans_to_steps",
    "spans_to_trajectory",
]
