"""JSONL span exporter and reader.

Why this module exists: Jaeger is a viewer, not our system of record (ADR-0004). Every run also
writes its raw spans as JSON Lines (``runs/<id>/traces.jsonl``), one span per line, so the
spans -> ``Trajectory`` adapter and the replay tool work offline and without a tracing backend.
``SpanRecord`` is the typed, backend-independent form both the exporter and the adapter use.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from pydantic import BaseModel, ConfigDict, Field


class SpanEventRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    time_unix_nano: int
    attributes: dict[str, Any] = Field(default_factory=dict)


class SpanRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    status_code: str = "UNSET"
    status_description: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[SpanEventRecord] = Field(default_factory=list)
    resource: dict[str, Any] = Field(default_factory=dict)

    def attr(self, key: str, default: Any = None) -> Any:
        return self.attributes.get(key, default)


def _plain(attrs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in dict(attrs or {}).items():
        out[str(k)] = list(v) if isinstance(v, tuple) else v
    return out


def span_to_record(span: ReadableSpan) -> SpanRecord:
    ctx = span.get_span_context()
    assert ctx is not None
    return SpanRecord(
        trace_id=format(ctx.trace_id, "032x"),
        span_id=format(ctx.span_id, "016x"),
        parent_span_id=format(span.parent.span_id, "016x") if span.parent is not None else None,
        name=span.name,
        kind=span.kind.name,
        start_time_unix_nano=int(span.start_time or 0),
        end_time_unix_nano=int(span.end_time or 0),
        status_code=span.status.status_code.name,
        status_description=span.status.description,
        attributes=_plain(span.attributes),
        events=[
            SpanEventRecord(name=e.name, time_unix_nano=int(e.timestamp), attributes=_plain(e.attributes))
            for e in span.events
        ],
        resource=_plain(span.resource.attributes),
    )


class JsonlSpanExporter(SpanExporter):
    """Append finished spans to a JSONL file (thread-safe)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = [span_to_record(s).model_dump_json() for s in spans]
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def read_spans(path: str | Path) -> list[SpanRecord]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(SpanRecord.model_validate(json.loads(line)))
    return out
