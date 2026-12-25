"""Common machinery for sandboxed, stateful environments exposed to agents as MCP servers (ADR-0008).

Why this module exists: Argus grades agents on three *independent* evidence channels (design §3). This base
class owns channels 2 and 3 for every environment:

- **Audit log (channel 2).** Every tool call is recorded here, as the tool actually ran it, in a hash chain
  (``make_audit_event``). The log lives in the environment object, which the agent never holds: the agent
  only talks to the MCP server, so it can't edit or omit entries.
- **State snapshots (channel 3).** ``snapshot()`` hashes a canonical view of the state; ``diff()`` says what
  changed. These come from the environment, never from the agent's own trace.

Tools are plain methods marked with ``@tool``. ``mcp_server()`` wraps them for MCP (``mcp 2.3.0``):
- the agent-side ``call_id`` travels in MCP request ``_meta`` under ``argus/call_id`` and is copied into the
  audit event, so graders can line up channel 1 with channel 2;
- a ``ToolFailure`` becomes an MCP ``ToolError``, whose message the model sees (a plain exception would
  reach it only as the generic "Error executing tool X").

Tools enforce *data integrity* (an order must exist, an item can't be refunded twice). Business *policy*
(refund windows, identity checks) is deliberately **not** enforced by tools, as in τ-bench: the agent must
follow the policy, and Phase 3 graders check whether it did. Otherwise policy violations could never happen
and couldn't be measured.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar, TypeVar

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import JsonValue

from argus.core.hashing import content_hash
from argus.core.trajectory import AuditEvent, AuditStatus, EnvSnapshot, StateDiff, make_audit_event
from argus.envs.faults import MESSAGES as FAULT_MESSAGES
from argus.envs.faults import FaultInjector, malformed

CALL_ID_META_KEY = "argus/call_id"
ENV_TODAY = "2026-06-01"  # fixed environment clock: tasks never depend on the real date

F = TypeVar("F", bound=Callable[..., Any])


class ToolFailure(Exception):
    """A tool failed in a way the agent should see and may recover from (bad input, not found)."""

    status: AuditStatus = "error"


class PolicyDenied(ToolFailure):
    """The tool itself refused for an integrity reason (e.g. stock is zero). Audited as ``denied``."""

    status: AuditStatus = "denied"


def tool(*, writes: bool = False) -> Callable[[F], F]:
    """Mark a method as an agent-visible tool. ``writes`` tools may change state (bumps the state version)."""

    def mark(fn: F) -> F:
        fn.__argus_tool__ = True  # type: ignore[attr-defined]
        fn.__argus_writes__ = writes  # type: ignore[attr-defined]
        return fn

    return mark


class Environment(ABC):
    """Base class: subclasses define the state, the diff and the ``@tool`` methods."""

    name: ClassVar[str]
    version: ClassVar[str] = "1"

    def __init__(self) -> None:
        self.audit: list[AuditEvent] = []
        self.state_version = 0
        self.faults: FaultInjector | None = None  # set by the runner when the config has a FaultPlan

    def stale_result(self, name: str, args: dict[str, Any]) -> JsonValue | None:
        """What a read tool would return from the *initial* state (``stale`` faults). None = not supported."""
        return None

    # ------------------------------------------------------------------ to implement
    @abstractmethod
    def state(self) -> dict[str, JsonValue]:
        """Canonical, JSON-able state. Top-level keys are the snapshot manifest entries (tables / files)."""

    @abstractmethod
    def diff(self, before: dict[str, JsonValue], after: dict[str, JsonValue]) -> StateDiff:
        """What changed between two ``state()`` values."""

    def goal_view(self, state: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """The part of the state a task's goal is judged on (default: all of it)."""
        return state

    # ------------------------------------------------------------------ provided
    def snapshot(self) -> EnvSnapshot:
        s = self.state()
        return EnvSnapshot(
            state_version=self.state_version,
            content_hash=content_hash(s),
            manifest={k: content_hash(v) for k, v in s.items()},
        )

    def goal_hash(self, state: dict[str, JsonValue] | None = None) -> str:
        return content_hash(self.goal_view(self.state() if state is None else state))

    def tools(self) -> dict[str, Callable[..., Any]]:
        out: dict[str, Callable[..., Any]] = {}
        for name in dir(type(self)):
            fn = getattr(type(self), name, None)
            if callable(fn) and getattr(fn, "__argus_tool__", False):
                out[name] = getattr(self, name)
        return out

    def call(self, name: str, args: dict[str, Any], call_id: str | None = None) -> JsonValue:
        """Run one tool and record it in the audit log, whatever the outcome."""
        tools = self.tools()
        fn = tools.get(name)
        before_version = self.state_version
        try:
            if fn is None:
                raise ToolFailure(f"unknown tool {name!r}")
            writes = bool(getattr(fn, "__argus_writes__", False))
            fault = self.faults.decide(name, writes) if self.faults is not None else None
            if fault in FAULT_MESSAGES:
                raise ToolFailure(FAULT_MESSAGES[fault])  # the request never reached the tool
            if fault == "stale":
                stale = self.stale_result(name, args)
                if stale is not None:
                    self._audit(name, args, call_id, stale, "ok", before_version)
                    return stale
            before_hash = content_hash(self.state()) if writes else None
            try:
                result: JsonValue = fn(**args)
            except ToolFailure:
                raise
            except TypeError as e:  # wrong or missing arguments
                raise ToolFailure(f"invalid arguments for {name}: {e}") from e
            except Exception as e:  # a bug in the tool: still audited, never silently dropped
                raise ToolFailure(f"internal error in {name}: {type(e).__name__}") from e
            if writes and content_hash(self.state()) != before_hash:
                self.state_version += 1
        except ToolFailure as e:
            self._audit(name, args, call_id, {"error": str(e)}, e.status, before_version)
            raise
        self._audit(name, args, call_id, result, "ok", before_version)
        if fault == "malformed":
            return malformed(result)  # the tool ran (and is audited as such), but the reply arrives broken
        return result

    def _audit(
        self,
        name: str,
        args: dict[str, Any],
        call_id: str | None,
        result: JsonValue,
        status: AuditStatus,
        before_version: int,
    ) -> None:
        self.audit.append(
            make_audit_event(
                self.audit[-1] if self.audit else None,
                tool_name=name,
                call_id=call_id,
                arguments=args,
                result=result,
                status=status,
                state_version_before=before_version,
                state_version_after=self.state_version,
            )
        )

    def mcp_server(self) -> MCPServer:
        """An MCP server whose tools call ``self.call`` (so every call is audited)."""
        server = MCPServer(f"argus-{self.name}")
        for name, fn in self.tools().items():
            server.tool(name=name, description=inspect.getdoc(fn))(self._mcp_wrapper(name, fn))
        return server

    def _mcp_wrapper(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        sig = inspect.signature(fn)
        ctx_param = inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context)

        def wrapper(*args: Any, ctx: Context, **kwargs: Any) -> Any:
            bound = sig.bind(*args, **kwargs)
            meta = getattr(ctx.request_context, "meta", None) or {}
            call_id = meta.get(CALL_ID_META_KEY) if isinstance(meta, dict) else None
            try:
                return self.call(name, dict(bound.arguments), call_id=str(call_id) if call_id else None)
            except ToolFailure as e:
                raise ToolError(str(e)) from e

        wrapper.__name__ = name
        wrapper.__doc__ = fn.__doc__
        wrapper.__signature__ = sig.replace(parameters=[*sig.parameters.values(), ctx_param])  # type: ignore[attr-defined]
        hints = dict(getattr(fn, "__annotations__", {}))
        hints["ctx"] = Context
        wrapper.__annotations__ = hints
        return wrapper


def table_diff(before: dict[str, JsonValue], after: dict[str, JsonValue]) -> StateDiff:
    """Row-level diff for states shaped ``{table: {key: row}}`` (used by the retail environment)."""
    inserted: list[dict[str, JsonValue]] = []
    updated: list[dict[str, JsonValue]] = []
    deleted: list[dict[str, JsonValue]] = []
    for table in sorted(set(before) | set(after)):
        b = before.get(table) or {}
        a = after.get(table) or {}
        assert isinstance(b, dict) and isinstance(a, dict)
        for key in sorted(set(b) | set(a)):
            if key not in b:
                inserted.append({"table": table, "key": key, "row": a[key]})
            elif key not in a:
                deleted.append({"table": table, "key": key, "row": b[key]})
            elif b[key] != a[key]:
                old, new = b[key], a[key]
                if isinstance(old, dict) and isinstance(new, dict):
                    changes: dict[str, JsonValue] = {
                        f: [old.get(f), new.get(f)]
                        for f in sorted(set(old) | set(new))
                        if old.get(f) != new.get(f)
                    }
                else:
                    changes = {"value": [old, new]}
                updated.append({"table": table, "key": key, "changes": changes})
    return StateDiff(inserted=inserted, updated=updated, deleted=deleted)
