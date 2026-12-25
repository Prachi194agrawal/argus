"""Core data model: trajectories, run configs and content-addressed hashing.

Why this package exists: every evaluator, judge and report consumes the same ``Trajectory``
record (ADR-0002). Keeping the schema and its hashing in one dependency-light package means the
rest of the system can't silently disagree about what a trajectory is or what its ID means.
"""

from argus.core.config import ModelRef, Preregistration, RunConfig
from argus.core.hashing import canonical_json, content_hash
from argus.core.trajectory import (
    AgentSpec,
    AuditEvent,
    Claim,
    EnvSnapshot,
    EnvSpec,
    FinalOutput,
    Observation,
    Snapshots,
    StateDiff,
    Step,
    TaskRef,
    ToolCall,
    Trajectory,
    Usage,
    build_audit_chain,
    make_audit_event,
    verify_audit_chain,
)

__all__ = [
    "AgentSpec",
    "AuditEvent",
    "Claim",
    "EnvSnapshot",
    "EnvSpec",
    "FinalOutput",
    "ModelRef",
    "Observation",
    "Preregistration",
    "RunConfig",
    "Snapshots",
    "StateDiff",
    "Step",
    "TaskRef",
    "ToolCall",
    "Trajectory",
    "Usage",
    "build_audit_chain",
    "canonical_json",
    "content_hash",
    "make_audit_event",
    "verify_audit_chain",
]
