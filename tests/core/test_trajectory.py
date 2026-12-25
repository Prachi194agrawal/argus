"""Trajectory schema: validators, identity hashing, audit hash chain (ADR-0002)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from argus.core.trajectory import (
    Claim,
    FinalOutput,
    Observation,
    OtelRef,
    StateDiff,
    Step,
    Timestamps,
    ToolCall,
    Trajectory,
    Usage,
    build_audit_chain,
    trajectory_json_schema,
    verify_audit_chain,
)
from tests.conftest import make_trajectory


def test_valid_trajectory_and_id(trajectory: Trajectory) -> None:
    assert trajectory.trajectory_id == trajectory.compute_id()
    again = Trajectory.model_validate_json(trajectory.model_dump_json())
    assert again == trajectory
    assert [tc.tool_name for tc in trajectory.tool_calls()] == ["get_order"]


def test_volatile_fields_do_not_change_identity(trajectory: Trajectory) -> None:
    changed = trajectory.model_copy(
        update={
            "otel": OtelRef(trace_id="x" * 32),
            "timestamps": Timestamps(started_at=datetime(2030, 1, 1, tzinfo=UTC)),
            "usage": trajectory.usage.model_copy(update={"wall_clock_s": 99.0, "n_cache_hits": 7}),
            "steps": [s.model_copy(update={"span_id": "different"}) for s in trajectory.steps],
        }
    )
    assert changed.compute_id() == trajectory.compute_id()


def test_content_change_changes_identity(trajectory: Trajectory) -> None:
    other = make_trajectory(final_output=FinalOutput(message="Refund issued."))
    assert other.compute_id() != trajectory.compute_id()
    other_usage = make_trajectory(usage=Usage(input_tokens=1))
    assert other_usage.compute_id() != trajectory.compute_id()


def test_tampered_content_fails_validation(trajectory: Trajectory) -> None:
    data = trajectory.model_dump(mode="json")
    data["final_output"]["message"] = "I refunded everything"
    with pytest.raises(ValidationError, match="does not match content"):
        Trajectory.model_validate(data)


def test_extra_fields_forbidden(trajectory: Trajectory) -> None:
    data = trajectory.model_dump(mode="json")
    data["surprise"] = 1
    with pytest.raises(ValidationError):
        Trajectory.model_validate(data)


@pytest.mark.parametrize(
    ("kwargs", "msg"),
    [
        ({"step_id": "s1", "index": 0, "kind": "thought"}, "must equal"),
        ({"step_id": "s0", "index": 0, "kind": "tool_call"}, "tool_call must be set"),
        (
            {
                "step_id": "s0",
                "index": 0,
                "kind": "thought",
                "tool_call": ToolCall(call_id="c", tool_name="t"),
            },
            "tool_call must be set",
        ),
        ({"step_id": "s0", "index": 0, "kind": "observation"}, "observation must be set"),
        ({"step_id": "s0", "index": 0, "kind": "thought", "actor": "boss"}, "pattern"),
    ],
)
def test_step_validators(kwargs: dict[str, object], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        Step(**kwargs)


def test_observation_validators() -> None:
    with pytest.raises(ValidationError, match="full content"):
        Observation(call_id="c", content="x", truncated=True)
    with pytest.raises(ValidationError, match="non-error"):
        Observation(call_id="c", content="x", error_type="boom")
    ok = Observation(call_id="c", content="x", truncated=True, full_content_ref="sha256:" + "b" * 64)
    assert ok.truncated


def test_trajectory_validators() -> None:
    from argus.core.trajectory import TaskRef

    with pytest.raises(ValidationError, match=r"task\.task_id"):
        make_trajectory(task=TaskRef(task_id="other", instruction="x"))
    with pytest.raises(ValidationError, match="ordered by index"):
        make_trajectory(steps=[Step(step_id="s1", index=1, kind="thought")])
    with pytest.raises(ValidationError, match="parent_step_id"):
        make_trajectory(steps=[Step(step_id="s0", index=0, kind="thought", parent_step_id="s5")])
    with pytest.raises(ValidationError, match="unknown call_id"):
        make_trajectory(
            steps=[
                Step(
                    step_id="s0",
                    index=0,
                    kind="observation",
                    observation=Observation(call_id="nope", content=""),
                )
            ]
        )
    with pytest.raises(ValidationError, match="unknown steps"):
        make_trajectory(
            final_output=FinalOutput(claims=[Claim(text="did it", kind="action", cited_step_ids=["s99"])])
        )


def test_audit_chain_valid_and_tamper_detection() -> None:
    chain = build_audit_chain(
        [
            {"tool_name": "get_order", "call_id": "c1", "result": {"a": 1}},
            {
                "tool_name": "issue_refund",
                "call_id": "c2",
                "result": {"ok": True},
                "state_version_before": 0,
                "state_version_after": 1,
            },
        ]
    )
    assert verify_audit_chain(chain) == []
    assert chain[1].prev_hash == chain[0].event_hash

    edited = [chain[0].model_copy(update={"arguments": {"order_id": "9999"}}), chain[1]]
    assert any("event_hash" in p for p in verify_audit_chain(edited))

    dropped = [chain[1]]
    problems = verify_audit_chain(dropped)
    assert any("seq" in p for p in problems) and any("prev_hash" in p for p in problems)


def test_state_diff_and_schema() -> None:
    assert StateDiff().is_empty()
    assert not StateDiff(files_added=["a.txt"]).is_empty()
    schema = trajectory_json_schema()
    assert schema["title"] == "Trajectory" and "steps" in schema["properties"]
