"""Property-based tests (hypothesis): JSON round-trips and hash stability for arbitrary trajectories."""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from argus.core.hashing import canonical_json, content_hash
from argus.core.trajectory import (
    AgentSpec,
    EnvSpec,
    FinalOutput,
    Observation,
    Step,
    TaskRef,
    ToolCall,
    Trajectory,
    Usage,
    build_audit_chain,
)

text = st.text(max_size=30)
ident = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=12)
json_scalar = (
    st.none()
    | st.booleans()
    | st.integers(-(10**9), 10**9)
    | st.floats(allow_nan=False, allow_infinity=False)
    | text
)
json_value = st.recursive(
    json_scalar,
    lambda children: st.lists(children, max_size=3) | st.dictionaries(text, children, max_size=3),
    max_leaves=10,
)
json_obj = st.dictionaries(ident, json_value, max_size=4)


@st.composite
def step_lists(draw: st.DrawFn) -> list[Step]:
    steps: list[Step] = []
    n_actions = draw(st.integers(0, 6))
    for _ in range(n_actions):
        i = len(steps)
        actor = draw(st.sampled_from(["agent", "user_sim", "worker:researcher"]))
        if draw(st.booleans()):
            call_id = f"c{i}"
            steps.append(
                Step(
                    step_id=f"s{i}",
                    index=i,
                    actor=actor,
                    kind="tool_call",
                    tool_call=ToolCall(call_id=call_id, tool_name=draw(ident), arguments=draw(json_obj)),
                )
            )
            is_err = draw(st.booleans())
            steps.append(
                Step(
                    step_id=f"s{i + 1}",
                    index=i + 1,
                    actor=actor,
                    kind="observation",
                    observation=Observation(
                        call_id=call_id,
                        content=draw(text),
                        is_error=is_err,
                        error_type="boom" if is_err else None,
                    ),
                )
            )
        else:
            kind = draw(st.sampled_from(["thought", "message", "plan", "handoff"]))
            parent = f"s{i - 1}" if i > 0 and draw(st.booleans()) else None
            steps.append(
                Step(
                    step_id=f"s{i}",
                    index=i,
                    actor=actor,
                    kind=kind,
                    content=draw(text),
                    parent_step_id=parent,
                )
            )
    return steps


@st.composite
def trajectories(draw: st.DrawFn) -> Trajectory:
    task_id = draw(ident)
    steps = draw(step_lists())
    audit = build_audit_chain(
        {
            "tool_name": s.tool_call.tool_name,
            "call_id": s.tool_call.call_id,
            "arguments": s.tool_call.arguments,
            "result": draw(json_value),
        }
        for s in steps
        if s.tool_call is not None
    )
    traj = Trajectory(
        run_id=draw(ident),
        task_id=task_id,
        trial_index=draw(st.integers(0, 5)),
        seed=draw(st.none() | st.integers(0, 2**31)),
        agent=AgentSpec(architecture=draw(ident), backbone_provider=draw(ident), backbone_model=draw(ident)),
        env=EnvSpec(env_name=draw(ident)),
        task=TaskRef(task_id=task_id, instruction=draw(text)),
        steps=steps,
        audit_log=audit,
        final_output=FinalOutput(message=draw(st.none() | text)),
        usage=Usage(
            input_tokens=draw(st.integers(0, 10**6)), cost_usd=draw(st.floats(0, 10, allow_nan=False))
        ),
        status=draw(st.sampled_from(["completed", "max_steps", "error", "timeout"])),
    )
    return traj.with_id() if draw(st.booleans()) else traj


@settings(max_examples=150, deadline=None)
@given(trajectories())
def test_json_round_trip_is_lossless(traj: Trajectory) -> None:
    again = Trajectory.model_validate_json(traj.model_dump_json())
    assert again == traj
    assert again.compute_id() == traj.compute_id()


@settings(max_examples=150, deadline=None)
@given(trajectories())
def test_identity_hash_is_deterministic(traj: Trajectory) -> None:
    rebuilt = Trajectory.model_validate(traj.model_dump(mode="python"))
    assert rebuilt.compute_id() == traj.compute_id()
    assert traj.with_id().trajectory_id == traj.compute_id()


@settings(max_examples=100, deadline=None)
@given(json_obj)
def test_canonical_json_independent_of_insertion_order(obj: dict[str, Any]) -> None:
    reversed_obj = dict(reversed(list(obj.items())))
    assert canonical_json(obj) == canonical_json(reversed_obj)
    assert content_hash(obj) == content_hash(reversed_obj)
