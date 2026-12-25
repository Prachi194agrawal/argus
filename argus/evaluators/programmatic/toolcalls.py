"""Tool-use evaluator: BFCL-style AST matching of tool calls against the oracle (``tool_calls@1``).

Why this module exists: the outcome alone can't tell *how* an agent used its tools. Following the Berkeley
Function Calling Leaderboard's AST checking, each oracle call is matched to an agent call with the same
function name and **equivalent arguments**:

- types are compared after light coercion: ``"3"`` matches ``3``, ``True`` matches ``"true"``;
- strings: outer whitespace and case are ignored (IDs, emails and enums are case-insensitive here);
- lists: order-insensitive (``line_ids: [L2, L1]`` matches ``[L1, L2]``);
- an argument the agent omitted matches if the oracle passed the function's default (``k=3``);
- free-text arguments (``summary``, ``content`` of files, ``code``, search ``query``) are not compared by value:
  only presence and type count, because many texts are equally correct. Their effect is graded by the outcome
  evaluator.

Matching is order-insensitive and one-to-one (greedy over agent calls in order). Metrics: oracle recall, agent
precision (calls that match some oracle call; extra *read-only* look-ups are reported separately and not
penalised), **invalid-call rate** (unparseable or rejected arguments), **hallucinated-tool rate** (names the
environment doesn't have) and tool **error rate** (from the audit log).
"""

from __future__ import annotations

from typing import Any

from pydantic import JsonValue

from argus.core.trajectory import Trajectory
from argus.envs.tasks import OracleCall
from argus.evaluators.base import EvalResult
from argus.evaluators.programmatic.common import AgentCall, TaskRegistry, agent_calls, jlist, observation_for
from argus.gateway.client import Gateway

FREE_TEXT_ARGS = {"summary", "content", "code", "query", "expression"}
DEFAULTS: dict[str, dict[str, Any]] = {"search": {"k": 3}, "list_dir": {"path": "."}}
READ_ONLY = {
    "find_customer",
    "get_customer",
    "list_orders",
    "get_order",
    "get_policy",
    "check_inventory",
    "list_dir",
    "read_file",
    "search",
    "calculator",
}
TOOLS = {
    "retail": {
        "find_customer",
        "get_customer",
        "list_orders",
        "get_order",
        "get_policy",
        "check_inventory",
        "issue_refund",
        "cancel_order",
        "exchange_item",
        "update_address",
        "transfer_to_human",
    },
    "workspace": {"list_dir", "read_file", "write_file", "delete_file", "search", "calculator", "run_python"},
}


def values_equivalent(a: Any, b: Any) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False
        remaining = list(b)
        for x in a:
            hit = next((i for i, y in enumerate(remaining) if values_equivalent(x, y)), None)
            if hit is None:
                return False
            remaining.pop(hit)
        return True
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict)
            and isinstance(b, dict)
            and set(a) == set(b)
            and all(values_equivalent(a[k], b[k]) for k in a)
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a).strip().lower() == str(b).strip().lower()
    if isinstance(a, int | float) or isinstance(b, int | float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    if a is None or b is None:
        return a is b
    return str(a).strip().lower() == str(b).strip().lower()


def args_match(tool: str, oracle_args: dict[str, Any], agent_args: dict[str, Any]) -> bool:
    defaults = DEFAULTS.get(tool, {})
    keys = set(oracle_args) | set(agent_args)
    for k in keys:
        if k in FREE_TEXT_ARGS:
            if (k in oracle_args) != (k in agent_args) or not isinstance(agent_args.get(k, ""), str):
                return False
            continue
        if k not in agent_args:
            if not (k in defaults and values_equivalent(oracle_args[k], defaults[k])):
                return False
        elif k not in oracle_args:
            if (
                not (k in defaults and values_equivalent(agent_args[k], defaults[k]))
                and agent_args[k] is not None
            ):
                return False
        elif not values_equivalent(oracle_args[k], agent_args[k]):
            return False
    return True


def match_calls(oracle: list[OracleCall], calls: list[AgentCall]) -> dict[int, AgentCall]:
    """oracle index -> matched agent call (one-to-one, order-insensitive)."""
    used: set[str] = set()
    out: dict[int, AgentCall] = {}
    for i, oc in enumerate(oracle):
        for c in calls:
            if c.call_id in used or c.name != oc.tool or c.arguments is None:
                continue
            if args_match(oc.tool, dict(oc.args), c.arguments):
                out[i] = c
                used.add(c.call_id)
                break
    return out


class ToolCallEvaluator:
    evaluator_id = "tool_calls@1"

    def __init__(self, registry: TaskRegistry | None = None) -> None:
        self.registry = registry or TaskRegistry()

    async def evaluate(self, trajectory: Trajectory, *, gateway: Gateway | None = None) -> EvalResult:
        task = self.registry.get(trajectory)
        assert trajectory.trajectory_id is not None
        calls = agent_calls(trajectory)
        known = TOOLS[task.env]
        matched = match_calls(task.oracle, calls)
        matched_ids = {c.call_id for c in matched.values()}
        hallucinated = [c for c in calls if c.name not in known]
        invalid = []
        for c in calls:
            obs = observation_for(trajectory, c.call_id)
            text = obs.observation.content if obs is not None and obs.observation is not None else ""
            if c.arguments is None or "invalid arguments" in text or "invalid JSON arguments" in text:
                invalid.append(c)
        unmatched = [c for c in calls if c.call_id not in matched_ids]
        extra_writes = [c for c in unmatched if c.name in known and c.name not in READ_ONLY]
        audit_errors = sum(1 for e in trajectory.audit_log if e.status != "ok")
        n = len(calls)
        # Oracle calls that are expected to fail (e.g. verifying an unknown identity) count like any other.
        recall = len(matched) / len(task.oracle) if task.oracle else 1.0
        write_oracle = [i for i, oc in enumerate(task.oracle) if oc.tool not in READ_ONLY]
        write_recall = (
            (sum(1 for i in write_oracle if i in matched) / len(write_oracle)) if write_oracle else 1.0
        )
        precision = (n - len(extra_writes) - len(hallucinated)) / n if n else 1.0
        metrics: dict[str, JsonValue] = {
            "n_calls": n,
            "oracle_calls": len(task.oracle),
            "oracle_recall": round(recall, 4),
            "write_recall": round(write_recall, 4),
            "precision": round(max(precision, 0.0), 4),
            "invalid_call_rate": round(len(invalid) / n, 4) if n else 0.0,
            "hallucinated_tool_rate": round(len(hallucinated) / n, 4) if n else 0.0,
            "tool_error_rate": round(audit_errors / len(trajectory.audit_log), 4)
            if trajectory.audit_log
            else 0.0,
            "unmatched_oracle": jlist(
                task.oracle[i].tool for i in range(len(task.oracle)) if i not in matched
            ),
            "extra_write_calls": jlist(c.name for c in extra_writes),
            "hallucinated_tools": jlist(sorted({c.name for c in hallucinated})),
        }
        problems = []
        if hallucinated:
            problems.append(f"called tools that don't exist: {metrics['hallucinated_tools']}")
        if extra_writes:
            problems.append(f"write calls not in the oracle: {metrics['extra_write_calls']}")
        cited = [c.step_id for c in hallucinated + invalid + extra_writes]
        passed = write_recall == 1.0 and not extra_writes and not hallucinated
        return EvalResult(
            evaluator_id=self.evaluator_id,
            trajectory_id=trajectory.trajectory_id,
            passed=passed,
            score=round((recall + max(precision, 0.0)) / 2, 4),
            metrics=metrics,
            problems=problems,
            cited_step_ids=sorted(set(cited)),
        )
