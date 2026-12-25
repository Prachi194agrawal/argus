"""Judge configurations from YAML (``configs/judges*.yaml``) -> evaluator objects; judge cost report.

Why this module exists: which judges run, on which criteria, with which models and methods, is part of an
experiment's definition, so it lives in a versioned config file, not in code. The cost report answers the
Phase 4 gate question "cost per judged trajectory for each method" from stored eval results only.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from argus.core.store import RunStore
from argus.evaluators.agent_judge.judge import AgentJudge
from argus.evaluators.base import Evaluator
from argus.evaluators.geval.deepeval_baseline import DeepEvalGEvalBaseline
from argus.evaluators.geval.judge import GEvalJudge, JudgeModel
from argus.evaluators.jev_judge import JevJudge
from argus.evaluators.panel.panel import PanelJudge
from argus.evaluators.programmatic.common import TaskRegistry


class JudgeSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["geval", "agent", "deepeval", "panel", "jev"] = "geval"
    criterion: str = "task_success"
    judge: str | None = None  # name of a model in `models` (not for panels)
    evidence: bool = True
    normalize: bool = False
    members: list[str] = Field(default_factory=list)  # panel: judge model names (geval members)
    aggregation: Literal["mean", "majority", "weighted"] = "mean"
    weights: dict[str, float] = Field(default_factory=dict)
    name: str | None = None


class JudgesFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    models: list[JudgeModel]
    judges: list[JudgeSpec]

    @classmethod
    def load(cls, path: str | Path) -> JudgesFile:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def build_judges(
    cfg: JudgesFile, registry: TaskRegistry | None = None, steps_dir: Path | None = None
) -> list[Evaluator]:
    reg = registry or TaskRegistry()
    models = {m.name: m for m in cfg.models}
    kw: dict[str, Any] = {"steps_dir": steps_dir} if steps_dir is not None else {}
    out: list[Evaluator] = []
    for spec in cfg.judges:
        if spec.type == "panel":
            members: list[Evaluator] = [
                GEvalJudge(
                    spec.criterion,
                    models[n],
                    registry=reg,
                    evidence=spec.evidence,
                    normalize=spec.normalize,
                    **kw,
                )
                for n in spec.members
            ]
            out.append(
                PanelJudge(
                    spec.name or spec.criterion, members, how=spec.aggregation, weights=spec.weights or None
                )
            )
            continue
        if spec.judge is None or spec.judge not in models:
            raise ValueError(f"judge spec needs a known `judge` model name (got {spec.judge!r})")
        jm = models[spec.judge]
        if spec.type == "geval":
            out.append(
                GEvalJudge(
                    spec.criterion, jm, registry=reg, evidence=spec.evidence, normalize=spec.normalize, **kw
                )
            )
        elif spec.type == "jev":
            out.append(
                JevJudge(spec.criterion, jm, registry=reg, evidence=spec.evidence, normalize=spec.normalize)
            )
        elif spec.type == "agent":
            out.append(AgentJudge(spec.criterion, jm, registry=reg))
        else:
            out.append(DeepEvalGEvalBaseline(spec.criterion, jm, registry=reg))
    return out


def judge_cost_report(run_dir: Path, evaluator_ids: list[str]) -> dict[str, Any]:
    """Per judge evaluator: judged trajectories, calls/tokens per trajectory, Unknown and invalid rates."""
    store = RunStore(run_dir.parent, run_dir.name)
    report: dict[str, Any] = {"run_id": store.run_id, "judges": {}}
    for eid in evaluator_ids:
        res = store.read_evals(eid)
        if not res:
            continue
        cols: dict[str, list[float]] = defaultdict(list)
        unknown = invalid = 0
        for r in res.values():
            raw_m = r.get("metrics") if isinstance(r, dict) else None
            m: dict[str, Any] = raw_m if isinstance(raw_m, dict) else {}
            for k in (
                "judge_calls",
                "judge_input_tokens",
                "judge_output_tokens",
                "judge_cost_usd",
                "judge_hypothetical_cost_usd",
                "judge_cache_hits",
                "judge_tokens",
            ):
                val = m.get(k)
                if isinstance(val, int | float):
                    cols[k].append(float(val))
            unknown += bool(m.get("unknown"))
            invalid += bool(m.get("invalid"))
        n = len(res)
        report["judges"][eid] = {
            "judged_trajectories": n,
            **{f"mean_{k}": round(statistics.fmean(v), 4) for k, v in sorted(cols.items())},
            "unknown_rate": round(unknown / n, 4),
            "invalid_rate": round(invalid / n, 4),
            "pass_rate": round(sum(1 for r in res.values() if r.get("passed")) / n, 4),
        }
    return report
