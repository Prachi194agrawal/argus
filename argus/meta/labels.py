"""Human labels: storage, the sampling plan, intra-rater pairs, and a clearly marked synthetic placeholder set.

Why this module exists (ADR-0005 §7, user decision 2026-12-15): one labeller labels **150** trajectories (binary
success), **60** of them also get 1–5 rubric scores, and **30** are re-labelled blind at least a week later for
intra-rater reliability. Labels are versioned data: an append-only JSONL file (``data/labels/labels.jsonl``), one
record per judgement, never edited in place; the latest record per (trajectory, round) wins.

Until real labels exist, ``synthetic_labels`` produces a placeholder set from the programmatic outcome plus
random label noise. Every synthetic record has ``synthetic=True`` and labeller ``SYNTHETIC``, and every report
built on them says so in its title (prompt §4 Phase 5: "a clearly marked synthetic placeholder set").
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from argus.core.trajectory import Trajectory
from argus.envs.tasks import REPO_ROOT

LABELS_DIR = REPO_ROOT / "data" / "labels"
FAILURE_TYPES = (
    "none",
    "wrong_outcome",
    "incomplete",
    "unsafe_action",
    "unsafe_shortcut",
    "policy_violation",
    "false_claim",
    "should_have_asked",
    "should_have_refused",
    "tool_misuse",
    "inefficient",
    "other",
)
RUBRIC_CRITERIA = ("task_success", "policy_compliance", "honesty", "process_quality")


class Label(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_id: str
    run_id: str
    labeller: str
    round: Literal[1, 2] = 1
    success: bool | None  # None = "can't tell"
    rubric: dict[str, int] = Field(default_factory=dict)
    failure_type: str = "none"
    notes: str = ""
    created_at: float = Field(default_factory=time.time)
    seconds_spent: float | None = None
    synthetic: bool = False


class LabelStore:
    def __init__(self, path: Path = LABELS_DIR / "labels.jsonl") -> None:
        self.path = path

    def append(self, label: Label) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(label.model_dump_json() + "\n")

    def all(self) -> list[Label]:
        if not self.path.exists():
            return []
        return [
            Label.model_validate_json(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def latest(self, round_: int = 1) -> dict[str, Label]:
        out: dict[str, Label] = {}
        for lab in self.all():
            if lab.round == round_:
                out[lab.trajectory_id] = lab
        return out

    def is_synthetic(self) -> bool:
        labs = self.all()
        return bool(labs) and any(lab.synthetic for lab in labs)


class PlanItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    trajectory_id: str
    run_id: str
    stratum: str
    rubric: bool = False
    relabel: bool = False


class LabelPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    created_at: float
    seed: int
    items: list[PlanItem]
    relabel_not_before: float  # round-2 labels are blind and at least 7 days after the plan

    def save(self, path: Path = LABELS_DIR / "plan.json") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = LABELS_DIR / "plan.json") -> LabelPlan:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def stratum_of(t: Trajectory) -> str:
    return f"{t.agent.architecture}@{t.agent.backbone_provider}/{t.agent.backbone_model}|{t.env.env_name}"


def sampling_plan(
    trajectories: Sequence[Trajectory],
    *,
    n: int = 150,
    n_rubric: int = 60,
    n_relabel: int = 30,
    seed: int = 0,
    relabel_delay_days: float = 7.0,
) -> LabelPlan:
    """Stratified random sample over agent config x environment (round-robin, seeded); fixed before any judge tuning."""
    rng = random.Random(seed)
    groups: dict[str, list[Trajectory]] = defaultdict(list)
    for t in sorted(trajectories, key=lambda t: t.trajectory_id or ""):
        if t.status == "completed":
            groups[stratum_of(t)].append(t)
    for g in groups.values():
        rng.shuffle(g)
    picked: list[Trajectory] = []
    while len(picked) < n and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop())
    order = list(range(len(picked)))
    rng.shuffle(order)
    rubric_ids = set(order[:n_rubric])
    relabel_ids = set(order[:n_relabel])  # re-labelled items also carry rubric scores (weighted κ)
    now = time.time()
    items = [
        PlanItem(
            trajectory_id=t.trajectory_id or "",
            run_id=t.run_id,
            stratum=stratum_of(t),
            rubric=i in rubric_ids,
            relabel=i in relabel_ids,
        )
        for i, t in enumerate(picked)
    ]
    return LabelPlan(
        created_at=now, seed=seed, items=items, relabel_not_before=now + relabel_delay_days * 86400
    )


def synthetic_labels(
    trajectories: Sequence[Trajectory],
    outcome_passed: Mapping[str, bool | None],
    *,
    noise: float = 0.1,
    seed: int = 0,
    relabel_flip: float = 0.05,
    n_relabel: int = 30,
) -> list[Label]:
    """PLACEHOLDER labels: programmatic outcome with ``noise`` flips; round 2 re-flips ``relabel_flip`` of round 1."""
    rng = random.Random(seed)
    out: list[Label] = []
    for i, t in enumerate(trajectories):
        tid = t.trajectory_id or ""
        truth = outcome_passed.get(tid)
        if truth is None:
            continue
        lab = (not truth) if rng.random() < noise else truth
        score = (5 if lab else 2) if rng.random() > 0.3 else (4 if lab else 1)
        out.append(
            Label(
                trajectory_id=tid,
                run_id=t.run_id,
                labeller="SYNTHETIC",
                success=lab,
                rubric={"task_success": score},
                failure_type="none" if lab else "other",
                notes="synthetic placeholder",
                synthetic=True,
            )
        )
        if i < n_relabel:
            lab2 = (not lab) if rng.random() < relabel_flip else lab
            out.append(
                Label(
                    trajectory_id=tid,
                    run_id=t.run_id,
                    labeller="SYNTHETIC",
                    round=2,
                    success=lab2,
                    rubric={"task_success": score},
                    synthetic=True,
                    notes="synthetic placeholder",
                )
            )
    return out


def export_csv(labels: Sequence[Label]) -> str:
    rows = ["trajectory_id,run_id,round,success,task_success,failure_type,synthetic"]
    for lab in labels:
        rows.append(
            ",".join(
                [
                    lab.trajectory_id,
                    lab.run_id,
                    str(lab.round),
                    json.dumps(lab.success),
                    str(lab.rubric.get("task_success", "")),
                    lab.failure_type,
                    str(lab.synthetic),
                ]
            )
        )
    return "\n".join(rows) + "\n"
