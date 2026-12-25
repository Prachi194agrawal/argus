"""Experiment configuration: one YAML file = one reproducible, pre-registered experiment.

Why this module exists: the config hash is the run's identity (ADR-0004), and the user decided that
every experiment must declare its primary metric, comparison, test and significance level *before*
it runs (ADR-0005 §10). Making ``preregistration`` a required, validated field means an experiment
without one cannot even be loaded, let alone run.

The schema is deliberately small in Phase 1; Phase 2 adds agent, environment and task-suite blocks.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from argus.core.hashing import content_hash, short_hash
from argus.envs.faults import FaultPlan

Role = Literal["agent_backbone", "judge", "user_sim", "utility"]
StatTest = Literal[
    "cluster_bootstrap_ci",
    "paired_cluster_bootstrap",
    "mcnemar_exact",
    "permutation",
]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ModelRef(_Model):
    """A model used in a specific role. ``provider`` matches a key in ``configs/providers.yaml``."""

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    role: Role
    params: dict[str, JsonValue] = Field(default_factory=dict)


class Preregistration(_Model):
    """Declared before the run; fixed by the config hash. Anything else is exploratory."""

    primary_metric: str = Field(min_length=1)
    comparison: str = Field(min_length=1)
    test: StatTest
    alpha: float = Field(gt=0, lt=1)
    min_detectable_effect: float | None = Field(default=None, gt=0)


Architecture = Literal["react", "plan_execute", "supervisor", "oracle"]


class AgentConfig(_Model):
    """One system under test: an architecture on a backbone model."""

    architecture: Architecture
    backbone: ModelRef

    def key(self) -> str:
        return f"{self.architecture}@{self.backbone.provider}/{self.backbone.model}"


class ExtraSeeds(_Model):
    """Extra seeds on a deterministic stratified subset (user decision: 3 seeds on 40 tasks)."""

    n_tasks: int = Field(gt=0)
    seeds: list[int] = Field(min_length=1)
    stratify_by: Literal["template", "difficulty", "category"] = "template"


class RunConfig(_Model):
    config_version: Literal["argus.run_config/0.1", "argus.run_config/0.2"] = "argus.run_config/0.2"
    name: str = Field(min_length=1, max_length=80)
    description: str = ""
    preregistration: Preregistration
    models: list[ModelRef] = Field(default_factory=list)  # judges / utility models (Phase 4+)
    agents: list[AgentConfig] = Field(default_factory=list)  # systems under test (Phase 2+)
    envs: list[Literal["retail", "workspace"]] = Field(default_factory=list)
    extra_seeds: ExtraSeeds | None = None
    user_sim: ModelRef | None = None
    faults: FaultPlan | None = None  # Phase 7: tool fault injection
    task_suite: Literal["main", "injection"] = "main"  # Phase 7: "injection" = prompt-injection variants
    env: str | None = None
    task_ids: list[str] | None = None
    seeds: list[int] = Field(default_factory=lambda: [0], min_length=1)
    max_steps: int = Field(default=30, gt=0)
    budget_usd: float = Field(default=0.0, ge=0)
    final: bool = False  # only `final: true` configs may use non-development models
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _slug_safe(cls, v: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]*", v):
            raise ValueError("name must be lowercase letters, digits, '-' or '_' (used in run IDs)")
        return v

    @model_validator(mode="after")
    def _has_models(self) -> RunConfig:
        if not self.models and not self.agents:
            raise ValueError("a run config needs at least one model or agent")
        if self.extra_seeds is not None and set(self.extra_seeds.seeds) & set(self.seeds):
            raise ValueError("extra_seeds.seeds must not repeat the base seeds")
        return self

    @field_validator("seeds")
    @classmethod
    def _unique_seeds(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError("seeds must be unique")
        return v

    def config_hash(self) -> str:
        return content_hash(self)

    def run_id(self) -> str:
        """Deterministic run ID: ``<name>-<12 hex of config hash>``."""
        return f"{self.name}-{short_hash(self.config_hash())}"

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
