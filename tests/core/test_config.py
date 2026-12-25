"""RunConfig: pre-registration is mandatory; config hash is the run identity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from argus.core.config import RunConfig


def cfg(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "exp-1",
        "preregistration": {
            "primary_metric": "success_rate",
            "comparison": "react vs plan_execute",
            "test": "paired_cluster_bootstrap",
            "alpha": 0.05,
        },
        "models": [{"provider": "groq", "model": "openai/gpt-oss-120b", "role": "agent_backbone"}],
    }
    base.update(over)
    return base


def test_yaml_round_trip_and_run_id(tmp_path: Path) -> None:
    c = RunConfig.model_validate(cfg())
    p = tmp_path / "c.yaml"
    p.write_text(c.to_yaml())
    loaded = RunConfig.from_yaml(p)
    assert loaded == c
    assert loaded.run_id() == c.run_id()
    assert c.run_id().startswith("exp-1-") and len(c.run_id()) == len("exp-1-") + 12


def test_run_id_changes_with_content() -> None:
    a = RunConfig.model_validate(cfg())
    b = RunConfig.model_validate(cfg(seeds=[0, 1, 2]))
    assert a.config_hash() != b.config_hash()


def test_preregistration_required() -> None:
    data = cfg()
    del data["preregistration"]
    with pytest.raises(ValidationError, match="preregistration"):
        RunConfig.model_validate(data)


@pytest.mark.parametrize(
    "over",
    [
        {"name": "Bad Name"},
        {"seeds": [1, 1]},
        {"models": []},
        {"preregistration": {"primary_metric": "x", "comparison": "y", "test": "t-test", "alpha": 0.05}},
        {
            "preregistration": {
                "primary_metric": "x",
                "comparison": "y",
                "test": "mcnemar_exact",
                "alpha": 1.5,
            }
        },
        {"unknown_field": 1},
    ],
)
def test_invalid_configs(over: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(cfg(**over))
