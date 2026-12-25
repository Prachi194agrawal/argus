"""RunStore: write-once artifacts and manifest-based tamper detection (ADR-0004)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from argus.core.config import RunConfig
from argus.core.store import ImmutableArtifactError, RunStore
from argus.core.trajectory import Trajectory
from argus.evaluators.base import EvalResult
from tests.conftest import make_trajectory


def test_put_get_and_idempotent(tmp_path: Path, trajectory: Trajectory) -> None:
    store = RunStore(tmp_path, "test-run")
    tid = store.put_trajectory(make_trajectory())  # ID computed when missing
    assert tid == trajectory.trajectory_id
    assert store.put_trajectory(trajectory) == tid  # same identity -> no-op
    assert store.get_trajectory(tid) == trajectory
    assert [t.trajectory_id for t in store.iter_trajectories()] == [tid]


def test_wrong_run_id_rejected(tmp_path: Path, trajectory: Trajectory) -> None:
    with pytest.raises(ValueError, match="run_id"):
        RunStore(tmp_path, "other").put_trajectory(trajectory)


def test_tampered_trajectory_file_is_detected(tmp_path: Path, trajectory: Trajectory) -> None:
    store = RunStore(tmp_path, "test-run")
    tid = store.put_trajectory(trajectory)
    path = next((store.path / "trajectories").glob("*.json"))
    path.write_text(path.read_text().replace("Order 1001 is delivered.", "Refund issued."))
    with pytest.raises(ValidationError):
        store.get_trajectory(tid)
    with pytest.raises(ValidationError):
        store.put_trajectory(trajectory)


def test_blobs_and_evals(tmp_path: Path) -> None:
    store = RunStore(tmp_path, "r")
    h = store.put_blob(b"hello")
    assert store.get_blob(h) == b"hello" and store.put_blob(b"hello") == h
    res = EvalResult(evaluator_id="x@1", trajectory_id="sha256:" + "c" * 64, passed=True)
    store.put_eval("x@1", res.trajectory_id, res)
    store.put_eval("x@1", res.trajectory_id, res)  # identical -> fine
    with pytest.raises(ImmutableArtifactError):
        store.put_eval("x@1", res.trajectory_id, res.model_copy(update={"passed": False}))
    with pytest.raises(ValueError, match="invalid evaluator_id"):
        store.put_eval("../evil", res.trajectory_id, res)
    assert store.read_evals("x@1")[res.trajectory_id]["passed"] is True
    assert store.read_evals("missing@1") == {}


def test_manifest_verify(tmp_path: Path, trajectory: Trajectory) -> None:
    store = RunStore(tmp_path, "test-run")
    assert store.verify() == ["MANIFEST.json missing"]
    store.put_trajectory(trajectory)
    store.put_blob(b"x")
    store.write_manifest()
    assert store.verify() == []
    blob = next((store.path / "blobs").iterdir())
    blob.write_bytes(b"y")
    (store.path / "extra.txt").write_text("new")
    next((store.path / "trajectories").iterdir()).unlink()
    problems = store.verify()
    assert any(p.startswith("modified: blobs/") for p in problems)
    assert "unlisted: extra.txt" in problems
    assert any(p.startswith("missing: trajectories/") for p in problems)


def test_config_write_read(tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(
        {
            "name": "exp",
            "models": [{"provider": "fake", "model": "m", "role": "judge"}],
            "preregistration": {
                "primary_metric": "m",
                "comparison": "c",
                "test": "permutation",
                "alpha": 0.05,
            },
        }
    )
    store = RunStore(tmp_path, cfg.run_id())
    store.write_config(cfg)
    store.write_config(cfg)
    assert store.read_config() == cfg
    with pytest.raises(ValueError, match="run_id"):
        RunStore(tmp_path, "nope").write_config(cfg)


def test_iter_empty(tmp_path: Path) -> None:
    assert list(RunStore(tmp_path, "empty").iter_trajectories()) == []
