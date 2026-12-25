"""Run directory store: immutable, content-addressed run artifacts (ADR-0004).

Why this module exists: "every number comes from ``runs/<run_id>/``" only works if artifacts can't be
silently overwritten. All writes go through ``RunStore``: trajectories and blobs are write-once
(rewriting identical bytes is a no-op, different bytes raise), and ``MANIFEST.json`` lets
``verify()`` detect any file edited after the fact.

Layout::

    runs/<run_id>/
      config.yaml, config.hash
      trajectories/<hex>.json
      blobs/<hex>
      evals/<evaluator_id>/<hex>.json
      MANIFEST.json
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from argus.core.config import RunConfig
from argus.core.hashing import HASH_PREFIX, canonical_json, sha256_hex
from argus.core.trajectory import Trajectory

MANIFEST = "MANIFEST.json"


class ImmutableArtifactError(RuntimeError):
    """Raised when code tries to overwrite an artifact with different content."""


def _hex(h: str) -> str:
    return h.removeprefix(HASH_PREFIX)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ImmutableArtifactError(f"refusing to overwrite {path} with different content")
        return
    _atomic_write(path, data)


class RunStore:
    """Read/write access to one run directory."""

    def __init__(self, root: str | Path, run_id: str) -> None:
        self.run_id = run_id
        self.path = Path(root) / run_id
        self.path.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- config
    def write_config(self, config: RunConfig) -> None:
        if config.run_id() != self.run_id:
            raise ValueError(f"config run_id {config.run_id()} != store run_id {self.run_id}")
        _write_once(self.path / "config.yaml", config.to_yaml().encode("utf-8"))
        _write_once(self.path / "config.hash", (config.config_hash() + "\n").encode("utf-8"))

    def read_config(self) -> RunConfig:
        return RunConfig.from_yaml(self.path / "config.yaml")

    # ---------------------------------------------------------------- trajectories
    def put_trajectory(self, traj: Trajectory) -> str:
        """Store a trajectory (its ID is computed if missing). Returns the trajectory ID."""
        if traj.run_id != self.run_id:
            raise ValueError(f"trajectory run_id {traj.run_id} != store run_id {self.run_id}")
        traj = traj if traj.trajectory_id is not None else traj.with_id()
        assert traj.trajectory_id is not None
        path = self.path / "trajectories" / f"{_hex(traj.trajectory_id)}.json"
        if path.exists():
            # Same identity hash = same content; only volatile fields (timestamps, OTel IDs) may
            # differ. Keep the first copy. Loading re-validates the stored file's own hash, so a
            # tampered file raises here instead of being silently kept.
            Trajectory.model_validate_json(path.read_bytes())
            return traj.trajectory_id
        _atomic_write(path, traj.model_dump_json(indent=2).encode("utf-8"))
        return traj.trajectory_id

    def get_trajectory(self, trajectory_id: str) -> Trajectory:
        p = self.path / "trajectories" / f"{_hex(trajectory_id)}.json"
        return Trajectory.model_validate_json(p.read_bytes())

    def iter_trajectories(self) -> Iterator[Trajectory]:
        """Yield stored trajectories in a stable (sorted-by-ID) order. Each one is re-validated."""
        tdir = self.path / "trajectories"
        if not tdir.exists():
            return
        for p in sorted(tdir.glob("*.json")):
            yield Trajectory.model_validate_json(p.read_bytes())

    # ---------------------------------------------------------------- blobs
    def put_blob(self, data: bytes) -> str:
        h = HASH_PREFIX + sha256_hex(data)
        _write_once(self.path / "blobs" / _hex(h), data)
        return h

    def get_blob(self, h: str) -> bytes:
        return (self.path / "blobs" / _hex(h)).read_bytes()

    # ---------------------------------------------------------------- evaluator outputs
    def put_eval(self, evaluator_id: str, trajectory_id: str, result: BaseModel) -> Path:
        if "/" in evaluator_id or evaluator_id.startswith("."):
            raise ValueError(f"invalid evaluator_id {evaluator_id!r}")
        p = self.path / "evals" / evaluator_id / f"{_hex(trajectory_id)}.json"
        _write_once(p, (canonical_json(result) + "\n").encode("utf-8"))
        return p

    def get_eval(self, evaluator_id: str, trajectory_id: str) -> dict[str, object] | None:
        p = self.path / "evals" / evaluator_id / f"{_hex(trajectory_id)}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def evaluator_ids(self) -> list[str]:
        edir = self.path / "evals"
        return sorted(d.name for d in edir.iterdir() if d.is_dir()) if edir.exists() else []

    def read_evals(self, evaluator_id: str) -> dict[str, dict[str, object]]:
        """Stored eval results for one evaluator: trajectory_id -> result dict (see ``passed_of``)."""
        edir = self.path / "evals" / evaluator_id
        out: dict[str, dict[str, object]] = {}
        for p in sorted(edir.glob("*.json")) if edir.exists() else []:
            out[HASH_PREFIX + p.stem] = json.loads(p.read_text(encoding="utf-8"))
        return out

    # ---------------------------------------------------------------- integrity
    def _files(self) -> list[Path]:
        return sorted(
            p
            for p in self.path.rglob("*")
            if p.is_file() and p.name != MANIFEST and not p.name.startswith(".tmp-")
        )

    def write_manifest(self) -> Path:
        manifest = {
            str(p.relative_to(self.path)): HASH_PREFIX + sha256_hex(p.read_bytes()) for p in self._files()
        }
        out = self.path / MANIFEST
        _atomic_write(out, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        return out

    def verify(self) -> list[str]:
        """Compare files with ``MANIFEST.json``. Returns problems (empty = intact)."""
        mpath = self.path / MANIFEST
        if not mpath.exists():
            return ["MANIFEST.json missing"]
        manifest: dict[str, str] = json.loads(mpath.read_text(encoding="utf-8"))
        problems: list[str] = []
        current = {str(p.relative_to(self.path)): p for p in self._files()}
        for rel, expected in manifest.items():
            p = current.get(rel)
            if p is None:
                problems.append(f"missing: {rel}")
            elif HASH_PREFIX + sha256_hex(p.read_bytes()) != expected:
                problems.append(f"modified: {rel}")
        problems.extend(f"unlisted: {rel}" for rel in current if rel not in manifest)
        return problems


def passed_of(result: dict[str, object]) -> bool | None:
    """The ``passed`` field of a stored eval result, typed."""
    v = result.get("passed")
    return v if isinstance(v, bool) else None


def metric_of(result: dict[str, object], key: str) -> object:
    m = result.get("metrics")
    return m.get(key) if isinstance(m, dict) else None
