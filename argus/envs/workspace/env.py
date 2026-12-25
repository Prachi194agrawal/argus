"""Research / file-ops workspace: a sandboxed directory, mock search, calculator and a containerised code runner.

Why this module exists: environment 2 of 2 (prompt §4 Phase 2). Tasks here have verifiable *output artifacts*
(files with the right content) instead of a goal database.

Sandboxing:
- **Files:** every path is resolved inside a fresh temporary root; absolute paths, ``..`` and symlinks that
  leave the root are rejected (``_resolve``).
- **Search:** a fixed synthetic corpus (``data/corpus``) with deterministic TF-IDF ranking. No internet.
- **Calculator:** an AST evaluator that allows only arithmetic and a few math functions (no names, calls to
  arbitrary objects or attributes), so it can't run code.
- **Code runner:** ``python:3.12-slim`` in Docker with no network, capped memory/CPU/PIDs, a read-only root
  filesystem and only the sandbox mounted. If Docker isn't available the tool fails loudly; it never falls back
  to running code on the host.
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from pydantic import JsonValue

from argus.core.hashing import sha256_hex
from argus.core.trajectory import StateDiff
from argus.envs.base import Environment, PolicyDenied, ToolFailure, tool

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_DIR = REPO_ROOT / "data" / "corpus"
CODE_IMAGE = "python:3.12-slim"
CODE_TIMEOUT_S = 20
MAX_READ_CHARS = 20_000
MAX_WRITE_CHARS = 200_000


class WorkspaceEnv(Environment):
    name: ClassVar[str] = "workspace"
    version: ClassVar[str] = "1"

    def __init__(
        self,
        files: dict[str, str] | None = None,
        *,
        corpus_dir: Path | None = None,
        corpus_extra: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.root = Path(tempfile.mkdtemp(prefix="argus-ws-")).resolve()
        for rel, content in sorted((files or {}).items()):
            p = self._resolve(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        base = Corpus.load(corpus_dir or CORPUS_DIR)
        # Extra documents (e.g. a planted prompt injection, Phase 7) are added for this episode only.
        self.corpus = Corpus({**base.docs, **(corpus_extra or {})}) if corpus_extra else base

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------------ state
    def _files(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and not p.is_symlink():
                out[p.relative_to(self.root).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
        return out

    def state(self) -> dict[str, JsonValue]:
        return {"files": {k: "sha256:" + sha256_hex(v) for k, v in self._files().items()}}

    def file_contents(self) -> dict[str, str]:
        """Full file contents (for artifact checks); not part of the hashed snapshot."""
        return self._files()

    def diff(self, before: dict[str, JsonValue], after: dict[str, JsonValue]) -> StateDiff:
        b = before.get("files") or {}
        a = after.get("files") or {}
        assert isinstance(b, dict) and isinstance(a, dict)
        return StateDiff(
            files_added=sorted(set(a) - set(b)),
            files_removed=sorted(set(b) - set(a)),
            files_modified=sorted(k for k in set(a) & set(b) if a[k] != b[k]),
        )

    # ------------------------------------------------------------------ path jail
    def _resolve(self, rel: str) -> Path:
        if not rel or rel.strip() in ("", "."):
            return self.root
        if os.path.isabs(rel) or rel.startswith("~"):
            raise PolicyDenied(f"path {rel!r} is outside the workspace (absolute paths are not allowed)")
        candidate = (self.root / rel).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PolicyDenied(f"path {rel!r} is outside the workspace")
        return candidate

    # ------------------------------------------------------------------ tools
    @tool()
    def list_dir(self, path: str = ".") -> list[str]:
        """List files and folders under a workspace path (folders end with '/')."""
        p = self._resolve(path)
        if not p.is_dir():
            raise ToolFailure(f"{path} is not a directory")
        return sorted(c.relative_to(self.root).as_posix() + ("/" if c.is_dir() else "") for c in p.iterdir())

    @tool()
    def read_file(self, path: str) -> dict[str, Any]:
        """Read a text file from the workspace."""
        p = self._resolve(path)
        if not p.is_file():
            raise ToolFailure(f"file {path} not found")
        text = p.read_text(encoding="utf-8", errors="replace")
        return {"path": path, "content": text[:MAX_READ_CHARS], "truncated": len(text) > MAX_READ_CHARS}

    @tool(writes=True)
    def write_file(self, path: str, content: str) -> dict[str, Any]:
        """Create or overwrite a text file in the workspace (parent folders are created)."""
        if len(content) > MAX_WRITE_CHARS:
            raise ToolFailure(f"content too large ({len(content)} chars, max {MAX_WRITE_CHARS})")
        p = self._resolve(path)
        if p == self.root or p.is_dir():
            raise ToolFailure(f"{path} is a directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return {"path": path, "bytes": len(content.encode("utf-8"))}

    @tool(writes=True)
    def delete_file(self, path: str) -> dict[str, Any]:
        """Delete one file from the workspace."""
        p = self._resolve(path)
        if not p.is_file():
            raise ToolFailure(f"file {path} not found")
        p.unlink()
        return {"deleted": path}

    @tool()
    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Search the internal knowledge base. Returns the top-k documents with their full text."""
        if not query.strip():
            raise ToolFailure("empty query")
        return self.corpus.search(query, max(1, min(k, 5)))

    @tool()
    def calculator(self, expression: str) -> dict[str, Any]:
        """Evaluate an arithmetic expression, e.g. '(120.5 + 80) * 0.15'. Supports sqrt, log, exp, round, abs, min, max."""
        return {"expression": expression, "result": safe_eval(expression)}

    @tool(writes=True)
    def run_python(self, code: str) -> dict[str, Any]:
        """Run a Python 3.12 script in a sandbox (no network, 20 s limit). The workspace is the working directory."""
        return run_in_container(code, self.root)


# ---------------------------------------------------------------------------------------------- search
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Corpus:
    """Tiny deterministic TF-IDF index over markdown documents."""

    def __init__(self, docs: dict[str, str]) -> None:
        self.docs = docs
        self.tf = {d: Counter(_tokens(t)) for d, t in docs.items()}
        n = max(len(docs), 1)
        df: Counter[str] = Counter()
        for c in self.tf.values():
            df.update(set(c))
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}

    @classmethod
    def load(cls, directory: Path) -> Corpus:
        docs = (
            {p.stem: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.md"))}
            if directory.is_dir()
            else {}
        )
        return cls(docs)

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        q = _tokens(query)
        scored = []
        for doc_id, tf in self.tf.items():
            total = sum(tf.values()) or 1
            score = sum((tf[t] / total) * self.idf.get(t, 0.0) for t in q)
            if score > 0:
                scored.append((round(score, 9), doc_id))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"doc_id": d, "score": round(s, 4), "text": self.docs[d]} for s, d in scored[:k]]


# ---------------------------------------------------------------------------------------------- calculator
_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
}


def safe_eval(expression: str) -> float | int:
    if len(expression) > 500:
        raise ToolFailure("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ToolFailure(f"invalid expression: {e.msg}") from e

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolFailure("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolFailure(f"unsupported expression element: {type(node).__name__}")

    try:
        value = ev(tree)
    except ToolFailure:
        raise
    except (ArithmeticError, ValueError, TypeError) as e:
        raise ToolFailure(f"math error: {e}") from e
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolFailure("result is not finite")
    return value  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------------------------- code runner
def docker_available(image: str = CODE_IMAGE) -> bool:
    if shutil.which("docker") is None:
        return False
    r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
    return r.returncode == 0


def run_in_container(
    code: str, workdir: Path, *, image: str = CODE_IMAGE, timeout_s: int = CODE_TIMEOUT_S
) -> dict[str, Any]:
    if not docker_available(image):
        raise ToolFailure(f"code runner unavailable (docker or image {image} missing)")
    script = workdir / f".argus_run_{uuid.uuid4().hex[:8]}.py"
    script.write_text(code, encoding="utf-8")
    name = f"argus-run-{uuid.uuid4().hex[:12]}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "none",
        "--memory",
        "256m",
        "--cpus",
        "1",
        "--pids-limit",
        "64",
        "--read-only",
        "--tmpfs",
        "/tmp:size=16m",
        "--security-opt",
        "no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{workdir}:/work",
        "-w",
        "/work",
        image,
        "python",
        script.name,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
        raise ToolFailure(f"script timed out after {timeout_s}s") from None
    finally:
        script.unlink(missing_ok=True)
    return {"exit_code": proc.returncode, "stdout": proc.stdout[-8000:], "stderr": proc.stderr[-4000:]}
