"""Fail if line+branch coverage of given package directories is below a threshold.

Why this script exists: the Phase 1 gate requires >= 85% coverage on ``argus/core`` and
``argus/gateway`` specifically, but ``pytest --cov-fail-under`` only checks the overall total.
This reads ``coverage.json`` (``--cov-report=json``) and checks each directory separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("coverage_json", type=Path)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--min", type=float, default=85.0)
    args = ap.parse_args()

    files = json.loads(args.coverage_json.read_text(encoding="utf-8"))["files"]
    failed = False
    for d in args.dirs:
        prefix = d.rstrip("/") + "/"
        covered = total = 0
        for path, info in files.items():
            if path.startswith(prefix):
                s = info["summary"]
                covered += s["covered_lines"] + s.get("covered_branches", 0)
                total += s["num_statements"] + s.get("num_branches", 0)
        pct = 100.0 * covered / total if total else 0.0
        ok = pct >= args.min
        failed |= not ok
        print(f"{'OK  ' if ok else 'FAIL'} {d}: {pct:.1f}% (min {args.min:.0f}%)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
