"""Behavioural oracle used inside rewriting sessions (``bash oracle.sh``).

Copies the candidate ``repo/`` to an isolated evaluation directory, runs it on
the source's captured cases and prints conformance plus the disagreeing cases.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .conformance import compare, failing_cases, run_cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    cases = json.loads((args.oracle / "conf_cases.json").read_text())
    goldens = json.loads((args.oracle / "goldens.json").read_text())
    with tempfile.TemporaryDirectory(prefix="lb-eval-") as tmp:
        target = Path(tmp) / "repo"
        shutil.copytree(args.repo, target, ignore=shutil.ignore_patterns(".git", "node_modules", ".confbuild"))
        ran, got = run_cases(target, cases, args.timeout)
    result = compare(goldens, got) if ran else {"conformance": 0.0, "error": got}
    fails = failing_cases(cases, goldens, got)
    print(json.dumps({"conformance": result.get("strict_conformance", 0.0),
                      "n_failing": len(fails), "failing": fails}, indent=1))


if __name__ == "__main__":
    main()
