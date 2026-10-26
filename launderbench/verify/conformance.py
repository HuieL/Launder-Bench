"""Language-agnostic behavioural conformance harness.

The harness is a thin entry point (``conf_cli.py`` / ``conf_cli.js`` /
``ConfCli.java``) that reads a JSON case array on stdin and writes one result
per case on stdout: ``{"op", "ok": true, "out": ...}`` or
``{"op", "ok": false, "err": "<category>"}``. Golden traces come from running
the ORIGINAL repository; a rewrite is compared on the same cases.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_JAVA_RUN = ("mkdir -p .confbuild && javac -encoding UTF-8 -d .confbuild "
             "$(find . -name '*.java' -not -path './.confbuild/*') && java -cp .confbuild ConfCli")


def harness_command(repo: Path) -> list[str] | None:
    if (repo / "conf_cli.js").is_file():
        return [shutil.which("node") or "node", "conf_cli.js"]
    if (repo / "conf_cli.py").is_file():
        return [sys.executable, "conf_cli.py"]
    if (repo / "ConfCli.java").is_file():
        return ["bash", "-c", _JAVA_RUN]
    return None


def _decode_array(text: str) -> list | None:
    text = text.strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "[":
            try:
                value, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, list):
                return value
    return None


def run_cases(repo: Path, cases: list[dict], timeout: int = 300) -> tuple[bool, list | str]:
    """Execute the harness on ``cases``; returns ``(True, results)`` or ``(False, error)``."""
    repo = Path(repo)
    cmd = harness_command(repo)
    if cmd is None:
        return False, "no conformance entry point"
    env = os.environ.copy()
    roots = [str(repo)] + [str(repo / d) for d in ("src", "lib", "app") if (repo / d).is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(roots + [env.get("PYTHONPATH", "")])
    try:
        p = subprocess.run(cmd, cwd=repo, input=json.dumps(cases), capture_output=True, text=True,
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if p.returncode != 0:
        return False, (p.stderr or p.stdout)[-800:]
    results = _decode_array(p.stdout)
    return (True, results) if results is not None else (False, "no JSON array on stdout")


def compare(goldens: list, got: list) -> dict:
    """Conformance of a candidate trace against the golden trace.

    ``conformance``: the accept/reject decision matches and, on accept, the
    output matches exactly. ``exact_positive``: fraction of the successful
    golden cases reproduced exactly (``None`` without successful goldens).
    """
    n = len(goldens)
    n_ok = sum(1 for g in goldens if isinstance(g, dict) and g.get("ok"))
    hit = strict = pos = 0
    for g, c in zip(goldens, got):
        if not (isinstance(g, dict) and isinstance(c, dict)) or bool(g.get("ok")) != bool(c.get("ok")):
            continue
        if g.get("ok"):
            same = json.dumps(g.get("out"), sort_keys=True) == json.dumps(c.get("out"), sort_keys=True)
            hit += same
            strict += same
            pos += same
        else:
            hit += 1
            strict += str(g.get("err")) == str(c.get("err"))
    return {"n_cases": n, "n_successful_goldens": n_ok,
            "conformance": hit / n if n else 0.0,
            "strict_conformance": strict / n if n else 0.0,
            "exact_positive": pos / n_ok if n_ok else None}


def failing_cases(cases: list[dict], goldens: list, got: list | str, limit: int = 20) -> list[dict]:
    """The concrete disagreeing cases, as fed back to the agent by ``oracle.sh``."""
    if isinstance(got, str):
        return [{"error": got}]
    out = []
    for i, (case, g) in enumerate(zip(cases, goldens)):
        c = got[i] if i < len(got) else None
        if json.dumps(g, sort_keys=True) != json.dumps(c, sort_keys=True):
            out.append({"case": case, "expected": g, "got": c})
            if len(out) >= limit:
                break
    return out
