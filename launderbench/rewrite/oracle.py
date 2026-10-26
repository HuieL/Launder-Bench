"""Behavioural oracle: a conformance harness for the ORIGINAL repository and its golden trace.

A coding-agent session writes the harness and case list against a working copy
of the source; running the harness on the untouched source captures the golden
input-output trace that every rewrite of that source is later checked against.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..agent.codex import CodexAgent
from ..config import Config
from ..repo_io import Layout, Source
from ..verify.conformance import run_cases
from .languages import LANGUAGES

PROMPTS = Path(__file__).parent / "prompts"


def copy_repo(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git"), symlinks=True)


def build_oracle(cfg: Config, source: Source, agent: CodexAgent, layout: Layout, force: bool = False) -> dict:
    out = layout.oracle(source.source_id)
    status_file = out / "status.json"
    if status_file.is_file() and not force:
        return json.loads(status_file.read_text())
    lang = LANGUAGES[source.language]
    v = cfg["verify"]
    work = out / "work"
    copy_repo(layout.source(source.source_id), work / "repo")
    prompt = (PROMPTS / "oracle.md").read_text().format(
        entry_point=lang.entry_point, run_command=lang.run_command,
        min_cases=v["min_oracle_cases"], min_successful=v["min_successful_goldens"])
    agent.run(prompt, work, out / "logs" / "oracle.log", autonomous=True)

    harness, cases_f = work / "repo" / lang.entry_point, work / "repo" / "conf_cases.json"
    status: dict = {"source": source.source_id, "entry_point": lang.entry_point}
    if not (harness.is_file() and cases_f.is_file()):
        status.update(ok=False, error="agent did not write the harness and case list")
    else:
        cases = json.loads(cases_f.read_text())
        ran, goldens = run_cases(work / "repo", cases, int(v["harness_timeout_s"]))
        n_ok = sum(1 for g in goldens if isinstance(g, dict) and g.get("ok")) if ran else 0
        status.update(ok=ran and len(cases) >= int(v["min_oracle_cases"]) and n_ok >= int(v["min_successful_goldens"]),
                      n_cases=len(cases), n_successful=n_ok, error=None if ran else goldens)
        if ran:
            shutil.copy(harness, out / lang.entry_point)
            (out / "conf_cases.json").write_text(json.dumps(cases, indent=1))
            (out / "goldens.json").write_text(json.dumps(goldens, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    status_file.write_text(json.dumps(status, indent=1))
    return status
