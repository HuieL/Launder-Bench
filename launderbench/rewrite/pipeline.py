"""Agentic repository transformation (Algorithm 1).

Every stage is a separate headless coding-agent session with no shared context:

1. decompose  reads the current project and writes ``units.json`` (3-8 bottom-up units);
2. the project is hidden; each unit is implemented by a fresh session in an
   empty directory that sees only its own entry and its dependencies' interfaces;
3. compose    assembles the units into ``repo/`` and iterates against the
   behavioural oracle (``bash oracle.sh``) until every golden case passes.

The composed repository is the input of the next cycle, so the decomposition is
re-derived rather than inherited. The critic recipe then feeds the surviving
source-chosen tokens back for bounded rounds, each accepted only if
conformance stays 1.0; JavaScript targets that come out undersized get bounded
size-repair sessions.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

from ..agent.codex import CodexAgent
from ..config import ROOT, Config
from ..repo_io import Layout, Source, count_tokens, read_artifact, read_repository
from ..verify.conformance import compare, run_cases
from ..verify.gates import evaluate_artifact
from . import vocabulary
from .languages import LANGUAGES, axis_name
from .oracle import copy_repo

PROMPTS = Path(__file__).parent / "prompts"
_BUILD_OUTPUTS = shutil.ignore_patterns("__pycache__", "node_modules", ".confbuild", "*.class")


def _prompt(template: str, **fields) -> str:
    return (PROMPTS / f"{template}.md").read_text().format(**fields)


def _write_oracle_script(workdir: Path, oracle_dir: Path, timeout: int) -> None:
    (workdir / "oracle.sh").write_text(
        "#!/usr/bin/env bash\n"
        'cd "$(dirname "$0")"\n'
        f'PYTHONPATH="{ROOT}${{PYTHONPATH:+:$PYTHONPATH}}" "{sys.executable}" -m launderbench.verify.oracle_cli '
        f'--repo repo --oracle "{oracle_dir}" --timeout {timeout}\n')


class Rewriter:
    def __init__(self, cfg: Config, agent: CodexAgent, layout: Layout):
        self.cfg, self.agent, self.layout = cfg, agent, layout
        self.rw, self.v = cfg["rewrite"], cfg["verify"]

    # -- helpers ------------------------------------------------------------

    def _conformance(self, repo: Path, oracle_dir: Path) -> float:
        cases = json.loads((oracle_dir / "conf_cases.json").read_text())
        goldens = json.loads((oracle_dir / "goldens.json").read_text())
        ran, got = run_cases(repo, cases, int(self.v["harness_timeout_s"]))
        return compare(goldens, got)["strict_conformance"] if ran else 0.0

    def _load_units(self, path: Path) -> list[dict] | None:
        """The unit manifest, or ``None`` when it is missing or malformed."""
        try:
            units = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(units, list) or not 1 <= len(units) <= int(self.rw["units"]["max"]):
            return None
        names = [re.sub(r"[^a-z0-9_]", "_", str(u.get("name", "")).lower()) for u in units if isinstance(u, dict)]
        if len(names) != len(units) or not all(names) or len(set(names)) != len(names):
            return None
        renamed = dict(zip((u["name"] for u in units), names))
        for unit, name in zip(units, names):
            unit["name"] = name
            unit["depends_on"] = [renamed.get(d, d) for d in unit.get("depends_on", [])]
        return units

    # -- one cycle ------------------------------------------------------------

    def _cycle(self, cycle_dir: Path, project: Path, source_lang: str, target_lang: str,
               oracle_dir: Path, references: set[str] | None) -> Path | None:
        """Decompose -> hide -> isolated unit rewrites -> compose. Returns the composed repo."""
        if cycle_dir.exists():
            shutil.rmtree(cycle_dir)
        cycle_dir.mkdir(parents=True)
        copy_repo(project, cycle_dir / "project")
        logs = cycle_dir / "logs"
        self.agent.run(_prompt("decompose", source_language=LANGUAGES[source_lang].display, target="project",
                               min_units=self.rw["units"]["min"], max_units=self.rw["units"]["max"]),
                       cycle_dir, logs / "decompose.log")
        units = self._load_units(cycle_dir / "units.json")
        shutil.rmtree(cycle_dir / "project")                       # hide the source implementation
        if not units:
            return None
        if references is not None:                                 # external-vocabulary recipe
            for unit in units:
                unit["data_strings"] = [s for s in unit.get("data_strings", [])
                                        if vocabulary.is_external(str(s), references)]

        lang = LANGUAGES[target_lang]
        interfaces = {u["name"]: u.get("interface", "") for u in units}
        unit_root = cycle_dir / "unit_sessions"
        for unit in units:
            deps = {d: interfaces[d] for d in unit.get("depends_on", []) if d in interfaces}
            name = unit["name"]
            prompt = _prompt("unit", target_language=lang.display, name=name,
                             responsibility=unit.get("responsibility", ""), behavior=unit.get("behavior", ""),
                             interface=unit.get("interface", ""),
                             data_strings=json.dumps(unit.get("data_strings", [])),
                             module_form=lang.module_form.format(name=name, Name=name[:1].upper() + name[1:]),
                             dep_interfaces=json.dumps(deps) if deps else "(none)")
            self.agent.run(prompt, unit_root / name, logs / f"unit_{name}.log")

        compose_dir = cycle_dir / "compose"
        (compose_dir / "units").mkdir(parents=True)
        (compose_dir / "repo").mkdir()
        for unit in units:
            src = unit_root / unit["name"]
            if src.is_dir():
                shutil.copytree(src, compose_dir / "units" / unit["name"])
        _write_oracle_script(compose_dir, oracle_dir, int(self.v["harness_timeout_s"]))
        self.agent.run(_prompt("compose", target_language=lang.display, entry_point=lang.entry_point,
                               run_command=lang.run_command), compose_dir, logs / "compose.log", autonomous=True)
        (cycle_dir / "units.json").write_text(json.dumps(units, indent=1))
        repo = compose_dir / "repo"
        return repo if self._conformance(repo, oracle_dir) >= 1.0 else None

    # -- post-processing stages -------------------------------------------------

    def _critic(self, work: Path, source: Source, oracle_dir: Path, references: set[str]) -> dict:
        chosen = vocabulary.source_chosen_tokens(read_repository(self.layout.source(source.source_id)), references)
        spec = self.rw["recipes"]["critic"]
        history = []
        for rnd in range(int(spec["rounds"])):
            leaks = vocabulary.surviving_tokens(read_artifact(work / "repo"), chosen)
            if not leaks:
                break
            accepted = False
            for attempt in range(int(spec["attempts_per_round"])):
                stage = work / f"critic_{rnd + 1}_{attempt + 1}"
                if stage.exists():
                    shutil.rmtree(stage)
                stage.mkdir(parents=True)
                shutil.copytree(work / "repo", stage / "repo")
                (stage / "leaks.json").write_text(json.dumps(leaks, indent=1))
                _write_oracle_script(stage, oracle_dir, int(self.v["harness_timeout_s"]))
                self.agent.run(_prompt("critic"), stage, stage / "critic.log", autonomous=True)
                if self._conformance(stage / "repo", oracle_dir) >= 1.0:
                    shutil.rmtree(work / "repo")
                    shutil.copytree(stage / "repo", work / "repo")
                    accepted = True
                    break
            history.append({"round": rnd + 1, "leaks": len(leaks), "accepted": accepted})
            if not accepted:
                break
        return {"rounds": history,
                "remaining_leaks": len(vocabulary.surviving_tokens(read_artifact(work / "repo"), chosen))}

    def _size_repair(self, work: Path, source: Source, oracle_dir: Path) -> list[dict]:
        spec = self.rw["size_repair"]
        reference = min(count_tokens(read_repository(self.layout.source(source.source_id))),
                        int(self.v["size_reference_tokens"]))
        history = []
        for attempt in range(int(spec["attempts"])):
            tokens = count_tokens(read_artifact(work / "repo"))
            if not reference or tokens / reference >= float(spec["below_ratio"]):
                break
            stage = work / f"size_repair_{attempt + 1}"
            if stage.exists():
                shutil.rmtree(stage)
            stage.mkdir(parents=True)
            shutil.copytree(work / "repo", stage / "repo")
            shutil.copy(work / "units.json", stage / "units.json")
            _write_oracle_script(stage, oracle_dir, int(self.v["harness_timeout_s"]))
            self.agent.run(_prompt("size_repair", tokens=tokens, reference=reference), stage,
                           stage / "size_repair.log", autonomous=True)
            ok = self._conformance(stage / "repo", oracle_dir) >= 1.0
            if ok:
                shutil.rmtree(work / "repo")
                shutil.copytree(stage / "repo", work / "repo")
            history.append({"attempt": attempt + 1, "tokens_before": tokens, "accepted": ok})
        return history

    # -- entry point ------------------------------------------------------------

    def rewrite(self, source: Source, target_lang: str, recipe: str,
                references: set[str], force: bool = False) -> dict:
        axis = axis_name(source.language, target_lang)
        work = self.layout.rewrite(source.source_id, axis.replace("->", "-to-"), recipe)
        record_f = work / "record.json"
        if record_f.is_file() and not force:
            return json.loads(record_f.read_text())
        oracle_dir = self.layout.oracle(source.source_id)
        spec = self.rw["recipes"][recipe]
        work.mkdir(parents=True, exist_ok=True)
        record: dict = {"source": source.source_id, "axis": axis, "recipe": recipe,
                        "model": self.agent.model, "attempts": []}

        if recipe == "critic":
            base = self.layout.rewrite(source.source_id, axis.replace("->", "-to-"), spec["base"])
            base_record = json.loads((base / "record.json").read_text()) if (base / "record.json").is_file() else {}
            if not base_record.get("composed"):
                record.update(composed=False, error=f"{spec['base']} rewrite unavailable")
            else:
                if (work / "repo").exists():
                    shutil.rmtree(work / "repo")
                shutil.copytree(base / "repo", work / "repo")
                shutil.copy(base / "units.json", work / "units.json")
                record["critic"] = self._critic(work, source, oracle_dir, references)
                record["composed"] = True
        else:
            restrict = references if spec["data_strings"] == "external" else None
            record["composed"] = False
            for attempt in range(int(spec["attempts"])):
                project = self.layout.source(source.source_id)
                for cycle in range(1, int(self.rw["cycles"]) + 1):
                    repo = self._cycle(work / f"attempt{attempt + 1}" / f"cycle{cycle}", project,
                                       source.language if cycle == 1 else target_lang, target_lang,
                                       oracle_dir, restrict)
                    if repo is None:
                        break
                    project = repo
                record["attempts"].append({"attempt": attempt + 1, "completed_cycle": cycle if repo else cycle - 1})
                if repo is not None:
                    if (work / "repo").exists():
                        shutil.rmtree(work / "repo")
                    shutil.copytree(repo, work / "repo", ignore=_BUILD_OUTPUTS)
                    shutil.copy(repo.parents[1] / "units.json", work / "units.json")
                    record["composed"] = True
                    break

        if record["composed"] and target_lang in self.rw["size_repair"]["targets"]:
            record["size_repair"] = self._size_repair(work, source, oracle_dir)
        if record["composed"]:
            record["verification"] = evaluate_artifact(self.cfg, work / "repo",
                                                       self.layout.source(source.source_id), oracle_dir)
        record_f.write_text(json.dumps(record, indent=1))
        return record
