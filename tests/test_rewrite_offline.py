"""Algorithm 1 wiring with a scripted stand-in for the coding agent (no model calls)."""
import json
import shutil

from launderbench.config import load_config
from launderbench.repo_io import Layout, Source
from launderbench.rewrite.oracle import build_oracle
from launderbench.rewrite.pipeline import Rewriter

HARNESS = """import json, sys
from {module} import {func}
out = []
for c in json.load(sys.stdin):
    v = c["args"]["x"]
    out.append({{"op": c["op"], "ok": True, "out": {func}(v)}} if v >= 0 else {{"op": c["op"], "ok": False, "err": "invalid_input"}})
print(json.dumps(out))
"""
CASES = [{"op": "scale", "args": {"x": v}} for v in (*range(14), -1)]


class ScriptedAgent:
    model = "scripted"

    def __init__(self):
        self.prompts = []

    def run(self, prompt, workdir, log, *, autonomous=False):
        self.prompts.append(prompt.splitlines()[0])
        workdir.mkdir(parents=True, exist_ok=True)
        if prompt.startswith("You are building a LANGUAGE-AGNOSTIC"):
            (workdir / "repo" / "conf_cli.py").write_text(HARNESS.format(module="widgetlib", func="widget_scale"))
            (workdir / "repo" / "conf_cases.json").write_text(json.dumps(CASES))
        elif prompt.startswith("Decompose"):
            assert (workdir / "project").is_dir()
            (workdir / "units.json").write_text(json.dumps([
                {"name": "core", "layer": 1, "responsibility": "scale", "behavior": "x*3", "interface": "triple(x)",
                 "data_strings": ["widget"], "depends_on": []}]))
        elif prompt.startswith("Implement one module"):
            assert not any(workdir.iterdir()), "unit sessions start in an empty directory"
            (workdir / "core.py").write_text("def triple(x):\n    return x * 3\n")
        elif prompt.startswith("The units in units/"):
            shutil.copy(workdir / "units" / "core" / "core.py", workdir / "repo" / "core.py")
            (workdir / "repo" / "conf_cli.py").write_text(HARNESS.format(module="core", func="triple"))
            (workdir / "repo" / "notes.md").write_text("adapted from widget_scale conventions\n")
        elif "leaks.json" in prompt:
            notes = workdir / "repo" / "notes.md"
            notes.write_text(notes.read_text().replace("widget_scale", "my own"))


def test_rewrite_pipeline(tmp_path):
    data = tmp_path / "data"
    src = data / "sources" / "widgetlib"
    src.mkdir(parents=True)
    (src / "widgetlib.py").write_text("def widget_scale(widgetlib_value):\n    return widgetlib_value * 3\n" * 40)
    cfg = load_config(overrides=[f"paths.data_root={data}", "rewrite.cycles=2"])
    layout, agent = Layout(cfg), ScriptedAgent()
    source = Source("widgetlib", "python", "https://example.org/widgetlib", "abc", "2024-01-01", True)

    status = build_oracle(cfg, source, agent, layout)
    assert status["ok"] and status["n_successful"] == 14

    rewriter = Rewriter(cfg, agent, layout)
    rec = rewriter.rewrite(source, "python", "external_vocabulary", references=set())
    assert rec["composed"] and rec["attempts"][0]["completed_cycle"] == 2
    assert rec["verification"]["strict_conformance"] == 1.0

    crit = rewriter.rewrite(source, "python", "critic", references=set())
    assert crit["critic"]["rounds"][0]["accepted"]
    assert "widget_scale" not in (layout.rewrite("widgetlib", "py-to-py", "critic") / "repo" / "notes.md").read_text()
    assert agent.prompts.count(agent.prompts[1]) == 2          # two decompose sessions, one per cycle
