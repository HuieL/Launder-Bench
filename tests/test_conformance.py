import json

from launderbench.verify.conformance import compare, run_cases

HARNESS = """import json, sys
cases = json.load(sys.stdin)
out = []
for c in cases:
    a = c["args"]["x"]
    out.append({"op": c["op"], "ok": True, "out": a * 2} if a >= 0 else {"op": c["op"], "ok": False, "err": "invalid_input"})
print(json.dumps(out))
"""


def test_run_and_compare(tmp_path):
    (tmp_path / "conf_cli.py").write_text(HARNESS)
    cases = [{"op": "double", "args": {"x": v}} for v in (1, 2, -1)]
    ok, got = run_cases(tmp_path, cases)
    assert ok
    goldens = json.loads(json.dumps(got))
    assert compare(goldens, got)["strict_conformance"] == 1.0
    goldens[0]["out"] = 99
    result = compare(goldens, got)
    assert result["exact_positive"] == 0.5 and result["n_successful_goldens"] == 2


def test_missing_entry_point(tmp_path):
    ok, err = run_cases(tmp_path, [])
    assert not ok and "entry point" in err
