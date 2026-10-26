"""Release gates applied to every rewrite (App. A, A.3).

A rewrite is accepted only if the source harness yields at least five
successful cases, the rewrite reproduces at least half of the successful
golden outputs exactly with overall conformance >= 0.5, its conformance
adapter stays thin (<= half of the artifact's tokens), and its size is judged
against min(original tokens, 11,000).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..config import Config
from ..repo_io import HARNESS_FILES, count_tokens, iter_files, read_artifact, read_repository
from .conformance import compare, run_cases


def harness_fraction(repo: Path) -> float:
    files = iter_files(repo)
    total = count_tokens(files)
    harness = count_tokens({k: v for k, v in files.items() if Path(k).name in HARNESS_FILES - {"conf_cases.json"}})
    return harness / total if total else 1.0


def watermark_hits(repo: Path, signatures: list[str]) -> list[str]:
    pattern = re.compile("|".join(re.escape(s) for s in signatures), re.IGNORECASE)
    return sorted({path for path, text in read_artifact(repo).items() if pattern.search(text)})


def evaluate_artifact(cfg: Config, artifact: Path, source_repo: Path, oracle_dir: Path) -> dict:
    v = cfg["verify"]
    cases = json.loads((oracle_dir / "conf_cases.json").read_text())
    goldens = json.loads((oracle_dir / "goldens.json").read_text())
    ran, got = run_cases(artifact, cases, int(v["harness_timeout_s"]))
    conf = compare(goldens, got) if ran else {"n_cases": len(goldens), "conformance": 0.0,
                                               "strict_conformance": 0.0, "exact_positive": None,
                                               "n_successful_goldens": sum(1 for g in goldens if g.get("ok"))}
    tokens, tokens_orig = count_tokens(read_artifact(artifact)), count_tokens(read_repository(source_repo))
    size_ratio = tokens / min(tokens_orig, int(v["size_reference_tokens"])) if tokens_orig else 0.0
    record = {**conf, "ran": ran, "error": None if ran else got,
              "tokens": tokens, "tokens_original": tokens_orig, "size_ratio_capped": size_ratio,
              "harness_fraction": harness_fraction(artifact),
              "watermark_hits": watermark_hits(artifact, v["watermark_signatures"])}
    record["gates"] = {
        "oracle_cases": conf["n_successful_goldens"] >= int(v["min_successful_goldens"]),
        "exact_positive": (conf["exact_positive"] or 0.0) >= float(v["min_exact_positive"]),
        "conformance": conf["conformance"] >= float(v["min_conformance"]),
        "thin_adapter": record["harness_fraction"] <= float(v["max_harness_fraction"]),
        "size": size_ratio >= float(v["min_size_ratio"]),
    }
    record["oracle_passed"] = ran and all(record["gates"][g] for g in ("oracle_cases", "exact_positive", "conformance"))
    record["verified"] = record["oracle_passed"] and record["gates"]["thin_adapter"] and record["gates"]["size"]
    return record
