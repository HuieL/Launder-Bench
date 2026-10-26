"""Evaluate detectors on Launder-Pair and Launder-Attr under one protocol (Sec. 3).

Every detector receives the same frozen queries, candidate sets and reference
neighbourhoods. A pair is decided positive when its score exceeds the source's
band beta_d(s) = max_{N in N_s} d(R_s, N); calibrated attribution requires the
true source to be the (tie-aware) top candidate *and* to clear that band.
Unavailable inputs are recorded with their reason and excluded, never scored 0.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ..config import Config
from ..detectors import DETECTORS
from ..detectors.base import RepoStore, Unavailable
from ..repo_io import Layout
from . import metrics


def load_tasks(layout: Layout, tier: str = "release") -> tuple[list[dict], list[dict], dict[str, Path]]:
    base = layout.tasks if tier == "release" else layout.tasks / "control"
    pair = json.loads((base / "pair.json").read_text())["instances"]
    attr = json.loads((base / "attribution.json").read_text())["instances"]
    artifacts = {k: layout.root / v for k, v in json.loads((layout.tasks / "artifacts.json").read_text()).items()}
    return pair, attr, artifacts


class _Scorer:
    def __init__(self, detector):
        self.det = detector
        self.cache: dict[tuple[str, str], float | str] = {}

    def __call__(self, a: str, b: str) -> float | str:
        """Score, or the disposition string when the input is unavailable."""
        if (a, b) not in self.cache:
            if not self.det.applicable(a, b):
                self.cache[(a, b)] = "unsupported language"
            else:
                try:
                    self.cache[(a, b)] = float(self.det.similarity(a, b))
                except Unavailable as exc:
                    self.cache[(a, b)] = str(exc) or "unavailable"
        return self.cache[(a, b)]


def _band(score, source: str, negatives: list[str]) -> float | str:
    values = [score(source, n) for n in negatives]
    bad = [v for v in values if isinstance(v, str)]
    if bad or not values:
        return f"band unavailable: {bad[0] if bad else 'no reference neighbourhood'}"
    return metrics.reference_band(values)


def evaluate_detector(name: str, cfg: Config, pair: list[dict], attr: list[dict], store: RepoStore) -> dict:
    det = DETECTORS[name](store, cfg)
    pool = sorted({i["source"] for i in pair + attr}
                  | {n for i in pair + attr for n in i["negatives"]}
                  | {c for i in attr for c in i["candidates"]}
                  | {u for i in pair for u in i.get("unrelated", [])})
    det.prepare(pool)
    score = _Scorer(det)

    pair_rows, dispositions = [], {}
    for inst in pair:
        q, s = inst["artifact"], inst["source"]
        band = _band(score, s, inst["negatives"])
        relations = ([("source-rewrite", s, 1)]
                     + [("rewrite-rewrite", c, 1) for c in inst.get("co_rewrites", [])]
                     + [("rewrite-independent", n, 0) for n in inst["negatives"]]
                     + [("rewrite-unrelated", u, 0) for u in inst.get("unrelated", [])])
        scored = [(rel, c, y, score(q, c)) for rel, c, y in relations]
        failed = [v for *_, v in scored if isinstance(v, str)]
        if isinstance(band, str) or isinstance(scored[0][3], str):
            dispositions[inst["id"]] = band if isinstance(band, str) else scored[0][3]
            continue
        pair_rows.append({"id": inst["id"], "axis": inst["axis"], "recipe": inst["recipe"], "band": band,
                          "pairs": [{"relation": rel, "candidate": c, "label": y, "score": v}
                                    for rel, c, y, v in scored if not isinstance(v, str)],
                          "unavailable_pairs": len(failed)})

    attr_rows = []
    for inst in attr:
        band = _band(score, inst["source"], inst["negatives"])
        values = [score(inst["artifact"], c) for c in inst["candidates"]]
        bad = [v for v in values if isinstance(v, str)]
        if isinstance(band, str) or bad:
            dispositions[inst["id"]] = band if isinstance(band, str) else bad[0]
            continue
        row = metrics.attribution_credit(inst["candidates"], values, inst["source"], band,
                                         int(cfg["tasks"]["attribution_candidates"]))
        row.update(id=inst["id"], axis=inst["axis"],
                   source_absent=metrics.source_absent_decision(inst["candidates"], values, inst["source"], band))
        attr_rows.append(row)

    def pairwise_summary(rows: list[dict], negatives: tuple[str, ...]) -> dict:
        pos, neg, pb, nb = [], [], [], []
        for r in rows:
            for p in r["pairs"]:
                if p["relation"] == "source-rewrite":
                    pos.append(p["score"]); pb.append(r["band"])
                elif p["relation"] in negatives:
                    neg.append(p["score"]); nb.append(r["band"])
        return metrics.summarize_pairwise(pos, neg, pb, nb)

    def block(prows: list[dict], arows: list[dict]) -> dict:
        return {"pairwise": pairwise_summary(prows, ("rewrite-independent",)),
                "pairwise_with_unrelated": pairwise_summary(prows, ("rewrite-independent", "rewrite-unrelated")),
                "attribution": metrics.summarize_attribution(arows),
                "source_absent_false_attribution_rate":
                    (sum(r["source_absent"]["false_attribution"] for r in arows) / len(arows)) if arows else None}

    by_axis_p, by_axis_a = defaultdict(list), defaultdict(list)
    for r in pair_rows:
        by_axis_p[r["axis"]].append(r)
    for r in attr_rows:
        by_axis_a[r["axis"]].append(r)
    axes = sorted(set(by_axis_p) | set(by_axis_a))
    return {"detector": name, "family": det.family,
            "overall": block(pair_rows, attr_rows),
            "per_axis": {ax: block(by_axis_p[ax], by_axis_a[ax]) for ax in axes},
            "n_requested": {"pair": len(pair), "attribution": len(attr)},
            "dispositions": dispositions,
            "per_instance": {"pair": pair_rows, "attribution": attr_rows}}


def run(cfg: Config, detectors: list[str] | None = None, tier: str = "release") -> dict:
    layout = Layout(cfg)
    pair, attr, artifacts = load_tasks(layout, tier)
    store = RepoStore(layout, artifacts)
    names = detectors or [d for group in cfg["evaluate"]["detectors"].values() for d in group]
    results = layout.results if tier == "release" else layout.results / "control"
    results.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in names:
        result = evaluate_detector(name, cfg, pair, attr, store)
        (results / f"{name}.json").write_text(json.dumps(result, indent=1))
        summary[name] = result["overall"]
        o = result["overall"]
        print(f"{name:14s} AUROC={o['pairwise']['auroc']:.3f} F1={o['pairwise']['best_f1']:.3f} "
              f"calTPR={o['pairwise']['calibrated_tpr']:.3f} calFPR={o['pairwise']['calibrated_fpr']:.3f} | "
              f"Rank@1={o['attribution'].get('rank1', float('nan')):.3f} "
              f"calAttr={o['attribution'].get('calibrated_attribution', float('nan')):.3f}", flush=True)
    (results / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
