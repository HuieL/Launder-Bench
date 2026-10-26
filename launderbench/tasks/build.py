"""Deterministic construction of Launder-Pair and Launder-Attr (Sec. 2.2, App. A.4).

The release is the full verified set: no detector-informed or difficulty-based
selection. Labels follow provenance paths, not similarity:

* source-rewrite      (R, R')     positive, direct derivation
* rewrite-rewrite     (R'1, R'2)  positive, shared source
* rewrite-independent (R', I)     negative, measured same-domain reference
* rewrite-unrelated   (R', N)     negative, different purpose and provenance

Each source contributes ``pair_per_source`` queries. Every source with a full
reference neighbourhood anchors one attribution query over 20 fixed candidates:
the true source exactly once, its references as hard alternatives, and
language-matched random sources as distractors, in a fixed order.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from ..config import Config
from ..repo_io import Layout, load_neighbors, load_sources


def _verified_artifacts(layout: Layout) -> dict[str, list[dict]]:
    """Verified rewrites per source, from the rewrite records."""
    by_source: dict[str, list[dict]] = defaultdict(list)
    for record_f in sorted(layout.root.glob("rewrites/*/*/*/record.json")):
        rec = json.loads(record_f.read_text())
        if rec.get("composed") and rec.get("verification", {}).get("verified"):
            rel = (record_f.parent / "repo").relative_to(layout.root)
            by_source[rec["source"]].append({"key": f"{rec['source']}/{rec['axis']}/{rec['recipe']}",
                                             "path": str(rel), "axis": rec["axis"], "recipe": rec["recipe"]})
    return by_source


def _balanced(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Up to ``k`` artifacts, round-robin over axes so every axis is represented."""
    by_axis: dict[str, list[dict]] = defaultdict(list)
    for item in sorted(items, key=lambda x: x["key"]):
        by_axis[item["axis"]].append(item)
    for group in by_axis.values():
        rng.shuffle(group)
    chosen, axes = [], sorted(by_axis)
    while len(chosen) < k and any(by_axis.values()):
        for ax in axes:
            if by_axis[ax] and len(chosen) < k:
                chosen.append(by_axis[ax].pop())
    return chosen


def build(cfg: Config) -> dict:
    t = cfg["tasks"]
    layout = Layout(cfg)
    rng = random.Random(int(t["seed"]))
    sources = {s.source_id: s for s in load_sources(cfg)}
    neighbors = {k: [n.neighbor_id for n in v] for k, v in load_neighbors(cfg).items()}
    verified = _verified_artifacts(layout)
    by_lang: dict[str, list[str]] = defaultdict(list)
    for s in sources.values():
        by_lang[s.language].append(s.source_id)

    artifacts, pair, attr, selected = {}, [], [], set()
    for sid in sorted(verified):
        chosen = _balanced(verified[sid], int(t["pair_per_source"]), rng)
        negs = neighbors.get(sid, [])
        blocked = {sid, *negs}
        unrelated_pool = [x for x in sorted(sources) if x not in blocked and not set(neighbors.get(x, [])) & blocked]
        for item in chosen:
            artifacts[item["key"]] = item["path"]
            selected.add(item["key"])
            pair.append({"id": f"pair/{item['key']}", "artifact": item["key"], "source": sid,
                         "axis": item["axis"], "recipe": item["recipe"], "negatives": negs,
                         "co_rewrites": [o["key"] for o in chosen if o["key"] != item["key"]],
                         "unrelated": rng.sample(unrelated_pool, min(int(t["unrelated_negatives_per_query"]),
                                                                     len(unrelated_pool)))})

    n_cand = int(t["attribution_candidates"])
    for sid in sorted(verified):
        negs = neighbors.get(sid, [])
        if not sources[sid].attribution_anchor or len(negs) < int(t["attribution_requires_neighbors"]):
            continue
        pool = [i for i in verified[sid] if i["key"] in selected] or verified[sid]
        item = rng.choice(sorted(pool, key=lambda x: x["key"]))
        artifacts[item["key"]] = item["path"]
        others = [x for x in sorted(by_lang[sources[sid].language]) if x != sid and x not in negs]
        candidates = [sid, *negs] + rng.sample(others, n_cand - 1 - len(negs))
        rng.shuffle(candidates)
        attr.append({"id": f"attr/{item['key']}", "artifact": item["key"], "source": sid, "axis": item["axis"],
                     "recipe": item["recipe"], "negatives": negs, "candidates": candidates})

    control_pair, control_attr = [], []
    remaining = defaultdict(list)
    for sid, items in verified.items():
        for item in items:
            if item["key"] not in selected:
                remaining[item["axis"]].append((sid, item))
    attr_sources = {a["source"] for a in attr}
    for ax in sorted(remaining):
        rows = sorted(remaining[ax], key=lambda r: r[1]["key"])
        for sid, item in rng.sample(rows, min(int(t["control_pair_per_axis"]), len(rows))):
            artifacts[item["key"]] = item["path"]
            control_pair.append({"id": f"control-pair/{item['key']}", "artifact": item["key"], "source": sid,
                                 "axis": ax, "recipe": item["recipe"], "negatives": neighbors.get(sid, [])})
        eligible = sorted({sid for sid, _ in rows if sid in attr_sources})
        for sid in rng.sample(eligible, min(int(t["control_attr_per_axis"]), len(eligible))):
            item = rng.choice([i for s, i in rows if s == sid])
            base = next(a for a in attr if a["source"] == sid)
            artifacts[item["key"]] = item["path"]
            control_attr.append({**base, "id": f"control-attr/{item['key']}", "artifact": item["key"],
                                 "axis": ax, "recipe": item["recipe"]})

    out = layout.tasks
    (out / "control").mkdir(parents=True, exist_ok=True)
    meta = {"seed": int(t["seed"]), "pair_per_source": int(t["pair_per_source"]), "attribution_candidates": n_cand}
    (out / "pair.json").write_text(json.dumps({"task": "Launder-Pair", **meta, "instances": pair}, indent=1))
    (out / "attribution.json").write_text(json.dumps({"task": "Launder-Attr", **meta, "instances": attr}, indent=1))
    (out / "control" / "pair.json").write_text(json.dumps({"task": "Launder-Pair control", "instances": control_pair}, indent=1))
    (out / "control" / "attribution.json").write_text(json.dumps({"task": "Launder-Attr control", "instances": control_attr}, indent=1))
    (out / "artifacts.json").write_text(json.dumps(dict(sorted(artifacts.items())), indent=1))
    stats = {"sources_with_verified_rewrites": len(verified), "pair": len(pair), "attribution": len(attr),
             "control_pair": len(control_pair), "control_attribution": len(control_attr)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)
    return stats
