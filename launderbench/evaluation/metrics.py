"""Pairwise and attribution metrics (Sec. 2.1, Eq. 1; App. A.4)."""
from __future__ import annotations

import math

import numpy as np


def auroc(scores, labels) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty_like(s)
    ranks[order] = np.arange(1, len(s) + 1)
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (ranks[order[i]] + ranks[order[j]]) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def best_f1(scores, labels) -> tuple[float, float]:
    """Best F1 over thresholds at every observed score (predict positive if score >= t)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    best, thr = 0.0, float(s.min()) if len(s) else 0.0
    for t in np.unique(s):
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f > best:
            best, thr = f, float(t)
    return best, thr


def reference_band(source_neighbor_scores: list[float]) -> float:
    """beta_d(s) = max over the source's measured same-domain neighbourhood."""
    return max(source_neighbor_scores) if source_neighbor_scores else float("-inf")


def attribution_credit(candidates: list[str], scores: list[float], source: str, band: float,
                       n_candidates: int = 20) -> dict:
    """Tie-aware Rank@1 credit, band passage and calibrated attribution for one query."""
    scores = [float(v) for v in scores]
    if len(candidates) != n_candidates or len(set(candidates)) != n_candidates or len(scores) != n_candidates:
        raise ValueError(f"attribution requires exactly {n_candidates} distinct scored candidates")
    if source not in candidates:
        raise ValueError("true source missing from the candidate set")
    if not all(math.isfinite(v) for v in scores):
        raise ValueError("non-finite candidate score")
    mine = scores[candidates.index(source)]
    greater = sum(v > mine for v in scores)
    tied = sum(v == mine for v in scores) - 1
    rank1 = 0.0 if greater else 1.0 / (1 + tied)
    band_pass = mine > band
    return {"source_score": mine, "band": band, "greater": greater, "tied": tied,
            "rank1": rank1, "band_pass": band_pass, "calibrated": rank1 * band_pass}


def source_absent_decision(candidates: list[str], scores: list[float], source: str, band: float) -> dict:
    """Remove the true source: predicting any remaining candidate above the band is a false attribution."""
    rest = [s for c, s in zip(candidates, scores) if c != source]
    top = max(rest)
    return {"false_attribution": top > band, "top_score": top}


def summarize_pairwise(pos: list[float], neg: list[float], pos_bands: list[float],
                       neg_bands: list[float]) -> dict:
    labels = [1] * len(pos) + [0] * len(neg)
    scores = pos + neg
    f1, thr = best_f1(scores, labels) if scores else (0.0, 0.0)
    return {"auroc": auroc(scores, labels), "best_f1": f1, "best_f1_threshold": thr,
            "calibrated_tpr": float(np.mean([s > b for s, b in zip(pos, pos_bands)])) if pos else float("nan"),
            "calibrated_fpr": float(np.mean([s > b for s, b in zip(neg, neg_bands)])) if neg else float("nan"),
            "n_pos": len(pos), "n_neg": len(neg)}


def summarize_attribution(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    return {"n": n,
            "rank1": float(np.mean([r["rank1"] for r in rows])),
            "band_pass_rate": float(np.mean([r["band_pass"] for r in rows])),
            "calibrated_attribution": float(np.mean([r["calibrated"] for r in rows]))}
