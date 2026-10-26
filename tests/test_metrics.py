import math

import pytest

from launderbench.evaluation import metrics


def test_auroc_ties_and_order():
    assert metrics.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert metrics.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert math.isnan(metrics.auroc([0.1, 0.2], [1, 1]))


def test_best_f1():
    f1, thr = metrics.best_f1([0.9, 0.4, 0.3], [1, 0, 1])
    assert f1 == pytest.approx(0.8)
    assert thr == 0.3


def test_attribution_tie_aware_and_band():
    cands = [f"c{i}" for i in range(20)]
    scores = [0.1] * 20
    scores[0] = scores[1] = 0.5
    row = metrics.attribution_credit(cands, scores, "c0", band=0.4)
    assert row["rank1"] == 0.5 and row["band_pass"] and row["calibrated"] == 0.5
    row = metrics.attribution_credit(cands, scores, "c0", band=0.6)
    assert row["calibrated"] == 0.0


def test_attribution_requires_twenty_distinct():
    with pytest.raises(ValueError):
        metrics.attribution_credit(["a"] * 20, [0.0] * 20, "a", 0.0)


def test_source_absent():
    cands = [f"c{i}" for i in range(20)]
    scores = [0.0] * 20
    scores[0], scores[5] = 0.9, 0.3
    assert metrics.source_absent_decision(cands, scores, "c0", band=0.2)["false_attribution"]
    assert not metrics.source_absent_decision(cands, scores, "c0", band=0.5)["false_attribution"]
