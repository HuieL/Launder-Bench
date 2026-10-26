from pathlib import Path

import pytest

from launderbench.detectors.base import Unavailable
from launderbench.detectors.coverage import RepoTokens, coverage, merge_ranges

QUERY = "def f(a):\n    return a + 1\n\ndef g(b):\n    return b * 2\n"   # 10 tokens per function
CANDIDATE = "def h(x):\n    return x + 1\n"


def _repo(root: Path, files: dict[str, str], language: str = "python") -> RepoTokens:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return RepoTokens(root, language)


@pytest.fixture
def repos(tmp_path):
    q = _repo(tmp_path / "q", {"m.py": QUERY})
    c = _repo(tmp_path / "c", {"n.py": CANDIDATE})
    return q, c


def test_merge_ranges_joins_overlap_and_adjacency():
    assert merge_ranges([(5, 6), (1, 2), (2, 3), (4, 4), (9, 10)]) == [(1, 6), (9, 10)]


def test_overlapping_regions_count_once(repos):
    q, c = repos
    qf, cf = str(q.root / "m.py"), str(c.root / "n.py")
    once = coverage([(qf, 1, 2, cf, 1, 2)], q, c)
    twice = coverage([(qf, 1, 2, cf, 1, 2), (qf, 1, 2, cf, 1, 2), (cf, 1, 1, qf, 2, 2)], q, c)
    assert q.total == 20
    assert once == twice == pytest.approx(10 / 20)
    assert coverage([(qf, 1, 5, cf, 1, 2)], q, c) == 1.0


def test_within_repository_pairs_are_ignored(repos):
    q, c = repos
    qf = str(q.root / "m.py")
    assert coverage([(qf, 1, 2, qf, 4, 5)], q, c) == 0.0


def test_multiline_token_counted_once(tmp_path):
    # The template literal spans lines 1-3; regions on lines 1 and 3 both intersect it.
    q = _repo(tmp_path / "q", {"m.js": "var x = `a\nb\nc`;\nvar y = 1;\n"}, "javascript")
    c = _repo(tmp_path / "c", {"n.js": "var z = 2;\n"}, "javascript")
    qf, cf = str(q.root / "m.js"), str(c.root / "n.js")
    index = q.index("m.js")
    assert index.multiline == [(1, 3)]
    split = coverage([(qf, 1, 1, cf, 1, 1), (qf, 3, 3, cf, 1, 1)], q, c)
    assert split == pytest.approx((index.line_counts[1] + index.line_counts[3] + 1) / q.total)


def test_empty_denominator_is_unavailable(tmp_path):
    q = _repo(tmp_path / "q", {"README.md": "no code"})
    c = _repo(tmp_path / "c", {"n.py": CANDIDATE})
    with pytest.raises(Unavailable):
        coverage([], q, c)


def test_unmappable_region_is_unavailable(repos):
    q, c = repos
    with pytest.raises(Unavailable):
        coverage([(str(q.root / "m.py"), 40, 50, str(c.root / "n.py"), 1, 2)], q, c)


def test_symmetric_mode(repos):
    q, c = repos
    qf, cf = str(q.root / "m.py"), str(c.root / "n.py")
    score = coverage([(qf, 1, 2, cf, 1, 2)], q, c, mode="symmetric")
    assert score == pytest.approx((10 + c.total) / (q.total + c.total))
