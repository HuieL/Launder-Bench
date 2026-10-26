"""Repository-level adapter for clone-pair outputs.

Clone detectors return region pairs ``(file_a, start_a, end_a, file_b, start_b,
end_b)`` with one-based, inclusive line ranges. The adapter turns them into one
score per (query, candidate) pair:

    directional_query   s(q, c) = |M(q, c)| / |U(q)|
    symmetric           (|M(q, c)| + |M(c, q)|) / (|U(q)| + |U(c)|)

``U(x)`` are the lexer tokens of the eligible files of ``x`` (Pygments tokens:
keywords, names, literals, operators, punctuation; comments, whitespace and
docstrings dropped) and ``M`` the subset inside a cross-repository region.
Ranges are merged per file, so a token is counted once however many regions
cover it, including a multi-line token that intersects several disjoint
regions. An empty denominator or an unmappable region is :class:`Unavailable`.
"""
from __future__ import annotations

import hashlib
import os
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .base import Unavailable

LANGUAGE_EXTS: dict[str, tuple[str, ...]] = {
    "java": (".java",),
    "python": (".py", ".pyi"),
    "javascript": (".js", ".mjs", ".cjs"),
    "cpp": (".cpp", ".cc", ".cxx", ".hpp", ".hxx", ".hh", ".h", ".c"),
}

# Repository language (repo_io.dominant_language) -> scoring lexer.
SCORER_LANGUAGE = {"java": "java", "python": "python", "js": "javascript", "javascript": "javascript",
                   "cpp": "cpp"}

MAX_FILE_BYTES = 2_000_000

Region = tuple[str, int, int, str, int, int]


@dataclass(frozen=True)
class TokenIndex:
    """Counted tokens of one file by line.

    ``line_counts[i]`` counts tokens that start and end on line ``i``;
    multi-line tokens are kept as ``(first, last)`` line spans.
    """

    n_tokens: int
    n_lines: int
    line_counts: list[int]
    multiline: list[tuple[int, int]]

    def tokens_in_ranges(self, ranges: list[tuple[int, int]]) -> int:
        merged = merge_ranges(ranges)
        single = sum(sum(self.line_counts[s:e + 1]) for s, e in merged)
        multi = sum(any(ms <= e and me >= s for s, e in merged) for ms, me in self.multiline)
        return single + multi


def _keep_token(ttype) -> bool:
    from pygments.token import Error, Token, is_token_subtype

    if is_token_subtype(ttype, Token.Comment) or is_token_subtype(ttype, Token.Text):
        return False
    if is_token_subtype(ttype, Token.Literal.String.Doc):
        return False
    return any(is_token_subtype(ttype, t) for t in (Token.Keyword, Token.Name, Token.Literal,
                                                     Token.Operator, Token.Punctuation, Error))


def tokenize_source(text: str, language: str) -> TokenIndex:
    from pygments.lexers import get_lexer_by_name

    lexer = get_lexer_by_name(language, stripnl=False, stripall=False)
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    n_lines = len(starts)
    line_counts = [0] * (n_lines + 1)
    multiline: list[tuple[int, int]] = []
    n_tokens = 0
    for index, ttype, value in lexer.get_tokens_unprocessed(text):
        if not value or not _keep_token(ttype):
            continue
        first = bisect_right(starts, index)
        last = bisect_right(starts, index + len(value) - 1)
        n_tokens += 1
        if first != last:
            multiline.append((first, last))
            continue
        if first >= len(line_counts):
            line_counts.extend([0] * (first - len(line_counts) + 1))
            n_lines = max(n_lines, first)
        line_counts[first] += 1
    return TokenIndex(n_tokens, n_lines, line_counts, multiline)


_TOKEN_CACHE: OrderedDict = OrderedDict()
_TOKEN_CACHE_ENTRIES = 50_000


def cached_tokenize(text: str, language: str) -> TokenIndex:
    """Content-addressed, bounded cache of :func:`tokenize_source`."""
    key = (language, hashlib.sha256(text.encode("utf-8")).digest())
    if key in _TOKEN_CACHE:
        _TOKEN_CACHE.move_to_end(key)
        return _TOKEN_CACHE[key]
    index = tokenize_source(text, language)
    _TOKEN_CACHE[key] = index
    if len(_TOKEN_CACHE) > _TOKEN_CACHE_ENTRIES:
        _TOKEN_CACHE.popitem(last=False)
    return index


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union of inclusive line ranges; adjacent ranges are joined."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def normalize_range(start: int, end: int, n_lines: int, *, line_base: int = 1,
                    end_inclusive: bool = True) -> tuple[int, int] | None:
    """Convert a native range to one-based inclusive lines clipped to the file."""
    if line_base == 0:
        start, end = start + 1, end + 1
    if not end_inclusive:
        end -= 1
    start, end = max(1, start), min(n_lines, end)
    return (start, end) if n_lines > 0 and start <= end else None


class RepoTokens:
    """Eligible files of one scored tree (``language`` extensions, size cap), lexed lazily."""

    def __init__(self, root: Path, language: str, *, max_bytes: int = MAX_FILE_BYTES,
                 skip_dirs: frozenset[str] = frozenset()):
        if language not in LANGUAGE_EXTS:
            raise Unavailable(f"unsupported input: no lexer for {language!r}")
        self.root = Path(root).resolve()
        self.language = language
        exts = LANGUAGE_EXTS[language]
        self.files: dict[str, Path] = {}
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if path.suffix.lower() in exts and path.is_file() and path.stat().st_size <= max_bytes:
                    self.files[path.relative_to(self.root).as_posix()] = path
        self._index: dict[str, TokenIndex] = {}
        self._total: int | None = None

    def index(self, rel: str) -> TokenIndex:
        if rel not in self._index:
            text = self.files[rel].read_text(encoding="utf-8", errors="replace")
            self._index[rel] = cached_tokenize(text, self.language)
        return self._index[rel]

    @property
    def total(self) -> int:
        if self._total is None:
            self._total = sum(self.index(rel).n_tokens for rel in self.files)
        return self._total


def _relative(path: str, root: Path) -> str | None:
    prefix = str(root) + os.sep
    return path[len(prefix):].replace(os.sep, "/") if path.startswith(prefix) else None


def cross_pairs(pairs: list[Region], query: RepoTokens, candidate: RepoTokens,
                max_bytes: int = MAX_FILE_BYTES) -> list[Region]:
    """Orient pairs query-first and keep only cross-repository regions.

    Pairs with both members in one repository are within-repository clones.
    Pairs naming a file outside the scored language or size scope (e.g. a stray
    ``.js`` file in a Java repository) can never be mapped and are dropped;
    unreadable paths are kept so that mapping fails closed.
    """
    q_exts, c_exts = LANGUAGE_EXTS[query.language], LANGUAGE_EXTS[candidate.language]

    def in_scope(path: str, exts) -> bool:
        if Path(path).suffix.lower() not in exts:
            return False
        try:
            return os.path.getsize(path) <= max_bytes
        except OSError:
            return True

    out = []
    for p1, s1, e1, p2, s2, e2 in pairs:
        if _relative(p1, query.root) is not None and _relative(p2, candidate.root) is not None:
            region = (p1, s1, e1, p2, s2, e2)
        elif _relative(p1, candidate.root) is not None and _relative(p2, query.root) is not None:
            region = (p2, s2, e2, p1, s1, e1)
        else:
            continue
        if in_scope(region[0], q_exts) and in_scope(region[3], c_exts):
            out.append(region)
    return out


def coverage(pairs: list[Region], query: RepoTokens, candidate: RepoTokens, *,
             mode: str = "directional_query", line_base: int = 1, end_inclusive: bool = True,
             max_bytes: int = MAX_FILE_BYTES) -> float:
    """Score native region pairs; see the module docstring."""
    if mode not in ("directional_query", "symmetric"):
        raise ValueError(f"unknown coverage mode {mode!r}")
    spans: dict[str, dict[str, list[tuple[int, int]]]] = {"q": {}, "c": {}}
    missing = 0
    for fq, sq, eq, fc, sc, ec in cross_pairs(pairs, query, candidate, max_bytes):
        ranges = []
        for side, repo, path, start, end in (("q", query, fq, sq, eq), ("c", candidate, fc, sc, ec)):
            rel = _relative(path, repo.root)
            if rel not in repo.files:
                break
            rng = normalize_range(start, end, repo.index(rel).n_lines, line_base=line_base,
                                  end_inclusive=end_inclusive)
            if rng is None:
                break
            ranges.append((side, rel, rng))
        if len(ranges) != 2:
            missing += 1
            continue
        for side, rel, rng in ranges:
            spans[side].setdefault(rel, []).append(rng)
    if missing:
        raise Unavailable(f"mapping failure: {missing} native regions do not map to eligible files")
    matched_q = sum(query.index(rel).tokens_in_ranges(r) for rel, r in spans["q"].items())
    if mode == "directional_query":
        num, den = matched_q, query.total
    else:
        matched_c = sum(candidate.index(rel).tokens_in_ranges(r) for rel, r in spans["c"].items())
        num, den = matched_q + matched_c, query.total + candidate.total
    if den <= 0:
        raise Unavailable("no eligible query tokens")
    if not 0 <= num <= den:
        raise Unavailable("coverage outside [0, 1]: duplicate-range aggregation")
    return num / den
