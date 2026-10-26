"""Common detector interface.

A detector scores a (query, candidate) repository pair with ``similarity``;
larger means stronger evidence of shared provenance. Repositories are named by
keys resolved through :class:`RepoStore`: a source or reference id, or an
artifact key ``<source_id>/<axis>/<recipe>`` for a verified rewrite.

Inputs a method cannot read (unsupported language, no eligible units, parse or
mapping failure, timeout) raise :class:`Unavailable`; the evaluator records the
disposition and never converts it to a numerical zero.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..repo_io import Layout, dominant_language, read_artifact, read_repository


class Unavailable(Exception):
    """The method produced no valid output for this input (with a reason)."""


class RepoStore:
    """Resolves repository keys to directories, file views and languages."""

    def __init__(self, layout: Layout, artifacts: dict[str, Path] | None = None):
        self.layout = layout
        self.artifacts = dict(artifacts or {})

    def is_artifact(self, key: str) -> bool:
        return key in self.artifacts

    def path(self, key: str) -> Path:
        return self.artifacts[key] if key in self.artifacts else self.layout.repo(key)

    @lru_cache(maxsize=4096)
    def files(self, key: str) -> dict[str, str]:
        return read_artifact(self.path(key)) if key in self.artifacts else read_repository(self.path(key))

    @lru_cache(maxsize=4096)
    def language(self, key: str) -> str:
        return dominant_language(self.path(key))


class Detector:
    name: str = "detector"
    family: str = "lexical"
    #: Languages the method natively supports (``None`` = language-agnostic).
    languages: frozenset[str] | None = None

    def __init__(self, store: RepoStore, cfg):
        self.store = store
        self.cfg = cfg

    def prepare(self, keys: list[str]) -> None:
        """Fit corpus statistics (IDF, z-scores, caches) over every key that will be scored."""

    def similarity(self, query: str, candidate: str) -> float:
        raise NotImplementedError

    def applicable(self, query: str, candidate: str) -> bool:
        if self.languages is None:
            return True
        return {self.store.language(query), self.store.language(candidate)} <= self.languages
