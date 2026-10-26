"""Detector registry: method name -> :class:`~.base.Detector` subclass.

Heavy optional dependencies (torch, tree-sitter, Pygments, native tools) are
imported only when a detector is used.
"""
from .ast_surrogate import ASTSurrogate
from .base import Detector, RepoStore, Unavailable
from .clone import MSCCD, TACC, Oreo, SourcererCC, StoneDetector
from .embeddings import CodeBERT, GraphCodeBERT, UniXcoder
from .lexical import KGram, StatProfile, Tfidf, TokenJaccard

DETECTORS: dict[str, type[Detector]] = {cls.name: cls for cls in (
    Tfidf, KGram, StatProfile, TokenJaccard,
    ASTSurrogate,
    UniXcoder, CodeBERT, GraphCodeBERT,
    SourcererCC, MSCCD, StoneDetector, TACC, Oreo,
)}

__all__ = ["DETECTORS", "Detector", "RepoStore", "Unavailable"]
