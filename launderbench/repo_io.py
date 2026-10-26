"""Repository views, manifests and the on-disk data layout.

Every detector and every gate reads repositories through :func:`read_repository`
(sources and references) or :func:`read_artifact` (rewrites, minus the
conformance harness), so all methods see the same frozen file view.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import Config

# Code, documentation and configuration files that make up a repository view.
CODE_EXTENSIONS: frozenset[str] = frozenset({
    ".py", ".pyi", ".ipynb",
    ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".go", ".rs", ".java", ".kt", ".scala",
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hxx",
    ".rb", ".php", ".swift", ".m", ".mm",
    ".sh", ".bash", ".zsh", ".fish",
    ".sql", ".lua", ".pl", ".r", ".jl", ".dart",
    ".html", ".css", ".scss", ".vue", ".svelte",
    ".md", ".rst", ".txt",
    ".toml", ".yaml", ".yml", ".cfg", ".ini", ".json",
})

# Vendored dependencies, caches, VCS metadata and build outputs.
SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".hg", ".svn",
    "node_modules", "venv", ".venv", "env", ".env",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox",
    "dist", "build", "target", ".next", ".nuxt", ".cache",
    "vendor", "third_party", "third-party",
    ".idea", ".vscode",
})

MAX_FILE_BYTES = 512 * 1024

# Conformance scaffolding shipped inside every rewrite; never scored as code.
HARNESS_FILES: frozenset[str] = frozenset({
    "conf_cli.py", "conf_cli.js", "ConfCli.java", "conf_cases.json",
    "SPEC.md", "units.json", "leaks.json", "oracle.sh",
})

LANG_OF_EXT = {".py": "python", ".pyi": "python", ".java": "java", ".js": "js", ".mjs": "js",
               ".cjs": "js", ".ts": "ts", ".go": "go", ".rs": "rs", ".kt": "kt"}

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\s\w]+")


def iter_files(root: Path, *, extensions: Iterable[str] | None = None,
               max_bytes: int = MAX_FILE_BYTES) -> dict[str, str]:
    """``{relative path: text}`` for every eligible, UTF-8 decodable file under ``root``."""
    exts = frozenset(extensions) if extensions is not None else CODE_EXTENSIONS
    root = Path(root)
    if not root.is_dir():
        return {}
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or path.suffix.lower() not in exts:
            continue
        try:
            if path.stat().st_size > max_bytes:
                continue
            out[str(rel)] = path.read_text(encoding="utf-8", errors="strict")
        except (OSError, UnicodeDecodeError):
            continue
    return out


def read_repository(root: Path) -> dict[str, str]:
    """Repository view of a source or reference repository."""
    return iter_files(root)


def read_artifact(root: Path) -> dict[str, str]:
    """Repository view of a rewrite: the conformance harness is excluded."""
    return {k: v for k, v in iter_files(root).items() if Path(k).name not in HARNESS_FILES}


def code_tokens(text: str, *, lowercase: bool = True, min_len: int = 2) -> list[str]:
    """Identifier / number / symbol-run tokens (the lexical channels' tokenizer)."""
    toks = _TOKEN_RE.findall(text)
    if lowercase:
        toks = [t.lower() for t in toks]
    return [t for t in toks if len(t) >= min_len] if min_len > 1 else toks


def count_tokens(files: dict[str, str]) -> int:
    return sum(len(code_tokens(text)) for text in files.values())


def dominant_language(root: Path) -> str:
    """Dominant code language of a repository, by file count."""
    counts: Counter = Counter()
    for path in Path(root).rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in LANG_OF_EXT:
            counts[LANG_OF_EXT[path.suffix.lower()]] += 1
    return max(counts, key=counts.get) if counts else "other"


# --------------------------------------------------------------------------
# Manifests
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    source_id: str
    language: str
    url: str
    commit: str
    snapshot_date: str
    attribution_anchor: bool


@dataclass(frozen=True)
class Neighbor:
    source_id: str
    neighbor_id: str
    url: str
    commit: str
    sim_to_source: float


def load_sources(cfg: Config) -> list[Source]:
    with cfg.path("sources_manifest").open() as fh:
        return [Source(r["source_id"], r["language"], r["url"], r["commit"], r["snapshot_date"],
                       r["attribution_anchor"] == "1")
                for r in csv.DictReader(fh, delimiter="\t")]


def load_neighbors(cfg: Config) -> dict[str, list[Neighbor]]:
    out: dict[str, list[Neighbor]] = {}
    with cfg.path("neighbors_manifest").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out.setdefault(r["source_id"], []).append(
                Neighbor(r["source_id"], r["neighbor_id"], r["url"], r["commit"], float(r["sim_to_source"])))
    return out


# --------------------------------------------------------------------------
# Data layout
# --------------------------------------------------------------------------

class Layout:
    """Where every stage reads and writes, below ``paths.data_root``.

    data/
      sources/<source_id>/                     pinned source clones
      neighbors/<neighbor_id>/                 pinned same-domain references
      oracles/<source_id>/                     harness, conf_cases.json, goldens.json
      rewrites/<source_id>/<axis>/<recipe>/    work dir; repo/ is the artifact
      verification.jsonl                       gate records for every artifact
      tasks/                                   pair.json, attribution.json, candidates.json
      results/                                 per-detector score records and metrics
    """

    def __init__(self, cfg: Config):
        self.root = cfg.path("data_root")

    def source(self, source_id: str) -> Path:
        return self.root / "sources" / source_id

    def neighbor(self, neighbor_id: str) -> Path:
        return self.root / "neighbors" / neighbor_id

    def repo(self, repo_id: str) -> Path:
        """A source or reference repository by id."""
        for path in (self.source(repo_id), self.neighbor(repo_id)):
            if path.is_dir():
                return path
        return self.source(repo_id)

    def oracle(self, source_id: str) -> Path:
        return self.root / "oracles" / source_id

    def rewrite(self, source_id: str, axis: str, recipe: str) -> Path:
        return self.root / "rewrites" / source_id / axis / recipe

    @property
    def verification(self) -> Path:
        return self.root / "verification.jsonl"

    @property
    def tasks(self) -> Path:
        return self.root / "tasks"

    @property
    def results(self) -> Path:
        return self.root / "results"
