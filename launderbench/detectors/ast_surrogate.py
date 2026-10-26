"""AST-type-count surrogate (compatibility key ``treecen``).

Every function is re-parsed with tree-sitter and represented by the counts of
its named AST node types; two functions are a clone pair when the cosine of
their count vectors reaches the threshold (0.85, a local choice). Function
pairs are scored with the same coverage adapter as the native clone tools.
This is not TreeCen: it computes no graph-centrality features and runs no
trained classifier.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .clone.common import Document, NativeCloneDetector
from .clone.java_tools import JAVA_SKIP_DIRS

STAGED_EXTENSIONS = frozenset({".py", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".java"})
PARSER_LANGUAGE = {".py": "python", ".pyi": "python", ".java": "java", ".js": "javascript",
                   ".jsx": "javascript", ".mjs": "javascript"}
FUNCTION_NODES = {
    "python": {"function_definition"},
    "java": {"method_declaration", "constructor_declaration"},
    "javascript": {"function_declaration", "method_definition", "arrow_function", "function"},
}
EXTRACT_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
                               ".pytest_cache", "dist", "build", ".tox", ".idea", ".vscode", "vendor",
                               "third_party", "site-packages"})
EXTRACT_MAX_BYTES = 2_000_000


def extract_functions(root: Path, min_bytes: int) -> list[tuple[str, str, int, int, str]]:
    """``(language, relative path, start line, end line, text)`` for every function."""
    from tree_sitter_languages import get_parser

    parsers: dict[str, object] = {}
    units = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        lang = PARSER_LANGUAGE.get(path.suffix.lower())
        if lang is None or not path.is_file() or any(part in EXTRACT_SKIP_DIRS for part in rel.parts):
            continue
        try:
            if path.stat().st_size > EXTRACT_MAX_BYTES:
                continue
            data = path.read_bytes()
            parser = parsers.setdefault(lang, get_parser(lang))
            stack = [parser.parse(data).root_node]
        except Exception:       # unreadable or unparsable files contribute no units
            continue
        while stack:
            node = stack.pop()
            if node.type in FUNCTION_NODES[lang]:
                text = data[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
                if len(text) >= min_bytes:
                    units.append((lang, str(rel), node.start_point[0] + 1, node.end_point[0] + 1, text))
            stack.extend(node.children)
    return units


def node_type_counts(parser, text: str) -> dict[str, int]:
    counts: Counter = Counter()
    stack = [parser.parse(text.encode("utf-8")).root_node]
    while stack:
        node = stack.pop()
        if node.is_named:
            counts[node.type] += 1
        stack.extend(node.children)
    return dict(counts)


class ASTSurrogate(NativeCloneDetector):
    name, family = "ast_surrogate", "structural"
    languages = frozenset({"python", "js", "java"})
    extensions = STAGED_EXTENSIONS
    skip_dirs = JAVA_SKIP_DIRS

    def __init__(self, store, cfg):
        super().__init__(store, cfg)
        self.opts = dict(cfg["evaluate"].get("ast_surrogate") or {})

    def ingest(self, doc: Document, out: Path) -> dict:
        from tree_sitter_languages import get_parser

        units = extract_functions(doc.root, int(self.opts.get("min_function_bytes", 30)))
        max_units = int(self.opts.get("max_units", 40_000))
        if len(units) > max_units:
            keep = np.linspace(0, len(units) - 1, max_units).round().astype(int)
            units = [units[i] for i in sorted(set(keep.tolist()))]
        parsers = {lang: get_parser(lang) for lang in {u[0] for u in units}}
        record = {"ranges": [[str(doc.root / rel), start, end] for _, rel, start, end, _ in units],
                  "counts": [node_type_counts(parsers[lang], text) for lang, _, _, _, text in units]}
        (out / "units.json").write_text(json.dumps(record))
        return {"units": str(out / "units.json"), "n_units": len(units)}

    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        ua = json.loads(Path(query.meta["units"]).read_text())
        ub = json.loads(Path(candidate.meta["units"]).read_text())
        if not ua["ranges"] or not ub["ranges"]:
            return []
        vocab: dict[str, int] = {}
        for counts in ua["counts"] + ub["counts"]:
            for k in counts:
                vocab.setdefault(k, len(vocab))

        def matrix(rows: list[dict]) -> np.ndarray:
            m = np.zeros((len(rows), len(vocab)), np.float32)
            for i, counts in enumerate(rows):
                for k, v in counts.items():
                    m[i, vocab[k]] = v
            norm = np.linalg.norm(m, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            return m / norm

        A, B = matrix(ua["counts"]), matrix(ub["counts"])
        threshold = float(self.opts.get("threshold", 0.85))
        # Coverage only needs the union of matched units per side, so emitting each
        # matched unit's best partner equals the full pair list.
        col_max = np.full(len(B), -1.0, np.float32)
        col_arg = np.zeros(len(B), np.int64)
        pairs = []
        step = max(1, 20_000_000 // len(B))
        for i0 in range(0, len(A), step):
            sims = A[i0:i0 + step] @ B.T
            rmax, rarg = sims.max(axis=1), sims.argmax(axis=1)
            for i in np.nonzero(rmax >= threshold)[0].tolist():
                pairs.append((*ua["ranges"][i0 + i], *ub["ranges"][int(rarg[i])]))
            cmax, carg = sims.max(axis=0), sims.argmax(axis=0)
            better = cmax > col_max
            col_max[better] = cmax[better]
            col_arg[better] = carg[better] + i0
        for j in np.nonzero(col_max >= threshold)[0].tolist():
            pairs.append((*ua["ranges"][int(col_arg[j])], *ub["ranges"][j]))
        return pairs
