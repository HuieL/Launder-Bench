"""Lexical and statistical repository channels.

* ``tfidf``         TF-IDF cosine over hashed code tokens (IDF over the scored corpus).
* ``kgram``         MinHash estimate of character 5-gram Jaccard.
* ``stat_profile``  vocabulary-blind distance between z-scored statistical profiles
                    (language mix, size, layout, style, punctuation, naming).
* ``token_jaccard`` multiset Jaccard over identifier-shaped tokens of source files.

The first three are also the construction channels used for band calibration.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ..repo_io import code_tokens
from .base import Detector

# --------------------------------------------------------------------------
# MinHash over character shingles
# --------------------------------------------------------------------------

_MERSENNE_PRIME = (1 << 61) - 1
_EMPTY_SENTINEL = _MERSENNE_PRIME           # identity element of the min-fold


def _shingle_hash(s: str) -> int:
    return struct.unpack("<I", hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest())[0]


def char_shingles(text: str, k: int = 5) -> set[str]:
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) <= k:
        return {s} if s else set()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 0xBEEF):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _MERSENNE_PRIME, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, _MERSENNE_PRIME, size=num_perm, dtype=np.int64)
        self.num_perm = num_perm

    def signature(self, shingles: set[str]) -> np.ndarray:
        if not shingles:
            return np.full(self.num_perm, _EMPTY_SENTINEL, dtype=np.int64)
        h = np.fromiter((_shingle_hash(s) for s in shingles), dtype=np.int64, count=len(shingles))
        with np.errstate(over="ignore"):
            perms = (np.outer(self.a, h) + self.b[:, None]) % _MERSENNE_PRIME
        return perms.min(axis=1).astype(np.int64)


# --------------------------------------------------------------------------
# Statistical profile
# --------------------------------------------------------------------------

_EXTS = [".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".h", ".cc", ".cpp", ".rb",
         ".php", ".sh", ".sql", ".lua", ".html", ".css", ".md", ".rst", ".txt", ".toml", ".yaml", ".yml",
         ".cfg", ".ini", ".json"]
_PUNCT = ["(", ")", "{", "}", "[", "]", ";", ":", "=", ",", ".", "\"", "'", "->", "==", "::", "=>",
          "#", "//", "/*", "@", "$", "&&", "||", "!"]
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PROFILE_GROUPS = ("lang", "size", "layout", "style", "punct", "naming")


class _Profile:
    def __init__(self) -> None:
        self.ext: Counter = Counter()
        self.n_files = self.total_chars = self.total_lines = 0
        self.file_lines: list[int] = []
        self.blank = self.comment = self.tab_indent = 0
        self.indent: Counter = Counter()
        self.punct: Counter = Counter()
        self.line_lens: list[int] = []
        self.ident_len_sum = 0.0
        self.ident_n = self.snake = self.camel = self.upper = self.pascal = 0
        self.ident_types: set[str] = set()
        self.style_chars = 0

    def add(self, path: str, text: str, *, lexical: bool) -> None:
        self.ext[Path(path).suffix.lower()] += 1
        self.n_files += 1
        self.total_chars += len(text)
        lines = text.split("\n")
        self.total_lines += len(lines)
        self.file_lines.append(len(lines))
        if not lexical:
            return
        self.style_chars += len(text)
        for ln in lines:
            if len(self.line_lens) < 200_000:
                self.line_lens.append(len(ln))
            s = ln.strip()
            if not s:
                self.blank += 1
                continue
            if s.startswith(("#", "//", "/*", "*", "--", '"""', "'''")):
                self.comment += 1
            if ln.startswith("\t"):
                self.tab_indent += 1
            else:
                lead = len(ln) - len(ln.lstrip())
                if lead:
                    self.indent[lead] += 1
        for p in _PUNCT:
            self.punct[p] += text.count(p)
        for ident in _IDENT_RE.findall(text)[:20_000]:
            self.ident_n += 1
            self.ident_len_sum += len(ident)
            if len(self.ident_types) < 200_000:
                self.ident_types.add(ident)
            self.snake += "_" in ident and ident.islower()
            self.camel += bool(re.match(r"^[a-z]+[A-Z]", ident))
            self.upper += ident.isupper() and len(ident) > 1
            self.pascal += bool(re.match(r"^[A-Z][a-z]+[A-Z]?", ident))

    def finalize(self) -> dict[str, np.ndarray]:
        nf = max(self.n_files, 1)
        lang = np.array([self.ext.get(e, 0) / nf for e in _EXTS])
        lang = np.append(lang, sum(c for e, c in self.ext.items() if e not in set(_EXTS)) / nf)
        size = np.array([math.log10(self.total_chars + 1), math.log10(self.total_lines + 1),
                         math.log10(nf + 1), math.log10(self.total_chars / nf + 1)])
        fl = np.array(self.file_lines) if self.file_lines else np.array([1])
        layout = np.array([math.log10(fl.mean() + 1), math.log10(np.median(fl) + 1),
                           math.log10(np.percentile(fl, 90) + 1), math.log10(fl.max() + 1),
                           float(np.std(np.log10(fl + 1)))])
        nl = max(len(self.line_lens), 1)
        ll = np.array(self.line_lens) if self.line_lens else np.array([0])
        tot = max(sum(self.indent.values()) + self.tab_indent, 1)
        style = np.array([self.blank / nl, self.comment / nl, self.tab_indent / tot,
                          self.indent.get(4, 0) / tot, self.indent.get(2, 0) / tot,
                          (self.indent.get(2, 0) + self.indent.get(4, 0) + self.indent.get(8, 0)) / tot,
                          float(ll.mean()) / 100.0, float(np.percentile(ll, 90)) / 100.0,
                          float(ll.std()) / 100.0])
        denom = max(self.style_chars, 1) / 1000.0
        punct = np.array([self.punct[p] / denom for p in _PUNCT])
        n_id = max(self.ident_n, 1)
        naming = np.array([self.ident_len_sum / n_id / 10.0, self.snake / n_id, self.camel / n_id,
                           self.upper / n_id, self.pascal / n_id, len(self.ident_types) / n_id,
                           math.log10(n_id + 1) / 10.0])
        return {"lang": lang, "size": size, "layout": layout, "style": style, "punct": punct,
                "naming": naming}


# --------------------------------------------------------------------------
# Shared representation
# --------------------------------------------------------------------------

class Representations:
    """Per-repository token counts, MinHash signature and statistical profile.

    Statistical features cover every eligible file; lexical features cover a
    deterministic sample capped at ``lexical_cap_bytes`` (only very large
    repositories are affected). Tokens are hashed into a ``2**hash_bits`` space.
    """

    def __init__(self, store, cfg):
        lex = cfg["evaluate"]["lexical"]
        self.store = store
        self.dim = 1 << int(lex["hash_bits"])
        self.cap = int(lex["lexical_cap_bytes"])
        self.k = int(lex["shingle_k"])
        self.hasher = MinHasher(int(lex["minhash_permutations"]), seed=0xBEEF)
        self._cache: dict[str, dict] = {}

    def _tok(self, t: str) -> int:
        return struct.unpack("<I", hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest())[0] % self.dim

    def get(self, key: str) -> dict:
        if key not in self._cache:
            self._cache[key] = self._build(key)
        return self._cache[key]

    def _build(self, key: str) -> dict:
        files = self.store.files(key)
        order = sorted(files)
        # Artifacts: seed 0; repositories: name-seeded (stable across machines).
        seed = 0 if self.store.is_artifact(key) else int(
            hashlib.blake2b(Path(key).name.encode(), digest_size=4).hexdigest(), 16)
        random.Random(seed).shuffle(order)
        prof, counts = _Profile(), Counter()
        sig = np.full(self.hasher.num_perm, _EMPTY_SENTINEL, dtype=np.int64)
        used = 0
        for path in order:
            text = files[path]
            lexical = used < self.cap
            prof.add(path, text, lexical=lexical)
            if lexical:
                used += len(text)
                counts.update(self._tok(t) for t in code_tokens(text))
                sig = np.minimum(sig, self.hasher.signature(char_shingles(text, self.k)))
        return {"counts": dict(counts), "sig": sig, "prof": prof.finalize(), "n_files": len(files)}


_REPS: dict[int, Representations] = {}


def _reps(store, cfg) -> Representations:
    if id(store) not in _REPS:
        _REPS[id(store)] = Representations(store, cfg)
    return _REPS[id(store)]


class Tfidf(Detector):
    name, family = "tfidf", "lexical"

    def prepare(self, keys: list[str]) -> None:
        reps = _reps(self.store, self.cfg)
        df: Counter = Counter()
        for key in keys:
            df.update(reps.get(key)["counts"].keys())
        n = len(keys)
        self.idf = np.zeros(reps.dim, dtype=np.float32)
        for h, c in df.items():
            self.idf[h] = math.log((n + 1) / (c + 1)) + 1.0
        self.reps = reps

    def _vec(self, counts: dict) -> sp.csr_matrix:
        cols = list(counts)
        vals = [(1.0 + math.log(counts[h])) * self.idf[h] for h in cols]
        v = sp.csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, self.reps.dim), dtype=np.float32)
        nrm = math.sqrt(float(v.multiply(v).sum()))
        return v / nrm if nrm else v

    def similarity(self, query: str, candidate: str) -> float:
        a = self._vec(self.reps.get(query)["counts"])
        b = self._vec(self.reps.get(candidate)["counts"])
        return float((a @ b.T).toarray()[0, 0])


class KGram(Detector):
    name, family = "kgram", "lexical"

    def similarity(self, query: str, candidate: str) -> float:
        reps = _reps(self.store, self.cfg)
        return float((reps.get(query)["sig"] == reps.get(candidate)["sig"]).mean())


class StatProfile(Detector):
    name, family = "stat_profile", "lexical"

    def prepare(self, keys: list[str]) -> None:
        self.reps = _reps(self.store, self.cfg)
        M = np.stack([self._raw(k) for k in keys])
        self.mu, self.sd = M.mean(axis=0), M.std(axis=0)
        self.sd[self.sd == 0] = 1.0

    def _raw(self, key: str) -> np.ndarray:
        prof = self.reps.get(key)["prof"]
        return np.concatenate([prof[g] for g in PROFILE_GROUPS])

    def similarity(self, query: str, candidate: str) -> float:
        za = (self._raw(query) - self.mu) / self.sd
        zb = (self._raw(candidate) - self.mu) / self.sd
        return -float(np.linalg.norm(za - zb))


_TJ_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_TJ_EXTS = {".py", ".pyi", ".pyx", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".scala", ".groovy", ".go",
            ".rs", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cs", ".m", ".mm", ".rb", ".php", ".pl",
            ".swift", ".dart", ".lua", ".sh", ".bash", ".zsh", ".sql", ".r", ".jl", ".ex", ".exs", ".erl",
            ".clj", ".cljs"}


class TokenJaccard(Detector):
    name, family = "token_jaccard", "lexical"

    def __init__(self, store, cfg):
        super().__init__(store, cfg)
        self._counts: dict[str, Counter] = {}

    def _tokens(self, key: str) -> Counter:
        if key not in self._counts:
            c: Counter = Counter()
            for path, text in self.store.files(key).items():
                if Path(path).suffix.lower() in _TJ_EXTS:
                    c.update(_TJ_RE.findall(text))
            self._counts[key] = c
        return self._counts[key]

    def similarity(self, query: str, candidate: str) -> float:
        a, b = self._tokens(query), self._tokens(candidate)
        if not a and not b:
            return 1.0
        keys = set(a) | set(b)
        union = sum(max(a[k], b[k]) for k in keys)
        return sum(min(a[k], b[k]) for k in keys) / union if union else 0.0
