"""Shared machinery for native clone-detector wrappers.

Each wrapper stages the query and candidate repositories into private trees,
ingests every staged repository once (native tokenization, unit extraction),
runs the native tool on the pair, parses its region pairs and scores them with
the coverage adapter. Native tools live in ``<tools_dir>/<name>`` (built by
``scripts/setup_detectors.sh``); scratch state lives in
``<work_dir>/<name>/w<LB_WORKER>`` so concurrent processes with distinct
``LB_WORKER`` values never share a native tool directory.

Toolchains come from the environment: ``LB_JDK<version>`` names a JDK home
(falls back to ``java`` on ``PATH``), ``LB_TOOLS_DIR`` overrides the tools
directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ...config import ROOT
from ...repo_io import HARNESS_FILES, SKIP_DIRS
from ..base import Detector, Unavailable
from ..coverage import SCORER_LANGUAGE, RepoTokens, coverage

# Build directory left behind by the conformance harness.
HARNESS_DIRS = frozenset({".confbuild"})

APPLEDOUBLE_MAGIC = b"\x00\x05\x16\x07"


class NativeOutputError(ValueError):
    """Native output is malformed or references unknown units or files."""


def is_transport_sidecar(path: Path) -> bool:
    """macOS AppleDouble metadata (``._name``), not source code."""
    if not path.name.startswith("._"):
        return False
    with path.open("rb") as fh:
        return fh.read(4) == APPLEDOUBLE_MAGIC


def select_files(root: Path, extensions, skip_dirs, max_bytes: int | None = None) -> list[Path]:
    """Files of ``root`` with the given extensions, minus skipped dirs and the harness."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and d not in HARNESS_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if (Path(name).suffix.lower() not in extensions or name in HARNESS_FILES
                    or not path.is_file() or is_transport_sidecar(path)):
                continue
            if max_bytes is not None and path.stat().st_size > max_bytes:
                continue
            out.append(path)
    return out


def stage(src: Path, dst_parent: Path, key: str, files: list[Path]) -> Path:
    """Copy ``files`` (relative layout kept) into a content-addressed directory."""
    h = hashlib.md5()
    for p in files:
        st = p.stat()
        h.update(f"{p.relative_to(src)}|{st.st_size}|{int(st.st_mtime)}\n".encode())
    dst = dst_parent / f"{key.replace('/', '@')}@{h.hexdigest()[:10]}"
    if dst.is_dir():
        return dst
    tmp = dst.with_name(f"{dst.name}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for p in files:
        out = tmp / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(p, out)
        except OSError:
            continue
    try:
        os.replace(tmp, dst)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return dst


def java_home(version: int) -> str | None:
    return os.environ.get(f"LB_JDK{version}")


def java_bin(version: int) -> str:
    home = java_home(version)
    return str(Path(home) / "bin" / "java") if home else "java"


def tool_env(jdk: int | None = None) -> dict:
    """Environment for native runs: this interpreter first on PATH, optional JAVA_HOME."""
    env = dict(os.environ)
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    home = java_home(jdk) if jdk else None
    if home:
        env["JAVA_HOME"] = home
        env["PATH"] = f"{home}/bin{os.pathsep}{env['PATH']}"
    return env


def run(cmd, cwd: Path, log: Path, timeout: int, env=None, stdout=None) -> None:
    with open(log, "a") as lf:
        lf.write(f"\n$ {' '.join(map(str, cmd))}\n")
        lf.flush()
        subprocess.run([str(c) for c in cmd], cwd=str(cwd), stdout=stdout or lf, stderr=lf,
                       timeout=timeout, env=env or tool_env(), check=True)


def _resolve(value, default: Path) -> Path:
    path = Path(value) if value else default
    return (path if path.is_absolute() else ROOT / path).resolve()


@dataclass
class Document:
    """One staged repository: its tree, scoring tokens and native ingest output."""

    key: str
    root: Path
    tokens: RepoTokens
    meta: dict = field(default_factory=dict)


class NativeCloneDetector(Detector):
    """Base class: staging, caching, failure dispositions and coverage scoring."""

    family = "clone"
    #: File extensions staged for the tool.
    extensions: frozenset[str] = frozenset()
    skip_dirs: frozenset[str] = SKIP_DIRS
    #: Per-file size cap applied while staging (``None`` = no cap).
    stage_max_bytes: int | None = None

    def __init__(self, store, cfg):
        super().__init__(store, cfg)
        clone = cfg["evaluate"]["clone"]
        data_root = cfg.path("data_root")
        tools = os.environ.get("LB_TOOLS_DIR") or clone.get("tools_dir")
        self.tool_dir = _resolve(tools, data_root / "tools") / self.name
        base = _resolve(clone.get("work_dir"), data_root / "work" / "clone") / self.name
        self.worker = int(os.environ.get("LB_WORKER", "0"))
        self.docs_dir = base / "docs"
        self.work = base / f"w{self.worker}"
        self.timeout = int(clone.get("timeout_s", 1800))
        self.mode = clone.get("coverage", "directional_query")
        self.max_bytes = int(clone["java_max_file_bytes"])
        self.opts = dict(clone.get(self.name) or {})
        self._docs: dict[str, Document | Unavailable] = {}
        self._ready = False

    # -- tool lifecycle ---------------------------------------------------------
    def required(self) -> list[Path]:
        """Native files that must exist under the tools directory."""
        return []

    def install(self) -> None:
        """Create private per-worker tool state (copies, patched configs)."""

    def ensure_ready(self) -> None:
        if self._ready:
            return
        missing = [p for p in self.required() if not p.exists()]
        if missing:
            raise RuntimeError(f"{self.name}: missing {missing[0]}; run scripts/setup_detectors.sh")
        self.work.mkdir(parents=True, exist_ok=True)
        self.install()
        self._ready = True

    def prepare(self, keys: list[str]) -> None:
        self.ensure_ready()

    # -- documents --------------------------------------------------------------
    def scorer_language(self, key: str) -> str:
        lang = SCORER_LANGUAGE.get(self.store.language(key))
        if lang is None:
            raise Unavailable(f"unsupported input language: {self.store.language(key)}")
        return lang

    def document(self, key: str) -> Document:
        if key not in self._docs:
            try:
                self._docs[key] = self._build(key)
            except Unavailable as exc:
                self._docs[key] = exc
        doc = self._docs[key]
        if isinstance(doc, Unavailable):
            raise doc
        return doc

    def _build(self, key: str) -> Document:
        src = self.store.path(key)
        files = select_files(src, self.extensions, self.skip_dirs, self.stage_max_bytes)
        root = stage(src, self.docs_dir, key, files).resolve()
        lang = self.scorer_language(key)
        doc = Document(key, root, RepoTokens(root, lang, max_bytes=self.max_bytes))
        out = self.work / "native" / root.name
        out.mkdir(parents=True, exist_ok=True)
        done = out / "meta.json"
        if done.is_file():
            doc.meta = json.loads(done.read_text())
            return doc
        try:
            doc.meta = self.ingest(doc, out)
        except subprocess.TimeoutExpired as exc:
            raise Unavailable("timeout during native ingest") from exc
        except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
            raise Unavailable(f"execution failure during native ingest: {exc}") from exc
        except NativeOutputError as exc:
            raise Unavailable(f"parse failure during native ingest: {exc}") from exc
        done.write_text(json.dumps(doc.meta))
        return doc

    def ingest(self, doc: Document, out: Path) -> dict:
        """Per-repository native preprocessing into ``out``; returns JSON-able metadata."""
        return {}

    # -- scoring ----------------------------------------------------------------
    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        """Native region pairs ``(path, start, end, path, start, end)`` for one pair."""
        raise NotImplementedError

    def similarity(self, query: str, candidate: str) -> float:
        if not self.applicable(query, candidate):
            raise Unavailable("unsupported input language")
        self.ensure_ready()
        q, c = self.document(query), self.document(candidate)
        run_dir = self.work / "run"
        shutil.rmtree(run_dir, ignore_errors=True)
        run_dir.mkdir(parents=True)
        try:
            pairs = self.detect(q, c, run_dir)
        except subprocess.TimeoutExpired as exc:
            raise Unavailable("timeout") from exc
        except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
            raise Unavailable(f"execution failure: {exc}") from exc
        except NativeOutputError as exc:
            raise Unavailable(f"parse failure: {exc}") from exc
        return coverage(pairs, q.tokens, c.tokens, mode=self.mode, max_bytes=self.max_bytes)
