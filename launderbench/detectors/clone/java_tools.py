"""Java-only, method-level clone detectors: StoneDetector, TACC and Oreo.

Each repository's eligible ``.java`` files (at most ``java_max_file_bytes``)
are staged once, before any comparison, so directory names cannot shrink the
coverage denominator. A pair is run on copies of the two staged trees placed
side by side; native paths are mapped back to the staged trees and every line
range is validated.
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .common import (Document, NativeCloneDetector, NativeOutputError, java_bin, java_home, run,
                     tool_env)

JAVA_SKIP_DIRS = frozenset({".git", ".hg", "node_modules", "venv", ".venv", "__pycache__", "build", "target",
                            "out", ".gradle", ".idea", "dist", ".cache"})


def read_coordinate_pairs(lines, *, allow_diagnostics: bool = False) -> list:
    """Six-column native rows ``path,start,end,path,start,end``."""
    pairs = []
    for row in csv.reader(lines):
        if not row or not any(f.strip() for f in row):
            continue
        if allow_diagnostics and len(row) == 1 and not row[0].startswith("/"):
            continue        # StoneDetector prints progress messages on the clone stream
        if len(row) != 6:
            raise NativeOutputError(f"malformed six-column clone row: {row!r}")
        try:
            pairs.append((row[0], int(row[1]), int(row[2]), row[3], int(row[4]), int(row[5])))
        except ValueError as exc:
            raise NativeOutputError(f"malformed clone coordinates: {row!r}") from exc
    return pairs


class JavaCloneDetector(NativeCloneDetector):
    languages = frozenset({"java"})
    extensions = frozenset({".java"})
    skip_dirs = JAVA_SKIP_DIRS

    def __init__(self, store, cfg):
        super().__init__(store, cfg)
        self.stage_max_bytes = self.max_bytes

    def pair_input(self, query: Document, candidate: Document, run_dir: Path,
                   names: tuple[str, str] = ("1_A", "2_B")) -> dict[Path, Path]:
        """Copy both staged trees under ``run_dir/in``; returns {input dir: staged root}."""
        roots = {}
        for doc, name in zip((query, candidate), names):
            dst = run_dir / "in" / name
            shutil.copytree(doc.root, dst)
            roots[dst] = doc.root
        return roots

    @staticmethod
    def map_back(pairs: list, roots: dict[Path, Path]) -> list:
        mapped: dict[str, str] = {}
        n_lines: dict[str, int] = {}

        def resolve(path: str) -> str:
            if path not in mapped:
                for src, dst in roots.items():
                    prefix = f"{src}{os.sep}"
                    if path.startswith(prefix):
                        target = dst / path[len(prefix):]
                        break
                else:
                    raise NativeOutputError(f"unmapped native path: {path!r}")
                resolved = target.resolve()
                if not any(resolved.is_relative_to(d) for d in roots.values()):
                    raise NativeOutputError(f"native path escapes staged input: {path!r}")
                if not resolved.is_file():
                    raise NativeOutputError(f"native path references a missing file: {path!r}")
                mapped[path] = str(target)
                with resolved.open(errors="replace") as fh:
                    n_lines[str(target)] = sum(1 for _ in fh)
            return mapped[path]

        out = []
        for p1, s1, e1, p2, s2, e2 in pairs:
            q1, q2 = resolve(p1), resolve(p2)
            for path, start, end in ((q1, s1, e1), (q2, s2, e2)):
                if start < 1 or end < start or end > n_lines[path]:
                    raise NativeOutputError(f"invalid one-based line range {path}:{start}-{end}")
            out.append((q1, s1, e1, q2, s2, e2))
        return out


class StoneDetector(JavaCloneDetector):
    """LCS over dominator-tree paths; settings in the tool's ``config/default.properties``."""

    name = "stonedetector"

    def jar(self) -> Path:
        jars = sorted((self.tool_dir / "build/libs").glob("*.jar"))
        if not jars:
            raise RuntimeError(f"{self.name}: no jar under {self.tool_dir}/build/libs; run scripts/setup_detectors.sh")
        return jars[0]

    def required(self) -> list[Path]:
        return [self.tool_dir / "config/default.properties", self.jar()]

    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        roots = self.pair_input(query, candidate, run_dir)
        raw = run_dir / "raw.csv"
        with open(raw, "w") as out:
            run([java_bin(11), "-Xms1G", f"-Xmx{self.opts.get('xmx', '8g')}", "-jar", self.jar(), "-x",
                 f"--directory={run_dir / 'in'}", f"--error-file={run_dir / 'errors.txt'}"],
                self.tool_dir, run_dir / "tool.log", self.timeout, env=tool_env(11), stdout=out)
        with open(raw, errors="replace") as fh:
            pairs = read_coordinate_pairs(fh, allow_diagnostics=True)
        return self.map_back(pairs, roots)


class TACC(JavaCloneDetector):
    """Token and AST verification on whole files (TXL preprocessing).

    TACC assigns function ids through an unsynchronized static counter, so each
    comparison runs one native thread; parallelism comes from separate JVMs
    (``LB_WORKER``), each with a private copy of the tool directory.
    """

    name = "tacc"
    native_threads = 1

    def required(self) -> list[Path]:
        return [self.tool_dir / "TACC.jar", self.tool_dir / "txl"]

    def install(self) -> None:
        if shutil.which("txl") is None:
            raise RuntimeError("tacc: the txl executable is not on PATH")
        self.root = self.work / "tool"
        if not (self.root / "TACC.jar").is_file():
            shutil.rmtree(self.root, ignore_errors=True)
            shutil.copytree(self.tool_dir, self.root, ignore=shutil.ignore_patterns("IMG", ".git"))

    @staticmethod
    def read_outputs(out: Path) -> list:
        units: dict[int, tuple] = {}
        with (out / "allFunctionMap.csv").open() as fh:
            for row in csv.reader(fh):
                if not row:
                    continue
                if len(row) != 4:
                    raise NativeOutputError("malformed function map row")
                unit = int(row[0])
                if unit in units:
                    raise NativeOutputError("duplicate function id")
                units[unit] = (row[1], int(row[2]), int(row[3]))
        pairs = []
        for path in sorted(out.glob("*.csv")):
            if path.name == "allFunctionMap.csv":
                continue
            with path.open() as fh:
                for row in csv.reader(fh):
                    if not row:
                        continue
                    if len(row) != 2:
                        raise NativeOutputError("malformed clone-pair row")
                    try:
                        pairs.append((*units[int(row[0])], *units[int(row[1])]))
                    except KeyError as exc:
                        raise NativeOutputError("clone references an unknown function id") from exc
        return pairs

    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        roots = self.pair_input(query, candidate, run_dir, ("A", "B"))
        out = run_dir / "out"
        out.mkdir()
        run([java_bin(11), f"-Xmx{self.opts.get('xmx', '3g')}", "-jar", self.root / "TACC.jar",
             "-input", f"{run_dir / 'in'}/", "-output", f"{out}/", "-N", self.opts.get("n_lines", 3),
             "-thread", self.native_threads, "-partition", self.opts.get("partition", 10)],
            self.root, run_dir / "tool.log", self.timeout, stdout=subprocess.DEVNULL)
        if not (out / "allFunctionMap.csv").is_file():
            raise NativeOutputError("no allFunctionMap.csv")
        return self.map_back(self.read_outputs(out), roots)


PREDICTOR_PATCHES = [
    ("import keras\n",
     "import keras\nimport tensorflow as tf\nfrom keras import backend as K\n"
     "K.set_session(tf.Session(config=tf.ConfigProto(intra_op_parallelism_threads=1, "
     "inter_op_parallelism_threads=1)))\n"),
    ("    def predict_clones(self, array, clone_type):\n        try:",
     "    def predict_clones(self, array, clone_type):\n        if not array:\n            return\n        try:"),
    ("                predictions = np.zeros_like(pred)",
     "                if not np.isfinite(pred).all():\n                    raise ValueError(\"Nonfinite Oreo prediction\")\n"
     "                predictions = np.zeros_like(pred)"),
    ("        except Exception:\n            print(sys.exc_info()[0])",
     "        except Exception:\n            raise"),
    ("            status = self.processCandidateFiles()\n",
     "            status = self.processCandidateFiles()\n"
     "            if status == self.CONTINUE:\n                time.sleep(0.05)\n"),
]


class Oreo(JavaCloneDetector):
    """Method metrics + SourcererCC-style candidate search + the released Keras classifier.

    Four ``Predictor.py`` processes (Python 3.6, TensorFlow 1.5) serve the
    classifier on a per-worker port block. Runtime-only adjustments to the
    private copy: single-threaded TensorFlow sessions, predictor exceptions are
    raised instead of printed, short idle polling, and plain file logging.
    """

    name = "oreo"

    def required(self) -> list[Path]:
        return [self.tool_dir / "oreo/java-parser/dist/metricCalculator.jar",
                self.tool_dir / "oreo/clone-detector/dist/indexbased.SearchManager.jar",
                self.tool_dir / "oreo/ml_model", Path(self.python())]

    def python(self) -> str:
        return os.environ.get("LB_OREO_PYTHON") or self.opts.get("python") or str(self.tool_dir / "venv/bin/python")

    def ports(self) -> range:
        lo = int(self.opts.get("base_port", 9900)) + 4 * self.worker
        return range(lo, lo + 4)

    def install(self) -> None:
        self.root = self.work / "tool"
        if (self.root / "clone-detector/dist/indexbased.SearchManager.jar").is_file():
            return
        src = self.tool_dir / "oreo"
        tmp = self.work / "tool.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src / "clone-detector", tmp / "clone-detector",
                        ignore=shutil.ignore_patterns("NODE_*", "index", "fwdindex", "gtpmindex", "backup_gtpm",
                                                      "SCC_LOGS", "Log_*", "test", "backup_output", "*index"))
        for p in (tmp / "clone-detector/input/dataset").glob("*"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        shutil.copytree(src / "java-parser", tmp / "java-parser")
        shutil.copytree(src / "ml_model", tmp / "ml_model")
        scripts = tmp / "python_scripts"
        scripts.mkdir()
        for p in (src / "python_scripts").iterdir():
            if p.suffix in (".py", ".sh", ".txt") and not p.name.startswith("out_"):
                shutil.copy2(p, scripts / p.name)
        shutil.copytree(src / "python_scripts/dependencies", scripts / "dependencies")
        prop = tmp / "clone-detector/sourcerer-cc.properties"
        ports = self.ports()
        prop.write_text(prop.read_text().replace("START_PORT=9900", f"START_PORT={ports[0]}")
                        .replace("END_PORT=9903", f"END_PORT={ports[-1]}"))
        predictor = scripts / "Predictor.py"
        source = predictor.read_text()
        for old, new in PREDICTOR_PATCHES:
            if source.count(old) != 1:
                raise RuntimeError(f"oreo: unrecognized Predictor.py source near {old[:40]!r}")
            source = source.replace(old, new)
        predictor.write_text(source)
        log4j = tmp / "clone-detector/res/log4j2.xml"
        tree = ET.parse(log4j)
        for appender in tree.getroot().findall("./Appenders/RollingFile"):
            appender.tag = "File"
            appender.attrib.pop("filePattern", None)
            for policy in list(appender):
                if policy.tag in ("Policies", "DefaultRolloverStrategy"):
                    appender.remove(policy)
        tree.write(log4j, encoding="unicode")
        tmp.rename(self.root)

    def _finish_idle_ports(self) -> None:
        """SearchManager writes FINISHED_JOB only for ports that received candidates."""
        for port in self.ports():
            directory = self.root / "results/candidates" / str(port)
            listing = directory / "candidatesList.txt"
            if listing.exists():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            sentinel = directory / "empty_finished.txt"
            sentinel.write_text("FINISHED_JOB\n")
            listing.with_suffix(".tmp").write_text(f"{sentinel.resolve()}\n")
            listing.with_suffix(".tmp").replace(listing)

    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        roots = self.pair_input(query, candidate, run_dir)
        a_in, b_in = list(roots)
        oreo = self.root
        scripts, cd = oreo / "python_scripts", oreo / "clone-detector"
        log = run_dir / "tool.log"
        for d in ("1_metric_output", "output"):
            shutil.rmtree(scripts / d, ignore_errors=True)
        (scripts / "output").mkdir()
        (scripts / "output/1.txt").write_text(f"{a_in}\n{b_in}\n")
        run([java_bin(11), f"-Xmx{self.opts.get('metrics_xmx', '6g')}", "-Xss8m", "-jar",
             "../java-parser/dist/metricCalculator.jar", scripts / "output/1.txt", "dir"],
            scripts, log, self.timeout, env=tool_env(11), stdout=subprocess.DEVNULL)
        metrics = scripts / "1_metric_output/mlcc_input.file"
        if not metrics.exists():
            raise NativeOutputError("metric calculation produced no mlcc_input.file")
        for d in ("index", "fwdindex", "gtpmindex", "backup_gtpm", "SCC_LOGS", "test", "input/dataset/oldData"):
            shutil.rmtree(cd / d, ignore_errors=True)
        for d in [*cd.glob("NODE_*"), *cd.glob("*index")]:
            shutil.rmtree(d, ignore_errors=True)
        for f in [*cd.glob("Log_*"), cd / "scriptinator_metadata.scc"]:
            f.unlink(missing_ok=True)
        dataset = cd / "input/dataset"
        dataset.mkdir(parents=True, exist_ok=True)
        for p in dataset.glob("*"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        shutil.copyfile(metrics, dataset / "blocks.file")
        shutil.rmtree(oreo / "results", ignore_errors=True)
        (oreo / "results/candidates").mkdir(parents=True)
        (oreo / "results/predictions").mkdir(parents=True)
        errors = [open(run_dir / f"predictor_{port}.err", "w") for port in self.ports()]
        predictors = [subprocess.Popen([self.python(), "Predictor.py", str(port)], cwd=scripts,
                                       stdout=subprocess.DEVNULL, stderr=err)
                      for port, err in zip(self.ports(), errors)]
        try:
            threshold = str(self.opts.get("threshold", 6))
            java8 = java_home(8)
            java = [f"{java8}/bin/java" if java8 else "java", f"-Dproperties.rootDir={cd}/",
                    f"-Dproperties.location={cd}/NODE_1/sourcerer-cc.properties",
                    f"-Dlog4j.configurationFile={cd}/NODE_1/log4j2.xml",
                    "-Xms512m", f"-Xmx{self.opts.get('search_xmx', '3g')}", "-XX:+UseCompressedOops", "-jar",
                    cd / "dist/indexbased.SearchManager.jar"]
            (cd / "search_metadata.txt").write_text("1\n")
            for step in (["bash", "execute.sh", "1"], java + ["init", threshold], java + ["cshard", threshold],
                         ["bash", "move-index.sh"], ["bash", "execute.sh", "1"], java + ["search", threshold]):
                run(step, cd, log, self.timeout, env=tool_env(8), stdout=subprocess.DEVNULL)
            self._finish_idle_ports()
            deadline = time.time() + int(self.opts.get("predictor_timeout_s", 600))
            while any(p.poll() is None for p in predictors) and time.time() < deadline:
                time.sleep(2)
        finally:
            for p in predictors:
                if p.poll() is None:
                    p.kill()
                    p.wait()
            for err in errors:
                err.close()
        if any(p.returncode != 0 for p in predictors):
            raise RuntimeError(f"Oreo predictors failed or timed out: {[p.returncode for p in predictors]}")
        pairs = []
        for path in sorted((oreo / "results/predictions").glob("clonepairs_*.txt")):
            with open(path, errors="replace") as fh:
                pairs.extend(read_coordinate_pairs(fh))
        return self.map_back(pairs, roots)
