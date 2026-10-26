"""SourcererCC: file-level token-bag clone detection.

The upstream file-level tokenizer bags the files of the repository's language;
the index holds both repositories and only query files are searched. A clone
pair is a whole query file matched to a whole candidate file.
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
import zipfile
from pathlib import Path

from ..coverage import LANGUAGE_EXTS
from .common import Document, NativeCloneDetector, NativeOutputError, java_bin, run

STAGED_EXTENSIONS = frozenset({".py", ".js", ".mjs", ".cjs", ".java", ".kt", ".go", ".ts", ".rs",
                               ".c", ".cc", ".cpp", ".h", ".rb"})

TOKENIZER_CONFIG = """[Main]
N_PROCESSES = 1
PROJECTS_BATCH = 1
FILE_projects_list = projects-list.txt
[Folders/Files]
PATH_stats_file_folder = files_stats
PATH_bookkeeping_proj_folder = bookkeeping_projs
PATH_tokens_file_folder = files_tokens
PATH_logs = logs
[Language]
separators = ; . [ ] ( ) ~ ! - + & * / %% < > & ^ | ? {{ }} = # , \\ : $ " ' `
comment_inline = {inline}
comment_open_tag = {open}
comment_close_tag = {close}
File_extensions = {exts}
[Config]
init_file_id = 1
init_proj_id = 1
proj_id_flag = 1
[Tokens]
"""

CLONE_DETECTOR_ITEMS = ("dist", "lib", "res", "sourcerer-cc.properties", "execute.sh", "preparequery.sh",
                        "replacenodeprefix.sh", "move-index.sh", "unevensplit.py")
INDEX_DIRS = ("index", "fwdindex", "gtpmindex", "backup_gtpm", "output", "query")


class SourcererCC(NativeCloneDetector):
    name = "sourcerercc"
    languages = frozenset({"python", "js", "java"})
    extensions = STAGED_EXTENSIONS
    #: SourcererCC drops candidates whose id >= the query id, so query files carry larger ids.
    QUERY_ID_OFFSET = 10_000_000

    def required(self) -> list[Path]:
        return [self.tool_dir / "tokenizers/file-level/tokenizer.py",
                self.tool_dir / "clone-detector/dist/indexbased.SearchManager.jar"]

    def install(self) -> None:
        self.tok = self.work / "tool/tokenizers/file-level"
        self.cd = self.work / "tool/clone-detector"
        if not self.cd.is_dir():
            shutil.copytree(self.tool_dir / "tokenizers/file-level", self.tok,
                            ignore=shutil.ignore_patterns("files_*", "bookkeeping_projs", "logs", "db-importer",
                                                          "tokenizer-sample-input.*", "blocks.file"))
            for item in CLONE_DETECTOR_ITEMS:
                src, dst = self.tool_dir / "clone-detector" / item, self.cd / item
                dst.parent.mkdir(parents=True, exist_ok=True)
                (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
            (self.cd / "input/dataset").mkdir(parents=True)
        prop = self.cd / "sourcerer-cc.properties"
        min_tokens = int(self.opts.get("min_tokens", 5))
        prop.write_text(re.sub(r"(?m)^MIN_TOKENS=.*$", f"MIN_TOKENS={min_tokens}", prop.read_text()))

    def ingest(self, doc: Document, out: Path) -> dict:
        exts = LANGUAGE_EXTS[doc.tokens.language]
        files = [p for p in sorted(doc.root.rglob("*")) if p.is_file() and p.suffix.lower() in exts]
        zpath = out / "doc.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, str(p.relative_to(doc.root)))
        for d in ("files_tokens", "files_stats", "bookkeeping_projs", "logs"):
            shutil.rmtree(self.tok / d, ignore_errors=True)
        python = doc.tokens.language == "python"
        (self.tok / "config.ini").write_text(TOKENIZER_CONFIG.format(
            inline="#" if python else "//", open='"""' if python else "/*", close='"""' if python else "*/",
            exts=" ".join(exts)))
        (self.tok / "projects-list.txt").write_text(f"{zpath}\n")
        run([sys.executable, "tokenizer.py", "zip"], self.tok, out / "tokenize.log", self.timeout)
        tokens = b"".join(p.read_bytes() for p in sorted((self.tok / "files_tokens").glob("*")))
        (out / "tokens.txt").write_bytes(tokens)
        mapping: dict[str, list] = {}
        for stats in sorted((self.tok / "files_stats").glob("*")):
            for row in csv.reader(stats.read_text(errors="replace").splitlines()):
                if len(row) >= 9:
                    inner = row[2].split(str(zpath), 1)[-1].lstrip("/") if str(zpath) in row[2] else row[2]
                    mapping[row[1]] = [str(doc.root / inner), int(row[6])]
        zpath.unlink(missing_ok=True)
        if files and not mapping:
            raise RuntimeError("SourcererCC tokenizer produced no files")
        return {"tokens": str(out / "tokens.txt"), "files": mapping}

    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        lines = []
        for doc, proj, offset in ((query, "1", self.QUERY_ID_OFFSET), (candidate, "2", 0)):
            for raw in Path(doc.meta["tokens"]).read_text(errors="replace").splitlines():
                parts = raw.split(",", 2)
                if len(parts) == 3:
                    lines.append(f"{proj},{int(parts[1]) + offset},{parts[2]}")
        cd = self.cd
        for d in INDEX_DIRS:
            shutil.rmtree(cd / d, ignore_errors=True)
        for d in cd.glob("NODE_*"):
            shutil.rmtree(d, ignore_errors=True)
        (cd / "input/dataset/blocks.file").write_text("\n".join(lines) + "\n")
        threshold = str(self.opts.get("threshold", 7))
        java = [java_bin(11), f"-Dproperties.rootDir={cd}/",
                f"-Dproperties.location={cd}/NODE_1/sourcerer-cc.properties",
                f"-Dlog4j.configurationFile={cd}/NODE_1/log4j2.xml",
                "-Xms256m", f"-Xmx{self.opts.get('xmx', '3g')}", "-jar",
                str(cd / "dist/indexbased.SearchManager.jar")]
        (cd / "search_metadata.txt").write_text("1\n")
        log = run_dir / "tool.log"
        for step in (["bash", "execute.sh", "1"], java + ["init", threshold], java + ["index", threshold],
                     ["bash", "move-index.sh"], ["bash", "execute.sh", "1"]):
            run(step, cd, log, self.timeout)
        (cd / "NODE_1/query/query_1.file").write_text("".join(f"{l}\n" for l in lines if l.startswith("1,")))
        run(java + ["search", threshold], cd, log, self.timeout)
        outputs = sorted(cd.glob(f"NODE_*/output{threshold}.0/query_*"))
        if not outputs:
            raise NativeOutputError("no native query output (missing output is not a no-match)")
        files = {"1": query.meta["files"], "2": candidate.meta["files"]}
        pairs = []
        for path in outputs:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                r = line.strip().split(",")
                if len(r) != 4 or r[0] not in files or r[2] not in files:
                    raise NativeOutputError(f"malformed clone record: {line!r}")
                fa = files[r[0]].get(str(int(r[1]) - (self.QUERY_ID_OFFSET if r[0] == "1" else 0)))
                fb = files[r[2]].get(str(int(r[3]) - (self.QUERY_ID_OFFSET if r[2] == "1" else 0)))
                if not fa or not fb:
                    raise NativeOutputError("clone references an unknown file id")
                pairs.append((fa[0], 1, fa[1], fb[0], 1, fb[1]))
        return pairs
