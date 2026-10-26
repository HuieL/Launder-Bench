"""MSCCD: multi-granularity token-bag clone detection with ANTLR tokenizers.

Python, JavaScript and Java files are tokenized with their ANTLR grammars,
the per-repository token bags are merged under distinct project ids and
MSCCD's detector runs over the merged bags. MSCCD builds token frequencies
over the bags it is given, so the set of repositories in one detection run is
part of its operating point; this wrapper runs one query--candidate pair per
detection.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import time
import zipfile
from pathlib import Path

from ..base import Unavailable
from .common import Document, NativeCloneDetector, NativeOutputError, java_bin, run, tool_env

TOKENIZER = {"python": "Python3", "javascript": "JavaScript", "java": "Java"}
KEYWORDS = {"python": "grammarDefinations/python3/Python3.reserved",
            "javascript": "grammarDefinations/javascript/javascript.reserved",
            "java": "grammarDefinations/java/Java.reserved"}
EXT_LANGUAGE = {".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
                ".java": "java"}
STAGED_EXTENSIONS = frozenset({".py", ".js", ".mjs", ".cjs", ".java", ".kt", ".go", ".ts", ".rs",
                               ".c", ".cc", ".cpp", ".h", ".rb"})
WORKER_FAILURES = (b"Exception in thread", b"java.lang.OutOfMemoryError", b"err in BufferrdReader",
                   b"java.lang.NullPointerException")
TOKENIZER_APP = "org/nagoya_u/ertl/sa/App.class"


def shorten_poll_interval(jar: Path) -> None:
    """Patch the tokenizer's empty-queue polling constant from 5000 to 50 ms.

    Runtime-only change: the long constant is rewritten in the class file's
    constant pool; anything other than exactly one 5000 constant is refused.
    """
    with zipfile.ZipFile(jar) as zf:
        data = zf.read(TOKENIZER_APP)
        entries = [(item, zf.read(item.filename)) for item in zf.infolist()]
    if data[:4] != b"\xca\xfe\xba\xbe":
        raise ValueError(f"{TOKENIZER_APP} is not a class file")
    out = bytearray(data)
    count = struct.unpack_from(">H", data, 8)[0]
    offset, index, changed = 10, 1, 0
    sizes = {3: 4, 4: 4, 7: 2, 8: 2, 9: 4, 10: 4, 11: 4, 12: 4, 15: 3, 16: 2, 17: 4, 18: 4, 19: 2, 20: 2}
    while index < count:
        tag = data[offset]
        offset += 1
        if tag == 1:
            offset += 2 + struct.unpack_from(">H", data, offset)[0]
        elif tag in (5, 6):
            if tag == 5 and struct.unpack_from(">q", data, offset)[0] == 5000:
                struct.pack_into(">q", out, offset, 50)
                changed += 1
            offset += 8
            index += 1          # long/double constants occupy two pool slots
        elif tag in sizes:
            offset += sizes[tag]
        else:
            raise ValueError(f"unknown constant-pool tag {tag}")
        index += 1
    if changed != 1:
        raise ValueError(f"expected one 5000 ms polling constant, found {changed}")
    tmp = jar.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w") as zf:
        for item, payload in entries:
            zf.writestr(item, bytes(out) if item.filename == TOKENIZER_APP else payload)
    tmp.replace(jar)


def run_tokenizer(cmd, cwd: Path, log: Path, timeout: int, env: dict) -> None:
    """Run a native tokenizer, failing fast when a worker thread dies.

    The tokenizer's queue consumer otherwise waits forever for the dead worker.
    """
    start = time.monotonic()
    with open(log, "a") as out:
        out.write(f"\n$ {' '.join(map(str, cmd))}\n")
        out.flush()
        offset = log.stat().st_size
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), stdout=out, stderr=subprocess.STDOUT,
                                env=env)
        try:
            with open(log, "rb") as reader:
                reader.seek(offset)
                tail = b""
                while True:
                    code = proc.poll()
                    chunk = tail + reader.read()
                    if any(marker in chunk for marker in WORKER_FAILURES[:2]):
                        raise RuntimeError("native tokenizer worker failed; incomplete token bags rejected")
                    tail = chunk[-256:]
                    if code is not None:
                        if code:
                            raise subprocess.CalledProcessError(code, cmd)
                        return
                    if time.monotonic() - start >= timeout:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    time.sleep(0.2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def split_bag(raw: str) -> list[str]:
    parts = raw.rstrip("\n").split("@ @", 8)
    if len(parts) != 9:
        raise NativeOutputError("malformed token bag")
    return parts


class MSCCD(NativeCloneDetector):
    name = "msccd"
    languages = frozenset({"python", "js", "java"})
    extensions = STAGED_EXTENSIONS

    def required(self) -> list[Path]:
        jars = [self.tool_dir / f"tokenizers/{tk}/{tk}_tokenizer.jar" for tk in TOKENIZER.values()]
        return [self.tool_dir / "lib/antlr-4.8-modified.jar", self.tool_dir / "modules/msccd_detector.jar",
                *jars, *(self.tool_dir / kw for kw in KEYWORDS.values())]

    def install(self) -> None:
        self.root = self.work / "tool"
        if self.root.is_dir():
            return
        tmp = self.work / "tool.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        for item in ("lib", "modules/msccd_detector.jar", "tokenizers", "grammarDefinations"):
            src, dst = self.tool_dir / item, tmp / item
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.g4", "*.java", "src"))
            else:
                shutil.copy2(src, dst)
        if self.opts.get("fast_polling", True):
            for tk in TOKENIZER.values():
                shorten_poll_interval(tmp / f"tokenizers/{tk}/{tk}_tokenizer.jar")
        tmp.rename(self.root)

    def _hostile(self, path: Path) -> bool:
        """Minified bundles and generated files that stall the ANTLR parsers."""
        try:
            if path.stat().st_size > int(self.opts.get("max_file_bytes", 300_000)):
                return True
            limit = int(self.opts.get("max_line_bytes", 2_000))
            with open(path, "rb") as fh:
                return any(len(line) > limit for line in fh)
        except OSError:
            return True

    def ingest(self, doc: Document, out: Path) -> dict:
        min_tokens = int(self.opts.get("min_tokens", 20))
        jdk = {**{"python": 11, "javascript": 11, "java": 25}, **self.opts.get("tokenizer_jdk", {})}
        by_lang: dict[str, list[Path]] = {}
        for path in sorted(p for p in doc.root.rglob("*") if p.is_file()):
            lang = EXT_LANGUAGE.get(path.suffix.lower())
            if lang and not self._hostile(path):
                by_lang.setdefault(lang, []).append(path)
        bags, files = [], []
        for lang, paths in sorted(by_lang.items()):
            tk = TOKENIZER[lang]
            flist, bag_file = out / f"fileList_{lang}.txt", out / f"tokenBags_{lang}"
            flist.write_text("".join(f"0,{p}\n" for p in paths))
            bag_file.unlink(missing_ok=True)
            run_tokenizer([java_bin(jdk[lang]), f"-Xmx{self.opts.get('xmx', '3g')}", "-cp",
                           f"{self.root}/lib/antlr-4.8-modified.jar:{self.root}/tokenizers/{tk}/{tk}_tokenizer.jar",
                           "org.nagoya_u.ertl.sa.App", "1", min_tokens, flist, self.root / KEYWORDS[lang],
                           bag_file, "2"], self.root, out / "tokenize.log", self.timeout, tool_env())
            if not bag_file.is_file():
                raise RuntimeError("native tokenizer produced no bag file")
            base = len(files)
            for raw in bag_file.read_text(errors="replace").splitlines():
                if raw.strip():
                    parts = split_bag(raw)
                    parts[1] = str(int(parts[1]) + base)
                    bags.append("@ @".join(parts))
            files.extend(str(p) for p in paths)
        (out / "tokenBags").write_text("".join(f"{b}\n" for b in bags))
        eligible = sum(int(p[6]) >= min_tokens and int(p[3]) <= int(self.opts.get("max_round", 4))
                       for p in map(split_bag, bags))
        return {"bags": str(out / "tokenBags"), "files": files, "n_eligible_bags": eligible}

    def detect(self, query: Document, candidate: Document, run_dir: Path) -> list:
        for doc in (query, candidate):
            if not doc.meta["n_eligible_bags"]:
                raise Unavailable(f"no eligible units: {doc.key}")
        merged, ranges = run_dir / "tokenBags", {}
        with open(merged, "w") as fh:
            for doc, proj in ((query, "0"), (candidate, "1")):
                for raw in Path(doc.meta["bags"]).read_text(errors="replace").splitlines():
                    if not raw.strip():
                        continue
                    parts = split_bag(raw)
                    parts[0] = proj
                    start, end = parts[7].split(": :")[:2]
                    ranges[(proj, int(parts[1]), int(parts[2]))] = (int(start), int(end))
                    fh.write("@ @".join(parts) + "\n")
        dec, log = run_dir / "detection", run_dir / "tool.log"
        dec.mkdir()
        run([java_bin(11), f"-Xmx{self.opts.get('xmx', '3g')}", "-jar", self.root / "modules/msccd_detector.jar",
             dec, merged, self.opts.get("min_tokens", 20), self.opts.get("threshold", 0.7),
             self.opts.get("threads", 2), self.opts.get("max_round", 4)], self.root, log, self.timeout)
        # Native worker exceptions can leave exit status 0.
        if any(marker in log.read_bytes() for marker in WORKER_FAILURES):
            raise RuntimeError("native MSCCD reported an internal execution failure")
        pairs_file = dec / "pairs.file"
        if not pairs_file.is_file():
            raise NativeOutputError("no native pairs.file (missing output is not a no-match)")
        files = {"0": query.meta["files"], "1": candidate.meta["files"]}
        pairs = []
        for line in pairs_file.read_text(errors="replace").splitlines():
            try:
                (p1, f1, b1), (p2, f2, b2) = json.loads(line)
            except (ValueError, TypeError) as exc:
                raise NativeOutputError(f"malformed clone record: {line!r}") from exc
            r1, r2 = ranges.get((str(p1), f1, b1)), ranges.get((str(p2), f2, b2))
            if r1 is None or r2 is None:
                raise NativeOutputError("clone references an unknown token bag")
            pairs.append((files[str(p1)][f1], r1[0], r1[1], files[str(p2)][f2], r2[0], r2[1]))
        return pairs
