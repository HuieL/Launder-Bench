"""Clone the pinned source and reference repositories from the manifests."""
from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import Config
from ..repo_io import Layout, load_neighbors, load_sources


def clone_pinned(url: str, commit: str, dest: Path, timeout: int = 1800) -> bool:
    """Fetch exactly ``commit`` (shallow) into ``dest``; existing clones are kept."""
    if dest.is_dir() and any(dest.iterdir()):
        return True
    dest.mkdir(parents=True, exist_ok=True)
    steps = [["git", "init", "-q"], ["git", "remote", "add", "origin", url],
             ["git", "fetch", "-q", "--depth", "1", "origin", commit], ["git", "checkout", "-q", "FETCH_HEAD"]]
    for cmd in steps:
        if subprocess.run(cmd, cwd=dest, capture_output=True, timeout=timeout).returncode != 0:
            shutil.rmtree(dest, ignore_errors=True)
            return False
    shutil.rmtree(dest / ".git", ignore_errors=True)
    return True


def clone_all(cfg: Config, *, neighbors: bool = True, workers: int = 4) -> dict[str, list[str]]:
    layout = Layout(cfg)
    jobs = [(s.url, s.commit, layout.source(s.source_id)) for s in load_sources(cfg)]
    if neighbors:
        seen = set()
        for rows in load_neighbors(cfg).values():
            for n in rows:
                if n.neighbor_id not in seen:
                    seen.add(n.neighbor_id)
                    jobs.append((n.url, n.commit, layout.neighbor(n.neighbor_id)))
    with ThreadPoolExecutor(workers) as pool:
        ok = list(pool.map(lambda j: clone_pinned(*j), jobs))
    failed = [str(j[2].name) for j, good in zip(jobs, ok) if not good]
    print(f"cloned {len(jobs) - len(failed)}/{len(jobs)} repositories", flush=True)
    return {"failed": failed}
