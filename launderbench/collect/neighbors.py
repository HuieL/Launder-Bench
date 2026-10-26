"""Discover measured same-domain reference repositories for a source (App. A.4).

The source's GitHub topics and description become domain queries; the top
search results are cloned and *measured* against the source with TF-IDF over
the source corpus (search rank is never trusted as evidence). Name collisions
and candidates at or above the copy threshold are forks, mirrors or re-uploads
of the source and are rejected; the most similar survivors are kept. The
references are empirical controls, not certificates of independence.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

from ..config import Config
from ..detectors.base import RepoStore
from ..detectors.lexical import Tfidf
from ..repo_io import Layout, load_sources

_STOPWORDS = frozenset("""a an and the of for to in on with by from at as is are be this that it its your our
using use used based simple library framework tool tools python java project projects implementation""".split())


def _github(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def domain_queries(meta: dict, repo_id: str) -> list[str]:
    words = [t.replace("-", " ") for t in (meta.get("topics") or [])[:6]]
    words += [w for w in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}", (meta.get("description") or "").lower())
              if w not in _STOPWORDS]
    if not words:
        words = [w for w in re.split(r"[-_.]", repo_id.lower()) if w not in _STOPWORDS and len(w) > 2]
    words = list(dict.fromkeys(words))[:6]
    lang = meta.get("language") or "Python"
    return [f"{' '.join(chunk)} language:{lang}" for chunk in (words[:3], words[3:6]) if chunk]


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def discover(cfg: Config, source_id: str, url: str) -> list[dict]:
    """Return the kept references for one source, each with its measured similarity."""
    c = cfg["collect"]
    layout = Layout(cfg)
    owner_repo = "/".join(url.rstrip("/").split("/")[-2:])
    meta = _github(f"https://api.github.com/repos/{owner_repo}")
    found: dict[str, dict] = {}
    for query in domain_queries(meta, source_id):
        q = urllib.request.quote(query)
        for item in _github(f"https://api.github.com/search/repositories?q={q}&sort=stars&order=desc&per_page=20")["items"]:
            full = item.get("full_name") or ""
            if full and full.lower() != owner_repo.lower() and not item.get("fork") and not item.get("archived"):
                found.setdefault(full, {"id": full.split("/")[-1], "url": item["clone_url"].removesuffix(".git"),
                                        "stars": item.get("stargazers_count") or 0})
    candidates = sorted(found.values(), key=lambda x: -x["stars"])[: int(c["search_candidates"])]

    staged = {}
    for cand in candidates:
        dest = layout.root / "neighbor_candidates" / cand["id"]
        if not dest.is_dir():
            if subprocess.run(["git", "clone", "-q", "--depth", "1", cand["url"], str(dest)],
                              capture_output=True).returncode != 0:
                continue
            cand["commit"] = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                                            capture_output=True, text=True).stdout.strip()
        staged[cand["id"]] = dest

    store = RepoStore(layout, artifacts=staged)
    tfidf = Tfidf(store, cfg)
    tfidf.prepare([s.source_id for s in load_sources(cfg)] + list(staged))
    sims = {cid: tfidf.similarity(source_id, cid) for cid in staged}
    kept = []
    for cand in sorted((c_ for c_ in candidates if c_["id"] in sims), key=lambda x: -sims[x["id"]]):
        sim = sims[cand["id"]]
        collides = c["reject_name_collision"] and _normalize(cand["id"]) == _normalize(source_id)
        if collides or sim >= float(c["copy_similarity"]):
            continue
        kept.append({**cand, "sim_to_source": round(sim, 4)})
        if len(kept) == int(c["neighbors_per_source"]):
            break
    return kept
