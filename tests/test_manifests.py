from launderbench.config import load_config
from launderbench.repo_io import load_neighbors, load_sources


def test_release_manifest_counts():
    cfg = load_config()
    sources = load_sources(cfg)
    assert len(sources) == 282
    assert sum(s.language == "python" for s in sources) == 199
    assert sum(s.language == "java" for s in sources) == 83
    assert sum(s.attribution_anchor for s in sources) == 229
    refs = load_neighbors(cfg)
    assert sum(len(v) for v in refs.values()) == 1244
    assert all(n.sim_to_source < cfg["collect"]["copy_similarity"] for v in refs.values() for n in v)
    assert all(len(refs.get(s.source_id, [])) == 5 for s in sources if s.attribution_anchor)
