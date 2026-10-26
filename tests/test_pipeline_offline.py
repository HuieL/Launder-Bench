"""Task construction and evaluation on a tiny synthetic corpus (no network, no agent)."""
import json

from launderbench.config import load_config
from launderbench.evaluation.run import run
from launderbench.tasks.build import build

TEXT = {
    "s0": "def parse_token(raw):\n    return raw.split('.')\n",
    "s1": "def render_page(tpl, ctx):\n    return tpl.format(**ctx)\n",
    "s2": "def resize_image(img, w, h):\n    return img.resize((w, h))\n",
    "s3": "class Queue:\n    def push(self, x):\n        self.items.append(x)\n",
}


def _repo(path, text):
    path.mkdir(parents=True)
    (path / "main.py").write_text(text)


def test_build_and_evaluate(tmp_path):
    data = tmp_path / "data"
    (tmp_path / "sources.tsv").write_text(
        "source_id\tlanguage\turl\tcommit\tsnapshot_date\tattribution_anchor\n"
        + "".join(f"{s}\tpython\thttps://example.org/{s}\tabc\t2024-01-01\t1\n" for s in TEXT))
    rows = ["source_id\tneighbor_id\turl\tcommit\tsim_to_source"]
    for s in TEXT:
        for k in range(2):
            rows.append(f"{s}\t{s}_ref{k}\thttps://example.org/{s}_ref{k}\tabc\t0.1")
            _repo(data / "neighbors" / f"{s}_ref{k}", TEXT[s].replace("def ", f"def ref{k}_"))
    (tmp_path / "neighbors.tsv").write_text("\n".join(rows) + "\n")
    for s, text in TEXT.items():
        _repo(data / "sources" / s, text)
        for recipe in ("full_contract", "external_vocabulary"):
            work = data / "rewrites" / s / "py-to-js" / recipe
            _repo(work / "repo", text.replace("def ", "def x_"))
            (work / "record.json").write_text(json.dumps(
                {"source": s, "axis": "py->js", "recipe": recipe, "composed": True,
                 "verification": {"verified": True}}))

    cfg = load_config(overrides=[f"paths.sources_manifest={tmp_path / 'sources.tsv'}",
                                 f"paths.neighbors_manifest={tmp_path / 'neighbors.tsv'}",
                                 f"paths.data_root={data}",
                                 "tasks.attribution_candidates=4", "tasks.attribution_requires_neighbors=2",
                                 "tasks.pair_per_source=2"])
    stats = build(cfg)
    assert stats["pair"] == 8 and stats["attribution"] == 4
    summary = run(cfg, ["tfidf", "token_jaccard"])
    for name in ("tfidf", "token_jaccard"):
        pw = summary[name]["pairwise"]
        assert pw["n_pos"] == 8 and pw["n_neg"] == 16
        assert summary[name]["attribution"]["n"] == 4
