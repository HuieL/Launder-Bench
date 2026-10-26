# Launder-Bench

**Can repository-level agentic code laundering be detected?**

Launder-Bench evaluates whether provenance survives when a coding agent reconstructs a real repository from
behavioral specifications with the source hidden, while preserving its tested behavior. This repository contains
the complete pipeline: source and reference collection, agentic rewriting, behavioral verification, task
construction and detector evaluation. The generated benchmark is released separately on
[Hugging Face](https://huggingface.co/datasets/HuieL/Launder-Bench).

<p align="center"><img src="assets/pipeline.gif" alt="Launder-Bench pipeline" width="100%"></p>
<p align="center"><sub><a href="assets/pipeline.html">Interactive version</a></sub></p>

## Benchmark at a glance

| Component | Size | Role |
| --- | ---: | --- |
| Source repositories | 282 | pinned real projects: 199 Python, 83 Java ([`manifests/sources.tsv`](manifests/sources.tsv)) |
| Same-domain references | 1,244 | measured independent repositories, similarity < 0.35 ([`manifests/neighbors.tsv`](manifests/neighbors.tsv)) |
| **Launder-Pair** | 1,128 | 4 verified rewrites per source, labelled by provenance path |
| **Launder-Attr** | 229 | queries over 20 fixed candidates, attribution with abstention |
| Rewriting axes | 4 | py→js, py→py, java→java, java→js |

<p align="center"><img src="assets/tasks.svg" alt="Launder-Pair and Launder-Attr" width="100%"></p>

A detector scores a repository pair; larger means stronger evidence of shared provenance. Pairwise detection is
reported as AUROC, best F1 and band-calibrated TPR/FPR. Attribution is reported as tie-aware Rank@1 and calibrated
attribution, which also requires the true source's score to exceed its reference band
β(s) = max over the source's references of d(R<sub>s</sub>, N). Inputs a method cannot read are recorded with a reason
and never scored as zero.

## Agentic rewriting

<p align="center"><img src="assets/rewriting.gif" alt="Agentic repository transformation" width="100%"></p>
<p align="center"><sub><a href="assets/rewriting.html">Interactive version</a></sub></p>

Rewrites are produced by Codex CLI 0.144.5 with the GPT-5.6-Sol backbone (GLM-5.3 and DeepSeek-V4.1-Flash for the
backbone ablation), each stage as a separate headless session. The stage prompts in
[`launderbench/rewrite/prompts/`](launderbench/rewrite/prompts) are the ones reproduced in the paper's appendix.
Three recipes are run per source and axis: *full contract*, *external vocabulary* (unit specifications keep only
literals that measured references also contain) and *critic* (surviving source-chosen tokens fed back for up to two
rounds). A rewrite is accepted only if the source harness yields at least 5 successful cases, the rewrite reproduces
at least half of them exactly with overall conformance ≥ 0.5, its conformance adapter stays thin, and its size is
judged against min(original tokens, 11,000).

## Installation

```bash
git clone https://github.com/HuieL/Launder-Bench.git && cd Launder-Bench
pip install -e ".[embeddings,structural,dev]"
```

Rewriting needs the [Codex CLI](https://github.com/openai/codex) and the target toolchains (Node.js, a JDK).
Models are called through their official APIs; set the key for the backbone you use:

```bash
export OPENAI_API_KEY=...        # GPT-5.6-Sol (default)
export ZHIPUAI_API_KEY=...       # GLM-5.3
export DEEPSEEK_API_KEY=...      # DeepSeek-V4.1-Flash
export GITHUB_TOKEN=...          # optional: faster reference discovery
```

## Running the pipeline

Every stage is resumable and writes under `data/`.

```bash
python -m launderbench clone                    # 1. pinned sources and references
python -m launderbench oracle                   # 2. conformance harnesses and golden traces
python -m launderbench rewrite                  # 3. agentic rewriting, 3 recipes x 2 axes per source
python -m launderbench tasks                    # 4. Launder-Pair and Launder-Attr from the verified rewrites
bash scripts/setup_detectors.sh                 #    native clone-detector toolchains
python -m launderbench evaluate                 # 5. all detectors, release tier
python -m launderbench evaluate --tier control  #    random control tier
```

The native clone detectors are fetched from their upstream repositories at pinned commits and need a JDK (TACC also
needs TXL, Oreo a Python 3.6 environment; see the script header). They run pairwise; the paper's SourcererCC and
MSCCD records used recorded multi-document batches, and MSCCD's token frequencies depend on batch membership.

Useful options: `--sources accelerate flask`, `--model glm-5.3`, `--targets js`, `--detectors tfidf unixcoder`, and
`--set key=value` to override any value in [`configs/launderbench.yaml`](configs/launderbench.yaml), which holds every
setting reported in the paper. `python -m launderbench neighbors` rediscovers references; the released set is pinned
in the manifest.

To evaluate the released benchmark without regenerating it, place the Hugging Face release under `data/` and run
the `clone` and `evaluate` stages.

## Adding a detector

Subclass `Detector` and register it in [`launderbench/detectors/__init__.py`](launderbench/detectors/__init__.py):

```python
from launderbench.detectors.base import Detector, Unavailable

class MyDetector(Detector):
    name, family = "my_detector", "embedding"

    def similarity(self, query: str, candidate: str) -> float:
        files_q = self.store.files(query)        # {path: text}, conformance harness excluded
        files_c = self.store.files(candidate)
        if not files_q or not files_c:
            raise Unavailable("no eligible files")
        return score(files_q, files_c)
```

## Repository layout

```
configs/launderbench.yaml   pipeline settings (paper values)
manifests/                  pinned source and reference repositories (lists only)
launderbench/
  collect/                  pinned clones, same-domain reference discovery
  agent/                    headless Codex CLI sessions over official model APIs
  rewrite/                  oracle generation, Algorithm 1, stage prompts, contract vocabulary
  verify/                   conformance harness and acceptance gates
  tasks/                    Launder-Pair / Launder-Attr construction
  detectors/                lexical, structural, embedding and native clone detectors
  evaluation/               metrics and the shared evaluation protocol
scripts/setup_detectors.sh  native clone-detector toolchains
assets/                     figures (interactive HTML sources, GIF and SVG exports)
tests/
```

## License and responsible use

The code is released under the [MIT License](LICENSE). Source repositories are third-party projects under their own
licenses and are referenced by URL and commit only. The benchmark records technical derivation; it does not
determine legal ownership or license compliance, and the reference repositories are empirical controls rather than
certificates of independence.

## Citation

```bibtex
@inproceedings{launderbench2027,
  title     = {Launder-Bench: Can Repository-Level Agentic Code Laundering Be Detected?},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2026}
}
```
