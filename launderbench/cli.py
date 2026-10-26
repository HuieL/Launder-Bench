"""Command line: ``python -m launderbench <stage> [options]``.

Stages run in order and are resumable; every stage reads and writes under
``paths.data_root`` (see :class:`launderbench.repo_io.Layout`).
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .config import load_config
from .repo_io import Layout, load_neighbors, load_sources


def _sources(cfg, names: list[str] | None):
    sources = [s for s in load_sources(cfg) if s.language in cfg["collect"]["languages"]]
    return [s for s in sources if not names or s.source_id in set(names)]


def cmd_clone(cfg, args) -> None:
    from .collect.clone import clone_all
    clone_all(cfg, neighbors=not args.no_neighbors, workers=args.workers)


def cmd_neighbors(cfg, args) -> None:
    from .collect.neighbors import discover
    out = Layout(cfg).root / "neighbors_discovered"
    out.mkdir(parents=True, exist_ok=True)
    for s in _sources(cfg, args.sources):
        kept = discover(cfg, s.source_id, s.url)
        (out / f"{s.source_id}.json").write_text(json.dumps(kept, indent=1))
        print(f"{s.source_id}: {len(kept)} references", flush=True)


def cmd_oracle(cfg, args) -> None:
    from .agent.codex import CodexAgent
    from .rewrite.oracle import build_oracle
    agent, layout = CodexAgent(cfg, args.model), Layout(cfg)
    agent.check()
    with ThreadPoolExecutor(args.workers) as pool:
        for status in pool.map(lambda s: build_oracle(cfg, s, agent, layout, args.force), _sources(cfg, args.sources)):
            print(f"{status['source']}: ok={status['ok']} cases={status.get('n_cases')} "
                  f"successful={status.get('n_successful')}", flush=True)


def cmd_rewrite(cfg, args) -> None:
    from .agent.codex import CodexAgent
    from .detectors.base import RepoStore
    from .rewrite import vocabulary
    from .rewrite.pipeline import Rewriter
    agent, layout = CodexAgent(cfg, args.model), Layout(cfg)
    agent.check()
    rewriter = Rewriter(cfg, agent, layout)
    store = RepoStore(layout)
    refs = load_neighbors(cfg)
    recipes = args.recipes or [r for r in cfg["rewrite"]["recipes"] if r != "critic"] + ["critic"]
    jobs = []
    for s in _sources(cfg, args.sources):
        status = layout.oracle(s.source_id) / "status.json"
        if not status.is_file() or not json.loads(status.read_text()).get("ok"):
            continue
        for target in args.targets or cfg["rewrite"]["axes"][s.language]:
            jobs.append((s, target))

    def run(job):
        source, target = job
        vocab = vocabulary.reference_vocabulary([store.files(n.neighbor_id) for n in refs.get(source.source_id, [])])
        out = []
        for recipe in recipes:            # critic builds on the external-vocabulary rewrite
            rec = rewriter.rewrite(source, target, recipe, vocab, args.force)
            out.append(f"{source.source_id} {rec['axis']} {recipe}: composed={rec.get('composed')} "
                       f"verified={rec.get('verification', {}).get('verified')}")
        return out

    with ThreadPoolExecutor(args.workers) as pool:
        for lines in pool.map(run, jobs):
            print("\n".join(lines), flush=True)


def cmd_tasks(cfg, args) -> None:
    from .tasks.build import build
    build(cfg)


def cmd_evaluate(cfg, args) -> None:
    from .evaluation.run import run
    run(cfg, args.detectors, args.tier)


def main() -> None:
    ap = argparse.ArgumentParser(prog="launderbench")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    sub = ap.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("clone", help="clone the pinned sources and references")
    p.add_argument("--no-neighbors", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_clone)

    p = sub.add_parser("neighbors", help="rediscover same-domain references (the manifest pins the released set)")
    p.add_argument("--sources", nargs="*")
    p.set_defaults(fn=cmd_neighbors)

    for name, fn, help_ in (("oracle", cmd_oracle, "build conformance harnesses and golden traces"),
                            ("rewrite", cmd_rewrite, "run the agentic rewriting pipeline")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--sources", nargs="*")
        p.add_argument("--model", default=None, help="generator backbone (default: rewrite.model)")
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--force", action="store_true")
        if name == "rewrite":
            p.add_argument("--targets", nargs="*", help="target languages (default: rewrite.axes)")
            p.add_argument("--recipes", nargs="*", help="default: every configured recipe")
        p.set_defaults(fn=fn)

    p = sub.add_parser("tasks", help="build Launder-Pair and Launder-Attr from the verified rewrites")
    p.set_defaults(fn=cmd_tasks)

    p = sub.add_parser("evaluate", help="score detectors on both tasks")
    p.add_argument("--detectors", nargs="*")
    p.add_argument("--tier", choices=["release", "control"], default="release")
    p.set_defaults(fn=cmd_evaluate)

    args = ap.parse_args()
    args.fn(load_config(args.config, args.set), args)


if __name__ == "__main__":
    main()
