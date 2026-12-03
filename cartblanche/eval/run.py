"""Command line: run one configuration.

    python -m cartblanche.eval.run configs/e1_generic.yaml                       # fake store
    python -m cartblanche.eval.run configs/e1_generic.yaml --tasks tasks/beauty.jsonl --split dev --call-gap 4

With --tasks, tasks come from that file and products from the real store (data/cartblanche.sqlite).
Results go to <out>/<config_id>/ (fake store) or <out>/<tasks name>/<config_id>/ (real tasks).
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

from cartblanche.config import load_config
from cartblanche.env.db import SqliteCatalog
from cartblanche.env.store import load_fake_store, load_tasks
from cartblanche.eval.harness import default_llm, rescore, run
from cartblanche.llm import QuotaExhausted


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument("--tasks", type=Path, help="task file for the real store (default: the fake store)")
    parser.add_argument("--split", choices=["dev", "test"], help="only run tasks from this split")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--call-gap", type=float, default=0.0,
                        help="minimum seconds between model calls, e.g. 4 for a 15-requests-per-minute free tier")
    parser.add_argument("--fresh", action="store_true", help="ignore saved results and rerun every task")
    parser.add_argument("--rescore", action="store_true",
                        help="only score the saved results again (after a metric change): no model calls, no retries")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.tasks:
        catalog, tasks, out = SqliteCatalog(), load_tasks(args.tasks), args.out / args.tasks.stem
    else:
        (catalog, tasks), out = load_fake_store(), args.out
    if args.split:
        tasks = [t for t in tasks if t.split == args.split]
        out = out / args.split
    if args.rescore:
        print(json.dumps(rescore(config, catalog, tasks, out), indent=2))
        return
    try:
        card = run(config, catalog, tasks, out, partial(default_llm, call_gap_s=args.call_gap), fresh=args.fresh)
    except QuotaExhausted as e:
        sys.exit(f"Stopped: the daily quota or the prepaid credits ran out, or the API key was rejected. Finished tasks are saved;"
                 f" fix it, then run the same command to resume.\n{e}")
    print(json.dumps(card, indent=2))
    print(f"\nWrote {out / config.config_id}/")


if __name__ == "__main__":
    main()
