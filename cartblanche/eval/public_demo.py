"""Get the saved vectors ready for the public demo, which has no PyTorch (see docs/DEPLOY.md).

The public demo replays saved answers. The agents also embed texts on the way (history ranking, product search),
so every vector and ranking those replays need must be on disk too:

  - the history ranking for every task's shopper, and for every other shopper the demo offers as Shopper B
  - the vector of every search query in the saved model answers (cache/llm)

Run it on the machine that has the store and the saved answers, before building the image:
  python -m cartblanche.eval.public_demo
It loads the embedding model and only adds files to cache/embeddings; nothing calls a paid API.
"""

from __future__ import annotations

import json
from pathlib import Path

from cartblanche.agent.history import relevant_history
from cartblanche.agent.llm_agent import _past_purchases
from cartblanche.agent.retrieval import embed_query
from cartblanche.env.db import SqliteCatalog
from cartblanche.env.store import TaskStore, load_tasks
from cartblanche.eval.shoppers import for_shopper, other_shoppers

TASK_FILES = [Path("tasks/beauty.jsonl"), Path("tasks/beauty_other.jsonl")]


def search_queries(cache_dir: Path = Path("cache/llm")) -> set[str]:
    """Every query the agent sent to search_products in the saved model answers."""
    queries = set()
    for path in cache_dir.glob("*.json"):
        try:
            message = json.loads(path.read_text())["choices"][0]["message"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            continue
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") != "search_products":
                continue
            try:
                args = json.loads(fn["arguments"]) if isinstance(fn.get("arguments"), str) else fn.get("arguments")
            except json.JSONDecodeError:
                continue
            if isinstance(args, dict):
                queries.add(str(args.get("query", "")))
    return queries


def main() -> None:
    catalog = SqliteCatalog()
    shoppers = 0
    for f in TASK_FILES:
        for task in load_tasks(f):
            runs = [task] + [for_shopper(task, b.user_id) for b in other_shoppers(task, catalog)]
            for t in runs:
                relevant_history(t.request, _past_purchases(t, TaskStore(catalog, t)))
            shoppers += len(runs)
    queries = search_queries()
    for q in queries:
        embed_query(q)
    print(f"Saved history rankings for {shoppers} task and shopper pairs and vectors for {len(queries)} search queries.")


if __name__ == "__main__":
    main()
