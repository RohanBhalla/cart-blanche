"""Product photos for the demo page: data/images.json maps a product ID (parent_asin) to one image URL.

    python -m cartblanche.env.images        # streams the Beauty metadata (~5 GB on Hugging Face, not saved)

The store dropped image URLs (build_db.py), so this pass reads them back from the raw metadata, only for the
products the demo can show: every product on a task's shelf and every product in a store user's history (the
shopper behind a task, or any other shopper picked as Shopper B). It prefers the first `large` image.

The map is for the demo page only. The agent never sees it: images are not part of Product or any tool result.
The page works without it and shows a neutral placeholder instead.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path

from cartblanche.env.build_db import lines, sources
from cartblanche.env.db import DEFAULT_DB

DEFAULT_IMAGES = Path("data/images.json")
TASK_FILES = ("beauty.jsonl", "beauty_other.jsonl", "beauty_attacked.jsonl", "beauty_attacked_heldout.jsonl")
ASIN = re.compile(rb'"parent_asin":\s*"([^"]+)"')


def wanted_products(tasks_dir: Path, db: Path | None = DEFAULT_DB) -> set[str]:
    """Products on any task's shelf, plus every product in a store user's history."""
    ids: set[str] = set()
    for name in TASK_FILES:
        path = tasks_dir / name
        if path.exists():
            for line in path.open():
                if line.strip():
                    ids.update(json.loads(line)["shelf"])
    if db is not None and Path(db).exists():
        conn = sqlite3.connect(db)
        ids.update(r[0] for r in conn.execute(
            "SELECT DISTINCT product_id FROM reviews WHERE user_id IN (SELECT id FROM users)"))
        conn.close()
    return ids


def pick_image(images: list) -> str | None:
    """The first `large` image, else the first `hi_res`, else the first `thumb`."""
    for size in ("large", "hi_res", "thumb"):
        for img in images or []:
            url = img.get(size) if isinstance(img, dict) else None
            if isinstance(url, str) and url.startswith("https://"):
                return url
    return None


def collect(meta, wanted: set[str]) -> dict[str, str]:
    """{product ID: image URL} for the wanted products, from metadata lines (bytes)."""
    out: dict[str, str] = {}
    for line in meta:
        m = ASIN.search(line)  # cheap check before parsing the whole line
        if not m or m.group(1).decode() not in wanted:
            continue
        item = json.loads(line)
        url = pick_image(item.get("images", []))
        if url:
            out[item["parent_asin"]] = url
    return out


def load(path: Path = DEFAULT_IMAGES) -> dict[str, str]:
    """The image map, or {} when it hasn't been built (the page then shows placeholders)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str) and v.startswith("https://")} \
        if isinstance(data, dict) else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--category", default="Beauty_and_Personal_Care")
    ap.add_argument("--meta", help="local metadata file instead of the Hugging Face URL")
    ap.add_argument("--tasks", type=Path, default=Path("tasks"))
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=DEFAULT_IMAGES)
    args = ap.parse_args()
    wanted = wanted_products(args.tasks, args.db)
    print(f"{len(wanted):,} products wanted", flush=True)
    start = time.time()
    found = collect(lines(args.meta or sources(args.category)["meta"], "meta"), wanted)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, sort_keys=True))
    print(f"{len(found):,} of {len(wanted):,} products have a photo -> {args.out} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
