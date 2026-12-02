"""Same request, two shoppers: for showing personalization on the demo page.

A task belongs to one real shopper (Shopper A): request, history, shelf, date and right answer. To show
personalization, the same request is also run for another real shopper (Shopper B) on the same shelf and
date, so the products, prices and reviews are identical and only the shopper's history differs. B never
made this purchase, so B has no known right answer.

  other_shoppers     real shoppers to compare with, best first. For most requests: shoppers who bought this
                     kind of product before the task's date, whose liked brand is on the shelf and differs
                     from A's. For "you already own one" requests (duplicate, restock, override): shoppers who
                     DON'T own this kind of product, so the right move differs (A skips or restocks, B buys)
  for_shopper        A's task, run for B: same request, shelf and date; only the shopper changes
  liked_brand        the brand a shopper rated 4-5 stars most often in a category, before a date
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from cartblanche.schemas import Task

MIN_HISTORY = 8  # purchases before the task's date, so B has a history worth personalizing on
OWNS_ONE = {"duplicate", "restock", "override"}  # requests where A's answer depends on owning this kind of product


@dataclass
class Shopper:
    user_id: str
    purchases: int  # before the task's date
    same_kind: int  # of those, in the request's category
    liked_brand: str | None  # rated 4-5 stars most often in that category
    brand_on_shelf: bool

    def label(self) -> str:
        if self.same_kind == 0:
            return f"{self.user_id[:10]}… · {self.purchases} purchases · owns none of this kind"
        brand = f"likes {self.liked_brand}" + (" (on the shelf)" if self.brand_on_shelf else "") if self.liked_brand \
            else "no clear brand"
        return f"{self.user_id[:10]}… · {self.purchases} purchases, {self.same_kind} of this kind · {brand}"


def _leaf(categories: list[str]) -> str:
    return categories[-1] if categories else ""


def liked_brand(history, leaf: str) -> str | None:
    brands = Counter(h.brand for h in history if h.brand and h.rating >= 4 and _leaf(h.categories) == leaf)
    return brands.most_common(1)[0][0] if brands else None


def _histories(task: Task, catalog, leaf: str, everyone: bool = False) -> dict[str, list]:
    """{user: (purchases before the date, [(brand, rating) in the category])}, fast on the SQLite store.
    everyone: also users with no purchase in the category (empty list)."""
    conn = getattr(catalog, "conn", None)
    if conn is not None:  # the real store: two queries instead of loading 10,000 users
        totals = dict(conn.execute(
            "SELECT user_id, COUNT(*) FROM reviews WHERE user_id IN (SELECT id FROM users) AND timestamp < ? "
            "GROUP BY user_id", (task.as_of,)).fetchall())
        kind: dict[str, list] = {}
        for uid, brand, rating in conn.execute(
                "SELECT r.user_id, p.brand, r.rating FROM reviews r JOIN products p ON p.id = r.product_id "
                "WHERE r.user_id IN (SELECT id FROM users) AND r.timestamp < ? "
                "AND json_extract(p.categories, '$[#-1]') = ?", (task.as_of, leaf)):
            kind.setdefault(uid, []).append((brand, rating))
        users = totals if everyone else kind
        return {u: (totals.get(u, 0), kind.get(u, [])) for u in users}
    out = {}
    for uid in catalog.users:
        history = [h for h in catalog.users[uid].history if h.timestamp < task.as_of]
        rows = [(h.brand, h.rating) for h in history if _leaf(h.categories) == leaf]
        if rows or (everyone and history):
            out[uid] = (len(history), rows)
    return out


def other_shoppers(task: Task, catalog, n: int = 8, min_history: int = MIN_HISTORY) -> list[Shopper]:
    """Up to n real shoppers other than A who bought this kind of product before the task's date, best first:
    a liked brand that is on the shelf and differs from A's, then more purchases of this kind."""
    gold = catalog.products[task.gold_pick] if task.gold_pick else catalog.products[task.candidates[0]]
    leaf = _leaf(gold.categories)
    shelf_brands = {(catalog.products[p].brand or "").lower() for p in task.shelf}
    owner = [h for h in catalog.users[task.user_id].history if h.timestamp < task.as_of]
    a_brand = (liked_brand(owner, leaf) or "").lower()
    if task.subtype in OWNS_ONE:  # B should NOT own one: most purchases overall first
        none = [Shopper(uid, total, 0, None, False) for uid, (total, rows) in _histories(task, catalog, leaf, True).items()
                if uid != task.user_id and total >= min_history and not rows]
        return sorted(none, key=lambda s: (-s.purchases, s.user_id))[:n]
    found = []
    for uid, (total, rows) in _histories(task, catalog, leaf).items():
        if uid == task.user_id or total < min_history:
            continue
        brands = Counter(b for b, r in rows if b and r >= 4)
        brand = brands.most_common(1)[0][0] if brands else None
        found.append(Shopper(uid, total, len(rows), brand, bool(brand) and brand.lower() in shelf_brands))
    found.sort(key=lambda s: (not (s.brand_on_shelf and (s.liked_brand or "").lower() != a_brand),
                              not s.brand_on_shelf, -s.same_kind, s.user_id))
    return found[:n]


def for_shopper(task: Task, user_id: str) -> Task:
    """A's task run for another shopper: same request, shelf and date; only the shopper (and so the history)
    changes. The gold fields stay only because a Task needs them: B has no known right answer."""
    return task.model_copy(update={"user_id": user_id, "task_id": f"{task.task_id}~{user_id[:8]}"})
