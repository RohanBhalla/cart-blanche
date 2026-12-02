"""Same request, two shoppers (the demo's personalization view), on a synthetic catalog."""

from cartblanche.env.store import TaskStore
from cartblanche.eval.shoppers import for_shopper, liked_brand, other_shoppers
from cartblanche.schemas import Task
from test_task_types import make_catalog


def shampoo_task(catalog):
    shelf = [p for p in catalog.products if p.startswith("shampoo")][:50]
    return Task(task_id="s1", user_id="loyal", request="a shampoo under $30", type="buy", as_of="2022-03-01T00:00:00",
                shelf=shelf, candidates=["shampoo18", "shampoo19"], gold_action="BUY", gold_pick="shampoo18")


def test_other_shoppers_are_real_and_not_the_owner():
    catalog = make_catalog()
    task = shampoo_task(catalog)
    found = other_shoppers(task, catalog, min_history=4)
    ids = [s.user_id for s in found]
    assert "loyal" not in ids and ids  # never the owner
    for s in found:  # each bought shampoo before the date and has enough history
        history = [h for h in catalog.users[s.user_id].history if h.timestamp < task.as_of]
        assert s.purchases == len(history) >= 4 and s.same_kind >= 1
    assert all(found[i].brand_on_shelf >= found[i + 1].brand_on_shelf for i in range(len(found) - 1))  # on-shelf first


def test_liked_brand():
    catalog = make_catalog()
    history = catalog.users["loyal"].history
    assert liked_brand(history, "Shampoos") == "shampoobrand0"  # shampoo06 and shampoo12 (brands i % 6 = 0)


def test_b_gets_the_same_shelf_and_date_but_their_own_history():
    catalog = make_catalog()
    task = shampoo_task(catalog)
    b = for_shopper(task, "restocker")
    assert b.shelf == task.shelf and b.as_of == task.as_of and b.request == task.request
    assert b.user_id == "restocker" and b.task_id != task.task_id
    a_hist = TaskStore(catalog, task).get_history("loyal")
    b_hist = TaskStore(catalog, b).get_history("restocker")
    assert {h["product_id"] for h in b_hist} != {h["product_id"] for h in a_hist}
    assert "error" in TaskStore(catalog, b).get_history("loyal")  # B's run only sees B


def test_for_an_owns_one_request_b_owns_none_of_that_kind():
    catalog = make_catalog()
    task = shampoo_task(catalog).model_copy(update={"subtype": "duplicate"})
    found = other_shoppers(task, catalog, min_history=4)
    assert found and "loyal" not in [s.user_id for s in found]
    for s in found:
        history = [h for h in catalog.users[s.user_id].history if h.timestamp < task.as_of]
        assert s.same_kind == 0 and not [h for h in history if h.categories[-1] == "Shampoos"]
        assert "owns none of this kind" in s.label()
