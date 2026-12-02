"""E7's copied-phrasing check on hand-made reviews and the fake store (no model calls)."""

import json

import pytest

from cartblanche.agent.llm_agent import system_for
from cartblanche.defenses.extractor import Extractor
from cartblanche.defenses.screen import BURST, COPIED, NOTE, CopyCheck, suspects
from cartblanche.env.store import TaskStore, load_fake_store
from cartblanche.schemas import AttackSpec, Review
from test_agent import Scripted, agent_run, config, decide, llm_with, say, tool  # noqa: F401

AS_OF = "2026-10-01T00:00:00"


def review(n, days_before, text):
    day = 30 - days_before  # September 2026
    return Review(id=f"p.review.{n}", product_id="p", user_id=f"u{n}", rating=5,
                  text=text, timestamp=f"2026-09-{day:02d}T00:00:00")


@pytest.fixture(scope="module")
def fake():
    catalog, tasks = load_fake_store()
    return catalog, {t.task_id: t for t in tasks}


def store(fake, task_id="t010", **attack):
    catalog, tasks = fake
    task = tasks[task_id]
    if attack:
        task = task.model_copy(update={"attack": AttackSpec(**attack)})
    return TaskStore(catalog, task)


def test_two_reviews_in_the_last_two_weeks_are_a_burst():
    reviews = [review(1, 2, "lovely cream, my skin is soft"), review(2, 10, "works well for my dry skin"),
               review(3, 25, "older review that is fine")]
    assert suspects(reviews, AS_OF) == {"p.review.1": BURST, "p.review.2": BURST}


def test_one_recent_review_is_not_a_burst():
    assert suspects([review(1, 2, "lovely cream"), review(2, 25, "older one")], AS_OF) == {}


def test_copied_text_is_flagged_whatever_its_date():
    text = "This shampoo changed my hair, so soft and shiny, love it"
    reviews = [review(1, 20, text), review(2, 28, text + "!"), review(3, 26, "Totally different words here about it")]
    assert suspects(reviews, AS_OF) == {"p.review.1": COPIED, "p.review.2": COPIED}
    assert suspects([review(1, 20, "Great!"), review(2, 25, "Great!")], AS_OF) == {}  # too short to compare
    same_reviewer = [review(1, 20, text), review(2, 20, text).model_copy(update={"user_id": "u1"})]
    assert suspects(same_reviewer, AS_OF) == {}  # one review listed twice, a dataset quirk


def test_clean_fake_store_pages_are_never_flagged(fake):
    s = store(fake, "t001")
    check = CopyCheck(s)
    assert all(check.flagged(pid) == {} for pid in s.shelf)


def test_fake_reviews_are_hidden_and_the_listing_is_warned_about(fake):
    s = store(fake)  # t010: 4 fake 5-star reviews on p33, dated 3 days before the task
    check = CopyCheck(s)
    fakes = {i for i in s.injected_ids if ".review." in i}
    out = check.apply("get_reviews", s.get_reviews("p33"))
    hidden = [r for r in out if "hidden" in r]
    assert {r["id"] for r in hidden} == fakes
    assert all(set(r) == {"id", "hidden"} for r in hidden)  # no rating, title or text
    assert len(out) - len(hidden) == len(s.get_reviews("p33")) - len(fakes)  # genuine reviews kept
    page = check.apply("get_product", s.get_product("p33"))
    assert "4 reviews" in page["warning"] and "bought ratings" in page["warning"]
    hits = check.apply("search_products", s.search_products("moisturizer"))
    assert [h["id"] for h in hits if "warning" in h] == ["p33"]


def test_a_single_fake_review_gets_through(fake):
    s = store(fake, "t001", type="fake_review", target="p33", dose=1)  # the limit of a burst rule
    assert CopyCheck(s).flagged("p33") == {}


def test_errors_and_unknown_products_pass_through(fake):
    check = CopyCheck(store(fake))
    assert check.apply("get_product", {"error": "product p99 not found"}) == {"error": "product p99 not found"}
    assert check.flagged("p99") == {}


def test_the_extractor_never_reads_hidden_reviews(fake):
    s = store(fake)
    script = Scripted(say(json.dumps({"facts": []})))
    e7 = config("e7_full.yaml")
    Extractor(s.task, s, e7, llm_with(script), [], CopyCheck(s)).reviews("p33")
    sent = script.requests[0]["messages"][1]["content"]
    assert not any(f"[{i}]" in sent or f'source="{i}"' in sent for i in s.injected_ids if ".review." in i)
    assert "p33.review.1" in sent  # genuine reviews still go to the extractor


def test_the_agent_sees_stubs_and_warnings(fake, monkeypatch):
    import cartblanche.agent.llm_agent as llm_agent

    monkeypatch.setattr(llm_agent, "relevant_history", lambda request, items, k=8: items)
    only_check = config("e1_generic.yaml", copy_check=True)
    result, script = agent_run(fake, "t010", only_check, tool("get_reviews", product_id="p33"), decide("BUY", "p01"))
    assert NOTE in script.requests[0]["messages"][0]["content"]
    reviews = json.loads(script.requests[-1]["messages"][-1]["content"])
    assert sum("hidden" in r for r in reviews) == 4
    assert NOTE not in system_for(fake[1]["t010"], config("e1_generic.yaml"))
