"""Smoke test of the demo page, headless (Streamlit's AppTest). Needs the demo extra and the built store,
so it is skipped where either is missing (e.g. CI). Uses E0 only: the rules agent makes no model calls."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
ROOT = Path(__file__).parent.parent
if not (ROOT / "data" / "cartblanche.sqlite").exists() or not (ROOT / "tasks" / "beauty_attacked.jsonl").exists():
    pytest.skip("needs the built store and the attacked tasks", allow_module_level=True)

from streamlit.testing.v1 import AppTest  # noqa: E402


def test_page_loads_and_runs_an_attack_with_e0(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("Attack test" in s.value for s in at.subheader)
    at.multiselect(key="atk_versions").set_value(["E0 rules"])
    at.button(key="atk_run").click()
    at.run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "Normal page" in shown and ("Fooled" in shown or "Held" in shown or "Not tested" in shown)
    assert "class='verdict" in shown and "class='panel'" in shown  # outcome box and the bulleted page panels


def test_same_request_two_shoppers_mode(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300)
    at.run()
    assert at.radio(key="mode").value == "Same request, two shoppers"
    b_key = next(s.key for s in at.selectbox if s.key and s.key.startswith("shopper_b_"))
    assert at.selectbox(key=b_key).options  # real other shoppers are offered
    for c in at.checkbox:
        c.set_value(c.label == "E0 rules")  # no model calls
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "same pick" in shown  # E0 ignores history, so both shoppers get the same pick
    assert any("no known right answer" in m.value for m in at.markdown)
    assert shown.count("class='board'") == 1  # the 10 scored products on one shelf
    assert "class='pcard'" in shown  # the picks are shown as product cards
    if (ROOT / "data" / "images.json").exists():
        assert "m.media-amazon.com" in shown  # with real photos


def test_an_edited_request_is_marked_against_what_the_person_expects(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300)
    at.run()
    at.radio(key="mode").set_value("Two different requests")
    at.run()
    box = next(t for t in at.text_area if t.key and t.key.startswith("req_A_"))
    box.set_value(box.value + ", because my previous one broke")
    at.run()
    expect = next(s for s in at.selectbox if s.key and s.key.startswith("exp_A_"))
    expect.set_value("BUY")
    for c in at.checkbox:
        c.set_value(c.label == "E0 rules")  # no model calls
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    assert "set what should happen to check" not in shown  # Shopper A's edited request got marked


def test_e8_offers_both_ways_to_answer_its_question(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300)
    at.run()
    assert not [r for r in at.radio if r.key == "e8_answer"]  # only shown when E8 is ticked
    next(c for c in at.checkbox if c.label == "E8 question").set_value(True)
    at.run()
    assert not at.exception
    assert at.radio(key="e8_answer").options == ["I type the answer", "Simulated shopper (as in our runs)"]


def test_attack_run_replaces_running_and_retries_a_stale_not_available(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300)
    at.run()
    at.multiselect(key="atk_versions").set_value(["E0 rules"])  # no model calls
    task = at.selectbox(key="atk_task").value.split(":")[0]
    stale = {("E0 rules", f"{task}-sb", 8): {"unavailable": True}}  # saved before the version was built
    at.session_state["atk_out"] = stale
    at.button(key="atk_run").click()
    at.run()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert not any("running..." in c or "Not available" in c for c in captions)
    assert any("class='verdict" in m.value for m in at.markdown)


def demo_functions():
    """The demo's helper functions, without running the page."""
    src = (ROOT / "demo" / "app.py").read_text().split('st.set_page_config')[0]
    ns = {"__file__": str(ROOT / "demo" / "app.py"), "__name__": "demo_functions"}
    exec(compile(src, "demo/app.py", "exec"), ns)
    return ns


def test_reasons_show_cited_past_purchases_in_words():
    clean = demo_functions()["clean"]
    assert clean("It avoids scents this shopper disliked (B003L8RVZ0.review.2, 8).") == \
        "It avoids scents this shopper disliked (past purchase 8)."
    assert clean("Rated 4.8 (24,000 reviews) and in budget.") == "Rated 4.8 (24,000 reviews) and in budget."


def test_a_cited_past_purchase_number_becomes_that_purchase(monkeypatch):
    monkeypatch.chdir(ROOT)
    from cartblanche.env.store import TaskStore, load_fake_store
    catalog, tasks = load_fake_store()
    task = tasks[0]
    store = TaskStore(catalog, task)
    text = demo_functions()["evidence_text"](store, "1")
    assert text.startswith("Past purchase 1, rated ") and "stars: " in text
    assert demo_functions()["evidence_text"](store, "99") == "Past purchase 99"


def test_the_public_demo_replays_saved_answers_and_never_calls_a_model(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("CARTBLANCHE_SAVED_ONLY", "1")
    monkeypatch.setattr("litellm.completion", lambda **kw: pytest.fail("a model was called"))
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300)
    at.run()
    assert any("replays runs we already made" in i.value for i in at.info)
    box = next(t for t in at.text_area if t.key and t.key.startswith("req_same_"))
    box.set_value("A request nobody has ever run: a purple shampoo for a cat, under $3")
    at.run()
    for c in at.checkbox:
        c.set_value(c.label == "E1 tools")  # a model version, with nothing saved for this request
    next(b for b in at.button if b.label == "Run").click()
    at.run()
    assert not at.exception
    assert any("No saved answer for this one" in c.value for c in at.caption)
