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
    assert "Normal page" in shown and ("fooled" in shown or "held" in shown or "without the attack" in shown)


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
