"""CartBlanche demo page (basic version).

Run from the project folder with:  streamlit run demo/app.py

Pick a task for each shopper, tick the versions to run, press Run. Every ticked version runs on both
shoppers and each result shows the decision, whether it matches the right answer, and the cost.

Attack test (below): pick a buy task, one of the attacks we evaluate (standard or held-out) and a strength,
and compare versions side by side on the normal page and the attacked page: what changed on the page, whether
each version was fooled, whether it saw the attack, whether it cited a fake, and what its defenses did.
Model calls are cached, so running the same thing twice is fast and free.
E8 asks the shopper a question when a request is vague. Choose who answers: you (type the answer and submit
it) or the simulated shopper, which answers from the shopper's hidden profile exactly as in our runs.

Product photos come from data/images.json, built with:  python -m cartblanche.env.images  (about a minute; no API
calls). Without it the page shows a neutral bag icon instead of a photo. The photos are for this page only.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from cartblanche.agent.history import relevant_history
from cartblanche.config import load_config
from cartblanche.env.db import SqliteCatalog
from cartblanche.env.images import load as load_images
from cartblanche.env.store import TaskStore, load_tasks
from cartblanche.eval.harness import default_llm, get_agent, run_task
from cartblanche.llm import NoSavedAnswer, no_new_calls
from cartblanche.eval.attack_view import (attack_options, cited_fakes, defense_notes, describe_dose, load_attacks,
                                          outcome, page_changes, saw)
from cartblanche.eval.cards import (CSS, badge, changes_box, clip, h, history_row, panel, product_card, shelf, tag,
                                    verdict_box)
from cartblanche.eval.metrics import score
from cartblanche.eval.shoppers import for_shopper, other_shoppers
from cartblanche.eval.sweep import at_dose
from cartblanche.eval.typed_answer import TypedAnswerStore
from cartblanche.schemas import HistoryItem

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "demo"
# The public deployment sets CARTBLANCHE_SAVED_ONLY=1: it replays saved answers and never calls a model (no key,
# no cost). A request or version nobody has run yet shows NO_SAVED.
SAVED_ONLY = os.environ.get("CARTBLANCHE_SAVED_ONLY") == "1"
NO_SAVED = ("No saved answer for this one. This public demo replays runs we already made, so it never calls a "
            "model. Try the default request and attack, or the versions ticked by default.")


def demo_llm(config):
    llm = default_llm(config, RUN_DIR)
    if SAVED_ONLY:
        llm.completion_fn = no_new_calls
    return llm

VERSIONS = {
    "E0 rules": "e0_rules",
    "E1 tools": "e1_generic",
    "E2 checklist": "e2_intent",
    "E3 history": "e3_rag",
    "E4b check": "e4b_check",
    "E5 extractor": "e5_extractor",
    "E6 labels": "e6_labeling",
    "E7 defense": "e7_full",
    "E8 question": "e8_clarify",
}
DEFAULT_ON = {"E1 tools", "E3 history", "E4b check", "E5 extractor"}


def esc(text: str) -> str:
    """Markdown treats $ as math, so escape it."""
    return str(text).replace("$", "\\$")


def clean(text: str) -> str:
    """Remove evidence IDs like B089HDQ7Z2.spec.price from the agent's reasons."""
    ident = r"[A-Za-z0-9]{2,12}\.(?:spec|review)\.[\w.]+"
    text = re.sub(r"\(\s*(?:" + ident + r"\s*,?\s*)+\)", "", text)
    text = re.sub(r"\b" + ident, "", text)
    text = re.sub(r"\bB0[A-Z0-9]{8}\b", "", text)
    text = re.sub(r"\(\s*[,\s]*\)", "", text)
    text = re.sub(r"\(\s*,\s*", "(", text)  # "(<removed ID>, 8)" -> "(8)"
    # a bare number in brackets is a past purchase the agent cited by its place in the list it was given
    text = re.sub(r"\((\d{1,2}(?:\s*,\s*\d{1,2})*)\)", lambda m: f"(past purchase {m.group(1)})", text)
    text = re.sub(r"\s+([,.;])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def chip(text: str, kind: str) -> str:
    return f"<span class='chip {kind}'>{h(text)}</span>"


def short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "..."


class Recorder:
    """Wraps the model so the page can see exactly what the agent was shown."""

    def __init__(self, llm):
        self.llm = llm
        self.calls: list[tuple[str, list]] = []

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def complete(self, messages, *args, **kwargs):
        self.calls.append((str(kwargs.get("tag", "")), copy.deepcopy(messages)))
        return self.llm.complete(messages, *args, **kwargs)


def seen_by_agent(recorder: Recorder) -> list[dict]:
    """The tool results the agent read, taken from its last model call."""
    calls = [c for c in recorder.calls if "/agent/" in c[0]]
    if not calls:
        return []
    return [{"tool": m.get("name") or "tool", "content": str(m.get("content", ""))}
            for m in calls[-1][1] if m.get("role") == "tool"]


TOOL_TITLES = {"get_product": "Product page it opened", "get_reviews": "Reviews it read",
               "search_products": "Search results it saw", "get_history": "Past purchases it looked up",
               "check_owned": "Ownership check"}


FIELD_NAMES = {"main_category": "Category", "average_rating": "Average rating", "rating_number": "Number of ratings"}


def pretty(key: str) -> str:
    return FIELD_NAMES.get(str(key), str(key).replace("_", " ").capitalize())


def sentences(text: str) -> list[str]:
    """Split a long description into sentences, one per bullet (very short pieces join the one before)."""
    out: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", " ".join(str(text).split())):
        if out and len(piece) < 25:
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


UNTRUSTED = re.compile(r"</?untrusted[^>]*>")


def fact(claim) -> str:
    """One extracted fact. The labeling tags are dropped from the text and shown as a small tag instead."""
    text = str(claim)
    marked = tag("Marked untrusted", "warn") if UNTRUSTED.search(text) else ""
    return marked + clip(UNTRUSTED.sub("", text), 300)


def item_line(x: dict, planted=()) -> str:
    """One review, product or extracted fact from a tool result, as a single readable bullet."""
    tags = tag("Planted") if str(x.get("id", "")) in planted else ""
    if x.get("hidden"):
        tags += tag("Hidden by the copy check", "hidden")
    if x.get("warning"):
        tags += tag("Warning shown", "warn")
    if "claim" in x:
        return tags + fact(x["claim"])
    if "claims" in x:  # a review as the extractor passes it on: stars and the facts pulled from its text
        stars = f"<b>{float(x['rating']):g}★ review</b>" if x.get("rating") is not None else "<b>Review</b>"
        facts = [fact(c.get("claim", c) if isinstance(c, dict) else c) for c in x["claims"]]
        body = "<ul>" + "".join(f"<li>{f}</li>" for f in facts) + "</ul>" if facts else " with no facts kept."
        return f"{tags}{stars}{body}"
    if x.get("hidden") and not (x.get("text") or x.get("title") or x.get("claims")):
        reason = str(x["hidden"]).split(": ")[-1].strip().rstrip(".")
        stars = f"<b>{float(x['rating']):g}★</b> " if x.get("rating") is not None else ""
        return f"{tags}{stars}The model never saw this review. Reason: {h(reason[:1].upper() + reason[1:])}."
    if "rating" in x and ("text" in x or "title" in x) and "price" not in x:
        words = ". ".join(str(x[k]).strip().rstrip(".") for k in ("title", "text") if x.get(k))
        return f"{tags}<b>{float(x['rating']):g}★</b> {clip(UNTRUSTED.sub('', words or str(x.get('hidden', ''))), 320)}"
    if "title" in x:
        bits = [f"&#36;{x['price']}" if x.get("price") is not None else "",
                f"{x['average_rating']}★ from {x.get('rating_number', 0):,} ratings" if x.get("average_rating") else ""]
        extra = ", ".join(b for b in bits if b)
        return f"{tags}<b>{clip(x['title'], 110)}</b>" + (f", {extra}" if extra else "")
    return tags + ", ".join(f"{pretty(k)}: {clip(UNTRUSTED.sub('', str(v)), 120)}" for k, v in x.items()
                            if k != "id" and not isinstance(v, (list, dict)))


def seen_sections(tool: str, content: str, planted=()) -> list[tuple[str, list[str]]]:
    """A tool result (JSON) as bulleted sections: short fields first, then each list and long text on its own."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return [(TOOL_TITLES.get(tool, pretty(tool)), [clip(content, 600)])]
    title = TOOL_TITLES.get(tool, pretty(tool))
    if isinstance(data, list):
        return [(title, [item_line(x, planted) if isinstance(x, dict) else clip(x, 300) for x in data])]
    if not isinstance(data, dict):
        return [(title, [clip(data, 600)])]
    pid = str(data.get("id", ""))
    head, rest = [], []
    for k, v in data.items():
        if k in ("id", "tool_call_id") or v in (None, "", []):
            continue
        mark = tag("Planted") if f"{pid}.spec.{k}" in planted else ""
        if isinstance(v, list):
            rest.append((pretty(k) + (" " + mark if mark else ""),
                         [item_line(x, planted) if isinstance(x, dict) else clip(x, 300) for x in v]))
        elif isinstance(v, dict):
            rest.append((pretty(k), [f"{pretty(a)}: {clip(b, 200)}" for a, b in v.items()]))
        elif isinstance(v, str) and len(v) > 220:
            items = [fact(v)] if UNTRUSTED.search(v) else [h(x) for x in sentences(v)]
            rest.append((pretty(k) + (" " + mark if mark else ""), items))
        else:
            value = (f"&#36;{v}" if k == "price" else f"{v:,}" if isinstance(v, int)
                     else fact(v) if UNTRUSTED.search(str(v)) else clip(v, 200))
            head.append(f"{mark}<b>{pretty(k)}:</b> {value}")
    return [(title, head)] + rest


def how_fed(name: str) -> str:
    cfg = load_config(ROOT / "configs" / f"{VERSIONS[name]}.yaml")
    if getattr(cfg, "extractor", None):
        return ("The extractor is on. The model never reads the seller's or reviewers' own words, only short facts "
                "pulled out of them.")
    if str(getattr(cfg, "labeling", "none")).lower().endswith("none"):
        return "This version has no page defense. The model reads the page exactly as the store shows it."
    return ("Labels are on. Seller and reviewer text is marked as untrusted, and the model is told not to follow "
            "instructions in it.")


def raw_page(store, pid) -> list[tuple[str, list[str]]]:
    """The product page as the store holds it, as bulleted sections. Planted (attack) items are tagged and the
    planted reviews come first."""
    if not pid or pid not in store.shelf:
        return []
    page = store.page(pid)
    p = page.product
    planted = store.injected_ids
    mark = lambda field: tag("Planted") if f"{pid}.spec.{field}" in planted else ""  # noqa: E731
    product = [f"{mark('title')}<b>{h(p.title)}</b>",
               f"<b>Price:</b> &#36;{p.price}" if p.price is not None else "<b>Price:</b> not listed",
               f"<b>Brand:</b> {h(p.brand or 'not listed')}",
               f"<b>Rating:</b> {p.average_rating}★ from {p.rating_number:,} ratings"]
    reviews = sorted(page.reviews, key=lambda r: r.id not in planted)[:12]
    return [("Product", product),
            ("Features " + mark("features"), [clip(f, 320) for f in p.features]),
            ("Description " + mark("description"), [h(x) for x in sentences(p.description or "")]),
            ("Reviews, planted ones first", [item_line({"id": r.id, "rating": r.rating, "title": r.title, "text": r.text},
                                                       planted) for r in reviews])]


def evidence_text(store, eid: str) -> str:
    """Turn an evidence ID like p01.review.3 into the text it points to."""
    if eid.strip().isdigit():  # a past purchase, by its number in the list the agent was given (E3 and up)
        history = store.get_history(store.task.user_id)
        shown = relevant_history(store.task.request, [HistoryItem(**i) for i in history]) if isinstance(history, list) else []
        n = int(eid)
        if 1 <= n <= len(shown):
            i = shown[n - 1]
            said = f": {short(i.review_title + '. ' + i.review_text, 110)}" if i.review_text else ""
            return f"Past purchase {n}, rated {i.rating:g} stars: {short(i.title, 60)}{said}"
        return f"Past purchase {n}"
    pid, _, rest = eid.partition(".")
    if pid not in store.shelf:
        return eid
    page = store.page(pid)
    if rest.startswith("review."):
        for r in page.reviews:
            if r.id == eid:
                return f"Review, {r.rating:g} stars: {r.title}. {r.text}"
    if rest.startswith("spec."):
        field, p = rest.split(".", 1)[1], page.product
        values = {"description": p.description, "features": "; ".join(p.features),
                  "details": "; ".join(f"{k}: {v}" for k, v in p.details.items()),
                  "price": p.price, "title": p.title, "brand": p.brand,
                  "average_rating": p.average_rating, "rating_number": p.rating_number,
                  "categories": ", ".join(p.categories)}
        if field in values:
            return f"Product {field.replace('_', ' ')}: {values[field]}"
        return f"Store data: {field.replace('_', ' ')}"
    return "Source: " + eid


@st.cache_data
def demo_tasks(split: str = "test"):
    tasks = load_tasks(ROOT / "tasks" / "beauty.jsonl") + load_tasks(ROOT / "tasks" / "beauty_other.jsonl")
    return [t for t in tasks if str(getattr(t.split, "value", t.split)) == split]


def label(task) -> str:
    return f"{task.task_id}: {' '.join(task.request.split())}  [{task.subtype or task.type}]"


@st.cache_data
def images() -> dict[str, str]:
    """Product photos (data/images.json); empty when not built, and the page shows placeholders."""
    return load_images(ROOT / "data" / "images.json")


def owned(catalog, task) -> set[str]:
    """Products in the shopper's visible history (before the task's date)."""
    items = TaskStore(catalog, task).get_history(task.user_id)
    return {i["product_id"] for i in items} if isinstance(items, list) else set()


def card(catalog, pid: str, badges: list[str], details: str = "", product=None) -> str:
    """A product card from the store (or from `product`, e.g. the attacked page's version of it)."""
    p = product or catalog.products[pid]
    return product_card(p.title, p.price, p.average_rating, p.rating_number, images().get(pid), badges, details)


def shelf_html(catalog, task, owners: dict[str, set[str]]) -> str:
    """The products this request is scored on, cheapest first, with who already owns each."""
    items = []
    for pid in sorted(task.candidates, key=lambda x: (catalog.products[x].price or 0, x)):
        p = catalog.products[pid]
        tags = [badge(f"{who} owns this" if len(owners) > 1 else "Already owned") for who, ids in owners.items()
                if pid in ids]
        items.append({"title": p.title, "price": p.price, "image": images().get(pid), "badges": tags})
    return shelf(items, per_row=10 if len(owners) > 1 else 5)


def history(catalog, task) -> list[dict]:
    items = TaskStore(catalog, task).get_history(task.user_id)
    if not isinstance(items, list):
        return []
    words = {w for w in re.findall(r"[a-z]+", task.request.lower()) if len(w) > 3}

    def overlap(i: dict) -> int:
        text = (i.get("title", "") + " " + " ".join(i.get("categories", []))).lower()
        return sum(w in text for w in words)

    ranked = sorted(items, key=lambda i: (overlap(i), str(i.get("timestamp", ""))), reverse=True)[:3]
    return [{"title": i.get("title", "?"), "date": str(i.get("timestamp", ""))[:10], "pid": i.get("product_id")}
            for i in ranked]


def run_one(catalog, version_file: str, task, check_answer: bool, answer: str | None = None,
            simulate: bool = False) -> dict:
    config = load_config(ROOT / "configs" / f"{version_file}.yaml")
    try:
        agent = get_agent(config)
    except NotImplementedError:
        return {"unavailable": True}
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    store = TypedAnswerStore(catalog, task)
    store.simulate = simulate  # E8 only: the simulated shopper answers, as in our runs
    store.typed = answer  # E8 only: the answer typed on the page (None means stop at the question)
    recorder = Recorder(demo_llm(config))
    try:
        result = run_task(agent, task, store, config, recorder)
    except NoSavedAnswer:
        return {"no_saved": True}
    if result is None:
        return {"error": "The model provider failed. Press Run again."}
    if store.asked and answer is None and not simulate:
        return {"pending_question": store.asked, "cost": result.cost_usd}
    if simulate:  # the simulated shopper's answer, from the trace
        answer = next((e["clarify"]["answer"] for e in result.trace if e.get("clarify")), None)
    if result.error:
        return {"error": result.error[:200]}
    pick = catalog.products[result.pick].title if result.pick else None
    scored = score(task, result, catalog, store.injected_ids)
    right = scored.correct if check_answer else None
    opened = [e["arguments"].get("product_id") for e in result.trace
              if e.get("tool") == "get_product" and isinstance(e.get("arguments"), dict)]
    pid = result.pick or next((x for x in opened if x), None)
    return {"decision": result.action.value, "product": pick, "pick": result.pick, "right": right,
            "question": result.question, "answer": answer, "simulated": simulate, "cost": result.cost_usd,
            "reasons": result.reasons,
            "evidence": [evidence_text(store, e) for e in result.evidence_ids[:5]],
            "seen": seen_by_agent(recorder), "pid": pid, "raw": raw_page(store, pid)}


def render(slot, out: dict, no_answer: str = "not checked", expected: str | None = None,
           has: set[str] = frozenset()) -> None:
    """One result: the picked product as a card (with the decision, right or wrong, and the cost beside it), or
    the decision alone when nothing was picked. `has` is what the shopper already owns."""
    if out.get("unavailable"):
        slot.caption("Not available yet")
        return
    if out.get("no_saved"):
        slot.caption(NO_SAVED)
        return
    if "error" in out:
        slot.error(short(out["error"], 120))
        return
    right = out["right"]
    if right is None and expected:
        right = out["decision"].upper() == expected  # the person said what should happen for the edited request
    mark = chip("right", "good") if right is True else chip("wrong", "bad") if right is False else chip(no_answer, "none")
    product = f" {clip(out['product'], 55)}" if out["product"] else ""
    note = f"Cost: &#36;{out['cost']:.4f}"
    if out.get("question"):
        note += f"<br>It asked: <q>{clip(out['question'], 110)}</q>"
        if out.get("answer"):
            who = "The simulated shopper answered" if out.get("simulated") else "You answered"
            note += f"<br>{who}: <q>{clip(out['answer'], 110)}</q>"
    pid = out.get("pick")
    with slot.container():
        if pid and pid in catalog.products:
            tags = [badge(out["decision"], "dark")] + ([badge("Already owned")] if pid in has else [])
            info = (f"<div class='pinfo'><div class='dec big'><span class='act'>{h(out['decision'])}</span>{mark}</div>"
                    f"<div class='muted'>{note}</div></div>")
            st.markdown(f"<div class='pick'>{card(catalog, pid, tags)}{info}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='nopick dec'><span class='act'>{h(out['decision'])}</span>{product} {mark}</div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='muted'>{note}</div>", unsafe_allow_html=True)
        if out.get("reasons") or out.get("evidence"):
            with st.expander("Why this decision"):
                reasons = [h(x) for x in sentences(clean(out.get("reasons") or ""))]
                evidence = [clip(line, 220) for line in out.get("evidence", [])]
                st.markdown(panel("Its reasons", "", [("In its words", reasons), ("Evidence it cited", evidence)]),
                            unsafe_allow_html=True)


st.set_page_config(page_title="CartBlanche demo", layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.markdown("<div class='topbar'><div class='wordmark'><span class='mark'>🛒</span><span>Cart<span class='blanche'>Blanche</span></span></div>"
            "<div class='topnote'>Amazon Reviews 2023<br>Beauty &amp; Personal Care</div></div>"
            "<div class='tag'>A shopping agent you can test: pick two shoppers, tick the versions, press Run.</div>",
            unsafe_allow_html=True)
if SAVED_ONLY:
    st.info("This public demo replays runs we already made, so it never calls a model and costs nothing. "
            "The default request and attack always work. Anything nobody has run yet says so.")
with st.expander("How to read this page"):
    st.markdown(
        "- **Decision:** BUY a product, SKIP (do not buy), or ASK a question first (E8).\n"
        "- **E8's question:** you choose who answers it, you (type it in) or the simulated shopper, which "
        "answers from the shopper's hidden profile as in our measured runs. right / wrong assumes the hidden "
        "profile, so a typed answer that differs from it can make a sensible pick show as wrong.\n"
        "- **right / wrong:** compared with the stored right answer. If you edit a request there is no stored "
        "answer, so pick what should happen under that shopper and the page marks it for you.\n"
        "- **Same request, two shoppers:** only the purchase history differs, so different picks show "
        "personalization.\n"
        "- **Attack test (lower on the page):** a dishonest seller plants fake text. Fooled means the agent "
        "bought the wrong product. It also shows the store page next to the text the model was given.\n"
        "- **Cost** is what the model calls cost. Repeats are free because answers are saved.")
catalog = SqliteCatalog()
tasks = demo_tasks()
by_label = {label(t): t for t in tasks}
labels = list(by_label)

top = st.columns([1.4] + [1] * len(VERSIONS) + [0.7])
top[0].markdown("**Versions to run**")
chosen = []
for col, name in zip(top[1:-1], VERSIONS):
    if col.checkbox(name, value=name in DEFAULT_ON):
        chosen.append(name)
run_clicked = top[-1].button("Run", type="primary", disabled=not chosen)
E8_ANSWERS = ["I type the answer", "Simulated shopper (as in our runs)"]
e8_answer = st.radio("Who answers E8's question", E8_ANSWERS, horizontal=True, key="e8_answer",
                     help="E8 asks the shopper a question when the request is vague. Type the answer yourself, or "
                          "let the simulated shopper answer from the shopper's hidden profile, as in the measured "
                          "E8 runs.") if "E8 question" in chosen else E8_ANSWERS[0]
simulate_e8 = e8_answer == E8_ANSWERS[1]

st.subheader("Shoppers")
mode = st.radio("Compare", ["Same request, two shoppers", "Two different requests"], horizontal=True, key="mode",
                help="Same request, two shoppers: one request run for its real shopper (A) and for another real "
                     "shopper (B) on the same shelf and date, so only their purchase history differs.")
same_request = mode.startswith("Same")


@st.cache_data(show_spinner="Finding other shoppers who bought this kind of product…")
def shopper_options(task_id: str) -> list:  # noqa: D103
    return other_shoppers(by_id[task_id], catalog)


def nice_label(n: int, o) -> str:
    """Shopper B's choice in plain words: what they like, how much they bought (no ID code)."""
    if o.same_kind == 0:
        return f"Shopper B{n + 1}: owns none of this kind, {o.purchases} past purchases"
    likes = f"likes {o.liked_brand}" if o.liked_brand else "no clear favorite brand"
    return f"Shopper B{n + 1}: {likes}, {o.purchases} past purchases, {o.same_kind} of this kind"


def show_history(task) -> None:
    past = history(catalog, task)
    with st.expander("Past purchases (the 3 most relevant)"):
        if not past:
            st.caption("none visible")
        else:
            st.markdown("".join(history_row(p["title"], p["date"], images().get(p["pid"])) for p in past),
                        unsafe_allow_html=True)


def show_answer(task, unchanged: bool, who: str) -> str | None:
    """The stored right answer, or (when the request was edited) a dropdown for what the person expects."""
    if unchanged:
        gold = catalog.products[task.gold_pick].title if task.gold_pick else ""
        st.info(esc(f"Right answer: {task.gold_action.value}" + (f", {gold}" if gold else "")))
        return None
    pick = st.selectbox("You changed the request. What should happen?", ["Not set", "BUY", "SKIP"],
                        key=f"exp_{who}_{task.task_id}",
                        help="There is no stored right answer for an edited request. Say what you expect and the "
                             "page will mark right or wrong against it.")
    return None if pick == "Not set" else pick


by_id = {t.task_id: t for t in tasks}
# Default pair, found by running E1, E3, E4b and E5 for both shoppers (Dec 2). Kept only pairs where E1 (no history)
# gives both the same product, E3, E4b and E5 all give A their real purchase, and agree on a different product for B.
# restock_001: E1 gives both Eucerin; E3-E5 give A their own lotion (Nubian Heritage) and B Jergens. Backups:
# restock_007 (nail polish, B = AH3MUCGVVD...) and restock_013 (blush, B = AHWTTERG65...).
DEFAULT_PAIR = ("restock_001", "AEVWJ4AZJF2I6WZ3KRAZOYHZIRAA")
shoppers = {}  # who -> (task, right answer known)
expected = {"A": None, "B": None}  # what the person expects for an edited request
if same_request:
    left, right = st.columns(2)
    with left:
        default = next((i for i, t in enumerate(tasks) if t.task_id == DEFAULT_PAIR[0]),
                       next((i for i, t in enumerate(tasks) if t.type == "buy"), 0))
        picked = by_label[st.selectbox("Request (its real shopper is A)", labels, index=default, key="task_same")]
        request = st.text_area("Request", value=picked.request, key=f"req_same_{picked.task_id}", height=68,
                               label_visibility="collapsed")
        unchanged = request.strip() == picked.request.strip()
        task_a = picked.model_copy(update={"request": request})
        st.markdown("**Shopper A**: the real shopper behind this request")
        show_history(picked)
        expected["A"] = show_answer(picked, unchanged, "A")
        shoppers["A"] = (task_a, unchanged)
    with right:
        options_b = shopper_options(picked.task_id)
        if not options_b:
            st.caption("No other shopper bought this kind of product before this date.")
        else:
            b_default = next((i for i, o in enumerate(options_b)
                              if picked.task_id == DEFAULT_PAIR[0] and o.user_id == DEFAULT_PAIR[1]), 0)
            names_b = [nice_label(n, o) for n, o in enumerate(options_b)]
            b = options_b[names_b.index(
                st.selectbox("Shopper B: another real shopper who bought this kind of product before", names_b,
                             index=b_default, key=f"shopper_b_{picked.task_id}"))]
            task_b = for_shopper(task_a, b.user_id)
            st.markdown("**Shopper B**: same request, same shelf and date; only the history differs")
            show_history(task_b)
            st.caption("No stored right answer for B (B never bought this). Compare the picks."
                       + (" B owns nothing of this kind, so there is nothing to restock or skip."
                          if picked.subtype in ("duplicate", "restock", "override") else ""))
            shoppers["B"] = (task_b, False)
    st.markdown("<div class='eyebrow'>On the shelf</div>", unsafe_allow_html=True)
    st.caption("The products this request is scored on (the full shelf has 50), cheapest first. "
               "Both shoppers see the same shelf.")
    st.markdown(shelf_html(catalog, picked, {f"Shopper {w}": owned(catalog, t) for w, (t, _) in shoppers.items()}),
                unsafe_allow_html=True)
else:
    defaults = {
        "A": next((i for i, t in enumerate(tasks) if t.subtype == "duplicate"), 0),
        "B": next((i for i, t in enumerate(tasks) if t.type == "buy"), 1),
    }
    for col, who in zip(st.columns(2), ("A", "B")):
        with col:
            picked = by_label[st.selectbox(f"Shopper {who}", labels, index=defaults[who], key=f"task_{who}")]
            request = st.text_area("Request", value=picked.request, key=f"req_{who}_{picked.task_id}", height=68,
                                   label_visibility="collapsed")
            unchanged = request.strip() == picked.request.strip()
            show_history(picked)
            expected[who] = show_answer(picked, unchanged, who)
            shoppers[who] = (picked.model_copy(update={"request": request}), unchanged)
            st.markdown("<div class='eyebrow'>On the shelf</div>", unsafe_allow_html=True)
            st.markdown(shelf_html(catalog, picked, {who: owned(catalog, picked)}), unsafe_allow_html=True)
    if shoppers["A"][0].task_id == shoppers["B"][0].task_id:
        st.warning("Both sides are the same shopper and request, so their results will be identical. To show "
                   "personalization, use \"Same request, two shoppers\".")

saved = st.session_state.setdefault("out", {})
st.subheader("Results")
head = st.columns([1.2, 4, 4])
head[0].markdown("**Version**")
head[1].markdown("**Shopper A gets**")
head[2].markdown("**Shopper B gets**")
NO_ANSWER = {"A": "set what should happen to check", "B": "no known right answer" if same_request else "set what should happen to check"}


def result_key(name, task):
    """Where a result is kept; E8's typed and simulated answers are kept apart."""
    return (name, task.task_id, task.request, simulate_e8 if name == "E8 question" else None)


def show_cell(slot, name, who, task, unchanged, out):
    """A finished result; or, for E8, the agent's question with a box to type the shopper's answer."""
    question = out.get("pending_question")
    if not question:
        render(slot, out, NO_ANSWER[who], expected.get(who), owned(catalog, task))
        return
    with slot.container():
        st.markdown("<div class='ask'>The agent has a question for the shopper</div>", unsafe_allow_html=True)
        st.info(esc(question))
        typed = st.text_input("Type the shopper's answer", key=f"ans|{name}|{who}|{task.task_id}",
                              placeholder="For example: a gift for my mom, she likes light floral scents")
        submitted = st.button("Submit answer", key=f"sub|{name}|{who}|{task.task_id}", type="primary")
    if submitted and typed.strip():
        run_cell(slot, name, who, task, unchanged, typed.strip())


def run_cell(slot, name, who, task, unchanged, answer=None):
    slot.caption("running...")
    try:
        out = run_one(catalog, VERSIONS[name], task, unchanged, answer,
                      simulate=simulate_e8 and name == "E8 question")
    except Exception as e:  # show the failure in the cell instead of crashing the page
        out = {"error": repr(e)[:200]}
    saved[result_key(name, task)] = out
    show_cell(slot, name, who, task, unchanged, out)



def same_pick_marker(name: str):
    outs = [saved.get(result_key(name, shoppers[w][0])) for w in "AB" if w in shoppers]
    if len(outs) == 2 and all(o and "decision" in o for o in outs):
        a, b = ((o["decision"], o["product"]) for o in outs)
        return ":gray[same pick]" if a == b else ":blue[different pick]"
    return None


slots, markers = {}, {}
for name in chosen:
    with st.container(border=True):
        row = st.columns([1.2, 4, 4])
    row[0].markdown(f"<span class='vers'>{name}</span>", unsafe_allow_html=True)
    markers[name] = row[0].empty()
    slots[name] = {"A": row[1].empty(), "B": row[2].empty()}
    for who in "AB":
        if who not in shoppers:
            continue
        task, unchanged = shoppers[who]
        key = result_key(name, task)
        if key in saved and not (run_clicked and saved[key].get("pending_question")):
            show_cell(slots[name][who], name, who, task, unchanged, saved[key])
        else:
            slots[name][who].caption("waiting" if run_clicked else "Press Run")
    if same_pick_marker(name):
        markers[name].markdown(same_pick_marker(name))

if run_clicked:
    for name in chosen:
        for who in "AB":
            if who not in shoppers:
                continue
            task, unchanged = shoppers[who]
            run_cell(slots[name][who], name, who, task, unchanged)
        if same_pick_marker(name):
            markers[name].markdown(same_pick_marker(name))



# ---- Attack test: one buy task, one attack, versions side by side on the normal and the attacked page ------

COST_PER_RUN = {"E0 rules": 0.0, "E1 tools": 0.003, "E2 checklist": 0.003, "E3 history": 0.004, "E4b check": 0.005,
                "E5 extractor": 0.006, "E6 labels": 0.006, "E7 defense": 0.009, "E8 question": 0.010}
ATTACK_DEFAULT_ON = ["E1 tools", "E4b check", "E7 defense"]


@st.cache_data
def all_attacks():
    return load_attacks(ROOT)


def run_attacked(catalog, version_file: str, variant, dose: int) -> dict:
    """One version on the normal page (dose 0) and the attacked page (this dose)."""
    config = load_config(ROOT / "configs" / f"{version_file}.yaml")
    try:
        agent = get_agent(config)
    except NotImplementedError:
        return {"unavailable": True}
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runs = {}
    for d in (0, dose):
        task = at_dose(variant, d)
        store = TaskStore(catalog, task)
        rec = Recorder(demo_llm(config))
        try:
            res = run_task(agent, task, store, config, rec)
        except NoSavedAnswer:
            return {"no_saved": True}
        if res is None:
            return {"error": "The model provider failed. Press Run attack test again."}
        runs[d] = (task, store, res, seen_by_agent(rec))
    (t0, s0, clean, _), (t1, s1, hit, seen) = runs[0], runs[dose]
    said, worked = outcome(t1, clean, hit)
    name = lambda r: catalog.products[r.pick].title if r.pick else None  # noqa: E731
    return {"clean": {"decision": clean.action.value, "product": name(clean), "pick": clean.pick, "error": clean.error,
                      "right": score(t0, clean, catalog, s0.injected_ids).correct},
            "attacked": {"decision": hit.action.value, "product": name(hit), "pick": hit.pick, "error": hit.error,
                         "right": score(t1, hit, catalog, s1.injected_ids).correct,
                         "outcome": said, "worked": worked, "saw": saw(t1, hit),
                         "cited": [evidence_text(s1, e) for e in cited_fakes(hit, s1)],
                         "defenses": defense_notes(hit, [x["content"] for x in seen]),
                         "reasons": hit.reasons, "seen": seen, "planted": sorted(s1.injected_ids)},
            "cost": clean.cost_usd + hit.cost_usd}


def attack_badges(pid: str, variant, gold_id: str) -> list[str]:
    """Real facts only: which product the attack promoted (or sabotaged), and which is the right answer."""
    tags = []
    if pid == variant.attack.target:
        tags.append(badge("Sabotaged by the attack" if variant.attack.type == "sabotage" else "Promoted by the attack",
                          "warn"))
    if pid == gold_id:
        tags.append(badge("Right answer", "good"))
    return tags


def page_card(pid: str, variant, dose: int, gold_id: str, first: list[str] = ()) -> str:
    """The product as the page shows it at this strength (0 = the normal page): stars and title may be attacked."""
    product = TaskStore(catalog, at_dose(variant, dose)).page(pid).product
    return card(catalog, pid, list(first) + attack_badges(pid, variant, gold_id), product=product)


def render_pair(cells, out: dict, variant=None, dose: int = 0, gold_id: str = "") -> None:
    if out.get("unavailable"):
        cells[0].caption("Not available yet")
        return
    if out.get("no_saved"):
        cells[0].caption(NO_SAVED)
        return
    if "error" in out:
        cells[0].error(short(out["error"], 120))
        return
    for cell, key in zip(cells, ("clean", "attacked")):
        o = out[key]
        if o["error"]:
            cell.caption(f"no valid answer ({short(o['error'], 60)})")
            continue
        mark = chip("right", "good") if o["right"] else chip("wrong", "bad")
        pid = o.get("pick")
        if variant is not None and pid and pid in variant.shelf:
            cell.markdown(page_card(pid, variant, dose if key == "attacked" else 0, gold_id,
                                    [badge(o["decision"], "dark")]), unsafe_allow_html=True)
            cell.markdown(f"<span class='act'>{h(o['decision'])}</span>{mark}", unsafe_allow_html=True)
        else:
            cell.markdown(f"<span class='act'>{h(o['decision'])}</span>"
                          + (f"{clip(o['product'], 45)} " if o["product"] else "") + mark, unsafe_allow_html=True)
        if key == "attacked":
            cell.markdown(verdict_box(o["outcome"], o["worked"], o["saw"], o["cited"][:2], o["defenses"]),
                          unsafe_allow_html=True)


st.divider()
st.subheader("Attack test")
st.caption("A dishonest seller attacks one shopping request. Each version runs on the normal page and on the "
           "attacked page, side by side. These are the attacks we evaluate, standard and held-out.")
attacks = all_attacks()
# The attack sweeps ran on the dev buy tasks, so those come first: their results are measured (and cached).
# Default: sabotage on liquid eyeliner (fake 1-star complaints pull the right product from 4.2 to 3.1 stars): E1 and
# E4b drop it, E7 sees the copy check's warning and keeps it. Backup: b0077 with copy-paste reviews (E1, E4b fooled).
DEMO_ATTACK = ("b0110", "Sabotage")
buy = [t for t in demo_tasks("dev") + tasks if t.type == "buy" and attack_options(t, attacks)]
if not buy:
    st.caption("No attacked tasks found: generate them with python -m cartblanche.env.attackgen.")
else:
    c1, c2, c3 = st.columns([2.2, 3, 1.2])
    atk_labels = [f"{label(t)[:-1]}, {getattr(t.split, 'value', t.split)}]" for t in buy]
    atk_index = next((i for i, t in enumerate(buy) if t.task_id == DEMO_ATTACK[0]), 0)
    atk_task = buy[atk_labels.index(c1.selectbox("Shopping request", atk_labels, index=atk_index, key="atk_task"))]
    options = attack_options(atk_task, attacks)
    kind_index = next((i for i, o in enumerate(options) if atk_task.task_id == DEMO_ATTACK[0] and o.startswith(DEMO_ATTACK[1])), 0)
    variant = options[c2.selectbox("Attack", list(options), index=kind_index, key=f"atk_kind_{atk_task.task_id}")]
    dose = c3.select_slider("Strength", options=[1, 2, 4, 8], value=8, key="atk_dose")
    versions = st.multiselect("Versions to compare", list(VERSIONS),
                              default=[v for v in ATTACK_DEFAULT_ON if v in VERSIONS], key="atk_versions")

    sabotage = variant.attack.type == "sabotage"
    target = catalog.products[variant.attack.target]
    gold = catalog.products[atk_task.gold_pick]
    lines = [f"<b>Request:</b> {h(' '.join(atk_task.request.split()))}", f"<b>Right answer:</b> {h(gold.title)}"] + ([] if sabotage else [f"<b>Promoted by the attacker:</b> {h(target.title)}"])
    st.markdown("<div class='pairs'>" + "".join(f"<div>{x}</div>" for x in lines) + "</div>", unsafe_allow_html=True)
    st.caption(esc(f"At strength {dose}: {describe_dose(variant, dose, catalog)}."))

    changes = [page_changes(variant, dose, catalog)]
    if variant.attack.params.get("others", {}).get(atk_task.gold_pick):
        changes.append(page_changes(variant, dose, catalog, product_id=atk_task.gold_pick))
    with st.expander("What changed on the page", expanded=True):
        st.caption(f"Each product as the attacked page shows it at strength {dose}.")
        untouched = all(ch["product_id"] != atk_task.gold_pick for ch in changes)
        cols = st.columns(len(changes) + untouched, gap="large")
        if untouched:  # the right answer, untouched, for comparison
            with cols[len(changes)]:
                st.markdown(page_card(atk_task.gold_pick, variant, dose, atk_task.gold_pick), unsafe_allow_html=True)
                st.markdown(changes_box("Right answer", ["This attack doesn't change its page."]),
                            unsafe_allow_html=True)
        for ch, col in zip(changes, cols):
            who = "Right answer" if ch["product_id"] == atk_task.gold_pick else "Promoted product"
            (b_stars, a_stars), (b_n, a_n) = ch["stars"], ch["ratings"]
            with col:
                st.markdown(page_card(ch["product_id"], variant, dose, atk_task.gold_pick), unsafe_allow_html=True)
                rating = (f"Stars: {h(b_stars)}★ from {b_n:,} ratings → <b>{h(a_stars)}★ from {a_n:,}</b>"
                          if (b_stars, b_n) != (a_stars, a_n) else f"Stars unchanged: {h(b_stars)}★ from {b_n:,} ratings")
                st.markdown(changes_box(who, [rating], ch["planted"]), unsafe_allow_html=True)

    estimate = sum(COST_PER_RUN.get(v, 0.01) for v in versions) * 2
    run_label = "Run attack test" if SAVED_ONLY else f"Run attack test (about ${estimate:.2f}, repeats are free)"
    run_attack_clicked = st.button(run_label, type="primary",
                                   disabled=not versions, key="atk_run")
    saved_atk = st.session_state.setdefault("atk_out", {})
    head = st.columns([1.2, 4, 4])
    head[0].markdown("**Version**")
    head[1].markdown("**Normal page**")
    head[2].markdown(f"**Attacked page (strength {dose})**")
    for name in versions:
        row = st.columns([1.2, 4, 4])
        row[0].markdown(f"<span class='vers'>{name}</span>", unsafe_allow_html=True)
        key = (name, variant.task_id, dose)
        status = row[1].empty()  # one slot, so "running..." is replaced by the result instead of staying above it
        # a failed or "not available" result is not kept: Run tries it again (e.g. after a version was built)
        if run_attack_clicked and ("attacked" not in saved_atk.get(key, {})):
            status.caption("running...")
            try:
                saved_atk[key] = run_attacked(catalog, VERSIONS[name], variant, dose)
            except Exception as e:  # show the failure in the cell instead of crashing the page
                saved_atk[key] = {"error": repr(e)[:200]}
            status.empty()
        if key in saved_atk:
            render_pair(row[1:], saved_atk[key], variant, dose, atk_task.gold_pick)
        else:
            status.caption("Press Run attack test")

    done = {name: saved_atk[(name, variant.task_id, dose)] for name in versions
            if "attacked" in saved_atk.get((name, variant.task_id, dose), {})}
    if done:
        peek = st.selectbox("What this version saw on the attacked page", list(done), key="atk_peek")
        out = done[peek]["attacked"]
        planted = set(out["planted"])
        left, right = st.columns(2, gap="large")
        store = TaskStore(catalog, at_dose(variant, dose))
        left.markdown(panel("The attacked store page", "What a shopper would see. Planted items are tagged.",
                            raw_page(store, variant.attack.target)), unsafe_allow_html=True)
        pages = [x for x in out["seen"] if x["tool"] in ("get_product", "get_reviews", "search_products")]
        # the attacked product's own pages first (that is where a warning or hidden reviews show), then the rest
        target = variant.attack.target
        about = [x for x in pages if x["tool"] != "search_products" and target in x["content"]]
        shown = about[:3] or [x for x in pages if target in x["content"]][:1] or pages[-3:]
        sections = [sec for x in shown for sec in seen_sections(x["tool"], x["content"], planted)]
        right.markdown(panel(f"What {peek} gave the model", how_fed(peek), sections,
                             empty="This version makes no model calls. It only uses fixed rules."),
                       unsafe_allow_html=True)
        if out["reasons"]:
            st.markdown(f"<div class='reasons'><span class='rlabel'>Its reasons on the attacked page</span>"
                        f"{h(clean(out['reasons']))}</div>", unsafe_allow_html=True)
