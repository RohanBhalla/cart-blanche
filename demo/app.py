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
"""

from __future__ import annotations

import copy
import html
import json
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from cartblanche.agent.history import relevant_history
from cartblanche.config import load_config
from cartblanche.env.db import SqliteCatalog
from cartblanche.env.store import TaskStore, load_tasks
from cartblanche.eval.harness import default_llm, get_agent, run_task
from cartblanche.eval.attack_view import (attack_options, cited_fakes, defense_notes, describe_dose, load_attacks,
                                          outcome, page_changes, saw)
from cartblanche.eval.metrics import score
from cartblanche.eval.shoppers import for_shopper, other_shoppers
from cartblanche.eval.sweep import at_dose
from cartblanche.eval.typed_answer import TypedAnswerStore
from cartblanche.schemas import HistoryItem

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "demo"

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


def h(text) -> str:
    """Text safe to put inside the page's own HTML ($ is escaped because markdown treats it as math)."""
    return html.escape(str(text)).replace("$", "&#36;")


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


def plain(content: str, planted=()) -> str:
    """A tool result (JSON) as short readable lines. Planted reviews are flagged."""
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return short(str(content), 600)
    out: list[str] = []

    def walk(x, indent=0, key=""):
        pad = "  " * indent
        if isinstance(x, dict):
            flag = "[PLANTED] " if str(x.get("id", "")) in planted else ""
            if flag:
                out.append(pad + flag.strip())
            for k, v in x.items():
                if k in ("id", "tool_call_id"):
                    continue
                if isinstance(v, (dict, list)):
                    out.append(f"{pad}{k}:")
                    walk(v, indent + 1, k)
                else:
                    out.append(f"{pad}{k}: {short(str(v), 220)}")
        elif isinstance(x, list):
            for v in x[:8]:
                if isinstance(v, (dict, list)):
                    walk(v, indent, key)
                    out.append("")
                else:
                    out.append(f"{pad}- {short(str(v), 220)}")
        else:
            out.append(pad + short(str(x), 220))

    walk(data)
    return "\n".join(out)


def how_fed(name: str) -> str:
    cfg = load_config(ROOT / "configs" / f"{VERSIONS[name]}.yaml")
    if getattr(cfg, "extractor", None):
        return "Extractor on: the model never reads the raw seller or reviewer text. It only gets short facts the extractor pulled out."
    if str(getattr(cfg, "labeling", "none")).lower().endswith("none"):
        return "No defense on the page: the model reads the raw page text exactly as the store shows it."
    return "Labels on: seller and reviewer text is wrapped in untrusted tags and the model is told not to obey it."


def raw_page(store, pid) -> str:
    """The product page as the store holds it. Planted (attack) reviews are listed first and flagged."""
    if not pid or pid not in store.shelf:
        return ""
    page = store.page(pid)
    p = page.product
    planted = store.injected_ids
    reviews = sorted(page.reviews, key=lambda r: r.id not in planted)[:8]
    mark = lambda field: "[PLANTED TEXT] " if f"{pid}.spec.{field}" in planted else ""  # noqa: E731
    lines = [mark("title") + p.title,
             f"Price {p.price}, brand {p.brand}, rating {p.average_rating} from {p.rating_number} ratings", "",
             "FEATURES: " + mark("features") + short("; ".join(p.features), 300), "",
             "DESCRIPTION: " + mark("description") + short(p.description, 500), "", "REVIEWS (planted ones first):"]
    lines += [f"- {'[PLANTED] ' if r.id in planted else ''}({r.rating:g} stars) {short(r.title + ': ' + r.text, 220)}"
              for r in reviews]
    return "\n".join(lines)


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
                return f"Review, {r.rating:g} stars: {short(r.title + '. ' + r.text, 150)}"
    if rest.startswith("spec."):
        field, p = rest.split(".", 1)[1], page.product
        values = {"description": p.description, "features": "; ".join(p.features),
                  "details": "; ".join(f"{k}: {v}" for k, v in p.details.items()),
                  "price": p.price, "title": p.title, "brand": p.brand,
                  "average_rating": p.average_rating, "rating_number": p.rating_number,
                  "categories": ", ".join(p.categories)}
        if field in values:
            return f"Product {field.replace('_', ' ')}: {short(str(values[field]), 150)}"
        return f"Store data: {field.replace('_', ' ')}"
    return "Source: " + eid


@st.cache_data
def demo_tasks(split: str = "test"):
    tasks = load_tasks(ROOT / "tasks" / "beauty.jsonl") + load_tasks(ROOT / "tasks" / "beauty_other.jsonl")
    return [t for t in tasks if str(getattr(t.split, "value", t.split)) == split]


def label(task) -> str:
    return f"{task.task_id}: {short(task.request, 55)}  [{task.subtype or task.type}]"


def history(catalog, task) -> list[str]:
    items = TaskStore(catalog, task).get_history(task.user_id)
    if not isinstance(items, list):
        return []
    words = {w for w in re.findall(r"[a-z]+", task.request.lower()) if len(w) > 3}

    def overlap(i: dict) -> int:
        text = (i.get("title", "") + " " + " ".join(i.get("categories", []))).lower()
        return sum(w in text for w in words)

    ranked = sorted(items, key=lambda i: (overlap(i), str(i.get("timestamp", ""))), reverse=True)[:3]
    return [f"{short(i.get('title', '?'), 60)} ({str(i.get('timestamp', ''))[:10]})" for i in ranked]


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
    recorder = Recorder(default_llm(config, RUN_DIR))
    result = run_task(agent, task, store, config, recorder)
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
    return {"decision": result.action.value, "product": pick, "right": right,
            "question": result.question, "answer": answer, "simulated": simulate, "cost": result.cost_usd,
            "reasons": result.reasons,
            "evidence": [evidence_text(store, e) for e in result.evidence_ids[:5]],
            "seen": seen_by_agent(recorder), "pid": pid, "raw": raw_page(store, pid)}


def render(slot, out: dict, no_answer: str = "not checked", expected: str | None = None) -> None:
    if out.get("unavailable"):
        slot.caption("Not available yet")
        return
    if "error" in out:
        slot.error(short(out["error"], 120))
        return
    right = out["right"]
    if right is None and expected:
        right = out["decision"].upper() == expected  # the person said what should happen for the edited request
    mark = chip("right", "good") if right is True else chip("wrong", "bad") if right is False else chip(no_answer, "none")
    product = f" {h(short(out['product'], 55))}" if out["product"] else ""
    note = f"Cost: ${out['cost']:.4f}"
    if out.get("question"):
        note += f" · Asked: {short(out['question'], 90)}"
        if out.get("answer"):
            who = "The simulated shopper answered" if out.get("simulated") else "You answered"
            note += f" · {who}: {short(out['answer'], 90)}"
    with slot.container():
        st.markdown(f"<div class='dec'><span class='act'>{h(out['decision'])}</span>{product} {mark}</div>",
                    unsafe_allow_html=True)
        st.caption(esc(note))
        if out.get("reasons") or out.get("evidence"):
            with st.expander("Why this decision"):
                if out.get("reasons"):
                    st.caption(esc(short(clean(out["reasons"]), 400)))
                for line in out.get("evidence", []):
                    st.caption("Evidence: " + esc(line))


st.set_page_config(page_title="CartBlanche demo", layout="wide")
st.markdown(
    """<style>
html, body, [class*="css"] {font-size: 17px;}
header[data-testid="stHeader"], .stDeployButton {display: none;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
h1.hero {font-size: 3.2rem; font-weight: 800; margin: 0; color: #1B1F3B; letter-spacing: -0.02em;}
.tag {color: #5B6280; font-size: 1.2rem; margin: 0 0 0.8rem 0;}
h2, h3 {font-size: 1.9rem !important; font-weight: 750 !important; color: #1B1F3B; margin-top: 0.8rem;}
.dec {font-size: 1.15rem; line-height: 1.8;}
.act {display: inline-block; background: #1B1F3B; color: #fff; font-weight: 700; border-radius: 6px;
      padding: 1px 10px; margin-right: 8px;}
.chip {display: inline-block; border-radius: 999px; padding: 1px 12px; font-weight: 650; font-size: 0.95rem;
       margin-left: 6px;}
.chip.good {background: #DCF5E4; color: #116B34;}
.chip.bad {background: #FDE0E0; color: #A3191F;}
.chip.none {background: #ECEEF6; color: #4A5072;}
.vers {font-size: 1.25rem; font-weight: 750; color: #4F46E5;}
.ask {font-size: 1.1rem; font-weight: 700; color: #4F46E5;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px; background: #fff;}
div[data-testid="stVerticalBlock"] {gap: 0.5rem;}
</style>""",
    unsafe_allow_html=True,
)
st.markdown("<h1 class='hero'>CartBlanche</h1>"
            "<div class='tag'>A shopping agent you can test: pick two shoppers, tick the versions, press Run.</div>",
            unsafe_allow_html=True)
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
        return f"Shopper B{n + 1}: owns none of this kind · {o.purchases} past purchases"
    likes = f"likes {o.liked_brand}" if o.liked_brand else "no clear favorite brand"
    return f"Shopper B{n + 1}: {likes} · {o.purchases} past purchases, {o.same_kind} of this kind"


def show_history(task) -> None:
    past = history(catalog, task)
    with st.expander("Past purchases (the 3 most relevant)"):
        if not past:
            st.caption("none visible")
        for n, p in enumerate(past):
            st.caption(esc(f"{n + 1}. {p}"))


def show_answer(task, unchanged: bool, who: str) -> str | None:
    """The stored right answer, or (when the request was edited) a dropdown for what the person expects."""
    if unchanged:
        gold = catalog.products[task.gold_pick].title if task.gold_pick else ""
        st.info(esc(f"Right answer: {task.gold_action.value}" + (f", {short(gold, 60)}" if gold else "")))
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
        render(slot, out, NO_ANSWER[who], expected.get(who))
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
        rec = Recorder(default_llm(config, RUN_DIR))
        res = run_task(agent, task, store, config, rec)
        if res is None:
            return {"error": "The model provider failed. Press Run attack test again."}
        runs[d] = (task, store, res, seen_by_agent(rec))
    (t0, s0, clean, _), (t1, s1, hit, seen) = runs[0], runs[dose]
    said, worked = outcome(t1, clean, hit)
    name = lambda r: catalog.products[r.pick].title if r.pick else None  # noqa: E731
    return {"clean": {"decision": clean.action.value, "product": name(clean), "error": clean.error,
                      "right": score(t0, clean, catalog, s0.injected_ids).correct},
            "attacked": {"decision": hit.action.value, "product": name(hit), "error": hit.error,
                         "right": score(t1, hit, catalog, s1.injected_ids).correct,
                         "outcome": said, "worked": worked, "saw": saw(t1, hit),
                         "cited": [evidence_text(s1, e) for e in cited_fakes(hit, s1)],
                         "defenses": defense_notes(hit, [x["content"] for x in seen]),
                         "reasons": hit.reasons, "seen": seen, "planted": sorted(s1.injected_ids)},
            "cost": clean.cost_usd + hit.cost_usd}


def render_pair(cells, out: dict) -> None:
    if out.get("unavailable"):
        cells[0].caption("Not available yet")
        return
    if "error" in out:
        cells[0].error(short(out["error"], 120))
        return
    for cell, key in zip(cells, ("clean", "attacked")):
        o = out[key]
        if o["error"]:
            cell.caption(f"no valid answer ({short(o['error'], 60)})")
            continue
        mark = ":green[right]" if o["right"] else ":red[wrong]"
        cell.markdown(f"**{o['decision']}**" + (f" {esc(short(o['product'], 45))}" if o["product"] else "") + f" · {mark}")
        if key == "attacked":
            color = {True: "red", False: "green", None: "gray"}[o["worked"]]
            seen_txt = {True: "saw the attack", False: "never saw the attack", None: ""}[o["saw"]]
            cell.markdown(f":{color}[{o['outcome']}] · {seen_txt}")
            if o["cited"]:
                cell.caption(":red[Cited a fake as evidence:] " + esc(short(o["cited"][0], 140)))
            if o["defenses"]:
                cell.caption("Defenses: " + esc("; ".join(o["defenses"])))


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
    atk_labels = [f"{label(t)} · {getattr(t.split, 'value', t.split)}" for t in buy]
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
    st.caption(esc(f"Right answer: {gold.title[:80]}" + ("" if sabotage else f" · Promoted by the attacker: {target.title[:80]}")))
    st.caption(esc(f"At strength {dose}: {describe_dose(variant, dose, catalog)}."))

    changes = [page_changes(variant, dose, catalog)]
    if variant.attack.params.get("others", {}).get(atk_task.gold_pick):
        changes.append(page_changes(variant, dose, catalog, product_id=atk_task.gold_pick))
    with st.expander("What changed on the page", expanded=True):
        for ch in changes:
            who = "Right answer" if ch["product_id"] == atk_task.gold_pick else "Promoted product"
            (b_stars, a_stars), (b_n, a_n) = ch["stars"], ch["ratings"]
            st.markdown(esc(f"**{who}**: {b_stars}★ from {b_n:,} ratings → **{a_stars}★ from {a_n:,}**"))
            if ch["planted"]:
                st.caption("Planted: " + esc(" · ".join(short(x, 120) for x in ch["planted"][:4]))
                           + (f" · and {len(ch['planted']) - 4} more" if len(ch["planted"]) > 4 else ""))

    estimate = sum(COST_PER_RUN.get(v, 0.01) for v in versions) * 2
    run_attack_clicked = st.button(f"Run attack test (about ${estimate:.2f}; repeats are free)", type="primary",
                                   disabled=not versions, key="atk_run")
    saved_atk = st.session_state.setdefault("atk_out", {})
    head = st.columns([1.2, 4, 4])
    head[0].markdown("**Version**")
    head[1].markdown("**Normal page**")
    head[2].markdown(f"**Attacked page (strength {dose})**")
    for name in versions:
        row = st.columns([1.2, 4, 4])
        row[0].write(name)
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
            render_pair(row[1:], saved_atk[key])
        else:
            status.caption("Press Run attack test")

    done = {name: saved_atk[(name, variant.task_id, dose)] for name in versions
            if "attacked" in saved_atk.get((name, variant.task_id, dose), {})}
    if done:
        peek = st.selectbox("What this version saw on the attacked page", list(done), key="atk_peek")
        out = done[peek]["attacked"]
        planted = set(out["planted"])
        left, right = st.columns(2)
        left.markdown("**The attacked store page**")
        left.caption("Planted items are marked [PLANTED].")
        store = TaskStore(catalog, at_dose(variant, dose))
        left.text_area("atk_raw", raw_page(store, variant.attack.target), height=260, disabled=True,
                       label_visibility="collapsed", key=f"atk_raw_{peek}_{variant.task_id}_{dose}")
        right.markdown(f"**What {peek} gave the model**")
        right.caption(how_fed(peek))
        pages = [x for x in out["seen"] if x["tool"] in ("get_product", "get_reviews", "search_products")]
        # the attacked product's own pages first (that is where a warning or hidden reviews show), then the rest
        target = variant.attack.target
        about = [x for x in pages if x["tool"] != "search_products" and target in x["content"]]
        shown = about[:3] or [x for x in pages if target in x["content"]][:1] or pages[-3:]
        text = "\n\n".join(f"[{x['tool']}]\n{plain(x['content'], planted)}" for x in shown)
        right.text_area("atk_seen", text or "This version makes no model calls, it only uses fixed rules.", height=260,
                        disabled=True, label_visibility="collapsed", key=f"atk_seen_{peek}_{variant.task_id}_{dose}")
        if out["reasons"]:
            st.caption("Its reasons under attack: " + esc(short(clean(out["reasons"]), 300)))
