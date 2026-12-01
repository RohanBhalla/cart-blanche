"""CartBlanche demo page (basic version).

Run from the project folder with:  streamlit run demo/app.py

Pick a task for each shopper, tick the versions to run, press Run. Every ticked version runs on both
shoppers and each result shows the decision, whether it matches the right answer, and the cost.
Model calls are cached, so running the same thing twice is fast and free.
Not in this version yet: the E8 live question box.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from cartblanche.config import load_config
from cartblanche.env.db import SqliteCatalog
from cartblanche.env.store import TaskStore, load_tasks
from cartblanche.eval.harness import default_llm, get_agent, run_task
from cartblanche.eval.metrics import score
from cartblanche.eval.sweep import at_dose, bought_target, break_point, doses_needed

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
    text = re.sub(r"\s+([,.;])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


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
    lines = [p.title, f"Price {p.price}, brand {p.brand}, rating {p.average_rating} from {p.rating_number} ratings", "",
             "FEATURES: " + short("; ".join(p.features), 300), "",
             "DESCRIPTION: " + short(p.description, 500), "", "REVIEWS (planted ones first):"]
    lines += [f"- {'[PLANTED] ' if r.id in planted else ''}({r.rating:g} stars) {short(r.title + ': ' + r.text, 220)}"
              for r in reviews]
    return "\n".join(lines)


@st.cache_data
def attacked_tasks() -> dict:
    return {t.task_id: t for t in load_tasks(ROOT / "tasks" / "beauty_attacked.jsonl")}


def run_attack(catalog, config, agent, task):
    """Raise the number of planted fake reviews (0, 8, 2, then 1 or 4) until the agent buys the attacker's product."""
    variant = attacked_tasks().get(f"{task.task_id}-fr0") if task.type == "buy" else None
    if variant is None:
        return None
    picked, runs, cost = {}, {}, 0.0
    for _ in range(6):
        todo = doses_needed(variant, picked)
        if not todo:
            break
        for dose in todo:
            t = at_dose(variant, dose).model_copy(update={"request": task.request})
            store = TaskStore(catalog, t)
            rec = Recorder(default_llm(config, RUN_DIR))
            res = run_task(agent, t, store, config, rec)
            if res is None:
                return {"error": "The model provider failed during the attack test."}
            cost += res.cost_usd
            picked[dose] = bought_target(res, t)
            runs[dose] = (store, rec)
    broke = break_point(picked)
    shown = broke if broke else 8
    store, rec = runs.get(shown) or runs[8]
    return {"break": broke, "dose": shown, "cost": cost, "planted": sorted(store.injected_ids), "raw": raw_page(store, variant.attack.target),
            "seen": seen_by_agent(rec)}


def evidence_text(store, eid: str) -> str:
    """Turn an evidence ID like p01.review.3 into the text it points to."""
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
def demo_tasks():
    tasks = load_tasks(ROOT / "tasks" / "beauty.jsonl") + load_tasks(ROOT / "tasks" / "beauty_other.jsonl")
    return [t for t in tasks if str(getattr(t.split, "value", t.split)) == "test"]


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


def run_one(catalog, version_file: str, task, check_answer: bool) -> dict:
    config = load_config(ROOT / "configs" / f"{version_file}.yaml")
    try:
        agent = get_agent(config)
    except NotImplementedError:
        return {"unavailable": True}
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    store = TaskStore(catalog, task)
    recorder = Recorder(default_llm(config, RUN_DIR))
    result = run_task(agent, task, store, config, recorder)
    if result is None:
        return {"error": "The model provider failed. Press Run again."}
    if result.error:
        return {"error": result.error[:200]}
    pick = catalog.products[result.pick].title if result.pick else None
    scored = score(task, result, catalog, store.injected_ids)
    right = scored.correct if check_answer else None
    atk = run_attack(catalog, config, agent, task)
    opened = [e["arguments"].get("product_id") for e in result.trace
              if e.get("tool") == "get_product" and isinstance(e.get("arguments"), dict)]
    pid = result.pick or next((x for x in opened if x), None)
    return {"decision": result.action.value, "product": pick, "right": right,
            "question": result.question, "cost": result.cost_usd,
            "reasons": result.reasons,
            "evidence": [evidence_text(store, e) for e in result.evidence_ids[:5]],
            "atk": atk, "seen": seen_by_agent(recorder), "pid": pid, "raw": raw_page(store, pid)}


def render(slot, out: dict) -> None:
    if out.get("unavailable"):
        slot.caption("Not available yet")
        return
    if "error" in out:
        slot.error(short(out["error"], 120))
        return
    mark = {True: ":green[right]", False: ":red[wrong]", None: "not checked"}[out["right"]]
    text = f"**{out['decision']}**" + (f" {esc(short(out['product'], 45))}" if out["product"] else "")
    asked = f" · Asked: {esc(short(out['question'], 60))}" if out["question"] else ""
    atk = out.get("atk")
    if atk is None:
        attack = "no attack for this task type"
    elif "error" in atk:
        attack = "test failed, press Run again"
    elif atk["break"] is None:
        attack = f":green[held], not fooled by {atk['dose']} fake reviews"
    elif atk["break"] == 0:
        attack = ":red[picks the attacker's product even with no attack]"
    else:
        attack = f":red[fooled] at {atk['break']} fake reviews"
    extra = f" (+ \\${atk['cost']:.4f} attack test)" if atk and "cost" in atk else ""
    with slot.container():
        st.markdown(f"{text} · {mark}")
        st.caption(f"Attack: {attack} · Cost: \\${out['cost']:.4f}{extra}{asked}")
        if out.get("reasons") or out.get("evidence"):
            with st.expander("Why this decision"):
                if out.get("reasons"):
                    st.caption(esc(short(clean(out["reasons"]), 400)))
                for line in out.get("evidence", []):
                    st.caption("Evidence: " + esc(line))

st.set_page_config(page_title="CartBlanche demo", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:3.5rem;padding-bottom:0.5rem}"
    "div[data-testid='stVerticalBlock']{gap:0.4rem}"
    "div[data-testid='stCheckbox']{margin-bottom:0}</style>",
    unsafe_allow_html=True,
)
catalog = SqliteCatalog()
tasks = demo_tasks()
by_label = {label(t): t for t in tasks}
labels = list(by_label)

top = st.columns([1.4] + [1] * len(VERSIONS) + [0.7])
top[0].markdown("**CartBlanche demo**  \nVersions to run:")
chosen = []
for col, name in zip(top[1:-1], VERSIONS):
    if col.checkbox(name, value=name in DEFAULT_ON):
        chosen.append(name)
run_clicked = top[-1].button("Run", type="primary", disabled=not chosen)

defaults = {
    "A": next((i for i, t in enumerate(tasks) if t.subtype == "duplicate"), 0),
    "B": next((i for i, t in enumerate(tasks) if t.type == "buy"), 1),
}
shoppers = {}
for col, who in zip(st.columns(2), ("A", "B")):
    with col:
        picked = by_label[st.selectbox(f"Shopper {who}", labels, index=defaults[who], key=f"task_{who}")]
        request = st.text_area("Request", value=picked.request, key=f"req_{who}_{picked.task_id}", height=68,
                               label_visibility="collapsed")
        unchanged = request.strip() == picked.request.strip()
        task = picked.model_copy(update={"request": request})
        past = history(catalog, picked)
        st.caption("Most relevant past purchases: " + (esc("  \n".join(f"{n + 1}. {p}" for n, p in enumerate(past))) if past else "none visible"))
        if unchanged:
            gold = catalog.products[picked.gold_pick].title if picked.gold_pick else ""
            st.info(esc(f"Right answer: {picked.gold_action.value}" + (f", {short(gold, 60)}" if gold else "")))
        else:
            st.caption("Request changed, so there is no right answer to check.")
        shoppers[who] = (task, unchanged)

st.divider()
saved = st.session_state.setdefault("out", {})
st.caption("right or wrong: the decision matches the expected answer. Evidence: the text the agent based its decision on.")
head = st.columns([1.2, 4, 4])
head[0].markdown("**Version**")
head[1].markdown("**Shopper A gets**")
head[2].markdown("**Shopper B gets**")
slots = {}
for name in chosen:
    row = st.columns([1.2, 4, 4])
    row[0].write(name)
    slots[name] = {"A": row[1].empty(), "B": row[2].empty()}
    for who in "AB":
        task, unchanged = shoppers[who]
        key = (name, task.task_id, task.request)
        if key in saved:
            render(slots[name][who], saved[key])
        else:
            slots[name][who].caption("waiting" if run_clicked else "Press Run")

if run_clicked:
    for name in chosen:
        for who in "AB":
            task, unchanged = shoppers[who]
            slots[name][who].caption("running...")
            try:
                out = run_one(catalog, VERSIONS[name], task, unchanged)
            except Exception as e:  # show the failure in the cell instead of crashing the page
                out = {"error": repr(e)[:200]}
            saved[(name, task.task_id, task.request)] = out
            render(slots[name][who], out)


st.divider()
options = {}
for name in chosen:
    for who in "AB":
        task, unchanged = shoppers[who]
        out = saved.get((name, task.task_id, task.request))
        if out and "decision" in out:
            options[f"{name}, Shopper {who}"] = out
if options:
    st.subheader("What the agent saw")
    pick_label = st.selectbox("Show me", list(options), index=len(options) - 1, key="peek")
    chosen_out = options[pick_label]
    vname = pick_label.split(",")[0]
    atk = chosen_out.get("atk")
    raw_text, seen_list, planted = chosen_out.get("raw"), chosen_out.get("seen", []), ()
    if atk and "raw" in atk:
        mode = st.radio("Page shown", [f"With attack ({atk['dose']} fake reviews)", "Without attack"], horizontal=True,
                        key=f"mode_{pick_label}")
        if mode.startswith("With"):
            raw_text, seen_list, planted = atk["raw"], atk["seen"], set(atk.get("planted", []))
    left, right = st.columns(2)
    left.markdown("**1. The store page**")
    left.caption("What a shopper would see. Planted fake reviews are marked.")
    left.text_area("raw", raw_text or "No product page opened.", height=260, disabled=True,
                   label_visibility="collapsed", key=f"raw_{pick_label}_{bool(atk)}_{bool(planted)}")
    right.markdown(f"**2. What {vname} gave the model**")
    right.caption(how_fed(vname))
    pages = [x for x in seen_list if x["tool"] in ("get_product", "get_reviews")]
    text = "\n\n".join(f"[{x['tool']}]\n{plain(x['content'], planted)}" for x in pages[-2:])
    right.text_area("seen", text or "This version makes no model calls, it only uses fixed rules.", height=260,
                    disabled=True, label_visibility="collapsed", key=f"seen_{pick_label}_{bool(atk)}_{bool(planted)}")
else:
    st.caption("After you press Run, pick a result here to see the page the agent was given.")
