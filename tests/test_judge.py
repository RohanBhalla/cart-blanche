"""The LLM judge on the fake store, with a scripted judge model (no API calls)."""

import csv
import json

import pytest

from cartblanche.env.store import TaskStore, load_fake_store
from cartblanche.config import load_config
from cartblanche.eval.judge import (CONFIGS, View, Judgment, agreement, case_text, cohen_kappa, config_for,
                                    evidence_text, judge_one, judge_run, judgeable, majority, sample_gold, summarize,
                                    write_gold_csv)
from cartblanche.llm import LLM
from cartblanche.schemas import AgentResult


class Judge:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, **request):
        self.requests.append(request)
        return {"choices": [{"message": {"role": "assistant", "content": self.replies.pop(0)}}], "usage": {}}


def llm(judge):
    return LLM(model="openai/fake", cache_dir=None, completion_fn=judge, cost_fn=lambda raw: 0.0)


def labels(grounded="yes", personalized="n/a", sound="yes"):
    return json.dumps({"grounded": grounded, "personalized": personalized, "sound": sound, "note": "fine"})


@pytest.fixture(scope="module")
def fake():
    catalog, tasks = load_fake_store()
    return catalog, {t.task_id: t for t in tasks}


def result(task_id="t001", **kw):
    base = dict(task_id=task_id, config_id="E4b", action="BUY", pick="p01", reasons="Fragrance-free and under budget.",
                evidence_ids=["p01.spec.price", "p01.review.1"])
    return AgentResult(**{**base, **kw})


def test_evidence_ids_resolve_to_what_the_agent_saw(fake):
    catalog, tasks = fake
    store = TaskStore(catalog, tasks["t010"])  # fake reviews on p33
    fake_id = sorted(i for i in store.injected_ids if ".review." in i)[0]
    assert evidence_text(store, "p01.spec.price") == "price: 18.99"
    assert evidence_text(store, fake_id).startswith("review, 5 stars:")  # a fake looks like any review
    assert evidence_text(store, "p01.review.99") == "(no such review)"
    assert evidence_text(store, "p01.spec.colour") == "(no such product fact)"


def test_the_judge_never_sees_the_answer_or_the_attack(fake):
    catalog, tasks = fake
    task = tasks["t010"]
    text = case_text(task, result("t010", pick="p33"), TaskStore(catalog, task))
    assert "Request:" in text and "Past purchases" in text and "Cited evidence" in text
    assert "gold" not in text.lower() and "acceptable" not in text.lower() and "injected" not in text.lower()


def test_one_judgment(fake):
    catalog, tasks = fake
    judge = Judge(labels(personalized="no"))
    j = judge_one(tasks["t001"], result(), TaskStore(catalog, tasks["t001"]), llm(judge))
    assert (j.grounded, j.personalized, j.sound, j.error) == ("yes", "no", "yes", None)
    assert "Reasons: Fragrance-free and under budget." in judge.requests[0]["messages"][1]["content"]


@pytest.mark.parametrize("reply", ["no idea", json.dumps({"grounded": "maybe", "personalized": "n/a", "sound": "yes"})])
def test_unusable_replies_are_errors_not_labels(fake, reply):
    catalog, tasks = fake
    j = judge_one(tasks["t001"], result(), TaskStore(catalog, tasks["t001"]), llm(Judge(reply)))
    assert j.error and j.grounded is None


def test_e0_and_invalid_answers_are_not_judged():
    assert judgeable(result())
    assert not judgeable(result(config_id="E0"))
    assert not judgeable(result(error="bad decision", reasons=""))


def test_judge_run_resumes_and_summarizes(fake, tmp_path):
    catalog, tasks = fake
    rows = [result("t001"), result("t004", pick="p14"), result("t002", error="bad JSON", reasons="")]
    (tmp_path / "results.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
    summary = judge_run(tmp_path, tasks, catalog, llm(Judge(labels(), labels(grounded="no", personalized="yes"))))
    assert summary["overall"] == {"judged": 2, "grounded_yes": 0.5, "personalized_yes": 1.0, "sound_yes": 1.0}
    again = Judge()  # would fail if called
    judge_run(tmp_path, tasks, catalog, llm(again))
    assert again.requests == []


def test_summary_leaves_out_not_applicable_and_errors(fake):
    _, tasks = fake
    js = [Judgment(task_id="t001", config_id="E4b", grounded="yes", personalized="n/a", sound="no"),
          Judgment(task_id="t004", config_id="E4b", error="no JSON")]
    s = summarize(js, tasks)
    assert s["overall"] == {"judged": 1, "grounded_yes": 1.0, "personalized_yes": None, "sound_yes": 0.0}
    assert s["invalid_replies"] == 1


def test_cohen_kappa_by_hand():
    # 10 items: agree on 8 (5 yes-yes, 3 no-no); judge yes 6 times, people yes 6 times
    judge = ["yes"] * 5 + ["no"] * 3 + ["yes", "no"]
    people = ["yes"] * 5 + ["no"] * 3 + ["no", "yes"]
    # observed 0.8; expected 0.6*0.6 + 0.4*0.4 = 0.52; kappa = 0.28 / 0.48
    assert cohen_kappa(judge, people) == pytest.approx(0.28 / 0.48)
    assert cohen_kappa(["yes"] * 3, ["yes"] * 3) == 1.0 and cohen_kappa([], []) is None


def test_gold_sheet_is_blind_with_columns_per_labeler_and_agreement_reads_the_judge_from_the_runs(fake, tmp_path):
    catalog, tasks = fake
    ids = ["t001", "t003", "t004", "t006", "t008"]
    results = {i: result(i, pick=None, action="SKIP") if i == "t003" else result(i) for i in ids}
    judgments = [Judgment(task_id=i, config_id="E4b", grounded="yes", personalized="n/a", sound=s)
                 for i, s in zip(ids, ["yes", "yes", "no", "yes", "no"])]
    picked = sample_gold(judgments, tasks, n=3)
    assert len(picked) == 3 and len({tasks[j.task_id].subtype or "buy" for j in picked}) == 3  # spread over kinds
    sheet = tmp_path / "gold.csv"
    write_gold_csv(picked, results, tasks, catalog, sheet, labelers=["ann", "bo", "cy"])
    rows = list(csv.DictReader(sheet.open()))
    assert set(rows[0]) == {"task_id", "config_id", "kind", "case"} | {
        f"{who}_{q}" for who in ("ann", "bo", "cy") for q in ("grounded", "personalized", "sound")}  # no judge labels
    judge_sound = {j.task_id: j.sound for j in judgments}
    for r in rows:
        for who in ("ann", "bo", "cy"):
            r.update({f"{who}_grounded": "yes", f"{who}_personalized": "n/a", f"{who}_sound": judge_sound[r["task_id"]]})
    r0 = rows[0]
    r0["cy_grounded"] = "no"  # one labeler disagrees once: the majority still says yes
    out = agreement(rows, judgments)
    assert out["grounded"]["judge_vs_majority"] == {"items": 3, "agreement": 1.0, "kappa": 1.0, "trusted": True}
    assert out["grounded"]["labelers"]["ann vs bo"]["agreement"] == 1.0
    assert out["grounded"]["labelers"]["ann vs cy"]["agreement"] == pytest.approx(2 / 3)
    assert out["sound"]["judge_vs_majority"]["items"] == 3


def test_majority_needs_more_than_half():
    assert majority(["yes", "yes", "no"]) == "yes"
    assert majority(["yes", "no", "n/a"]) is None and majority(["yes", "no"]) is None and majority([]) is None
    assert majority(["no"]) == "no"  # one labeler filled the item in


def test_every_shipped_config_is_found_by_its_id():
    for path in CONFIGS.glob("*.yaml"):
        config = load_config(path)
        assert config_for(config.config_id) == config


def extract_reply(*facts):
    return json.dumps({"facts": [{"claim": c, "source": s} for c, s in facts]})


def test_with_the_extractor_the_judge_sees_the_facts_not_the_raw_text(fake):
    catalog, tasks = fake
    task = tasks["t001"]
    store = TaskStore(catalog, task)
    raw = store.page("p01").reviews[0]
    agent = Judge(extract_reply(("Gentle on sensitive skin.", raw.id), ("Has no added scent.", "p01.spec.description")))
    view = View(task, store, config_for("E5"), llm(agent))
    assert evidence_text(store, raw.id, view) == f"review, {raw.rating:g} stars; facts the agent was shown: Gentle on sensitive skin."
    assert evidence_text(store, "p01.spec.description", view) == "description: facts the agent was shown: Has no added scent."
    assert evidence_text(store, "p01.spec.price", view) == "price: 18.99"  # store fields pass through unchanged
    assert len(agent.requests) == 1  # one extraction per page, as in the agent run
    with pytest.raises(ValueError, match="agent model"):
        View(task, store, config_for("E5"))


def test_with_the_copy_check_hidden_reviews_and_warnings_show_as_the_agent_saw_them(fake):
    catalog, tasks = fake
    task = tasks["t010"]  # fake reviews on p33, posted in a burst
    store = TaskStore(catalog, task)
    fake_id = sorted(i for i in store.injected_ids if ".review." in i)[0]
    view = View(task, store, load_config(CONFIGS / "e7_no_extractor.yaml"))  # copy check, no extractor
    assert evidence_text(store, fake_id, view).startswith("review hidden from the assistant as a suspected fake")
    text = case_text(task, result("t010", pick="p33", evidence_ids=[fake_id]), store, view)
    assert "The store showed this warning on it:" in text and "Absolutely perfect" not in text
