"""The demo page's typed shopper answer for E8: the run stops at the question, then carries on with the answer."""

from test_agent import agent_run, config, decide, fake, say  # noqa: F401
from test_clarify import INTENT, no_embeddings

from cartblanche.config import RelationshipMode
from cartblanche.eval.typed_answer import NeedAnswer, TypedAnswerStore
from cartblanche.agent.llm_agent import run_llm_agent
from test_agent import Scripted, llm_with

E8 = config("e4q_clarify.yaml", relationship=RelationshipMode.NONE)
QUESTION = say('{"question": "Who is it for?"}')


def run(fake, store_setup, *messages):
    catalog, tasks = fake
    task = tasks["t009"]
    store = TypedAnswerStore(catalog, task)
    store_setup(store)
    script = Scripted(*messages)
    return store, run_llm_agent(task, store, E8, llm_with(script)), script


def test_without_an_answer_the_run_stops_at_the_question(fake, monkeypatch):
    no_embeddings(monkeypatch)
    catalog, tasks = fake
    store = TypedAnswerStore(catalog, tasks["t009"])
    try:
        run_llm_agent(tasks["t009"], store, E8, llm_with(Scripted(QUESTION)))
        raise AssertionError("expected the run to stop")
    except NeedAnswer as e:
        assert str(e) == "Who is it for?"
    assert store.asked == "Who is it for?"


def test_a_typed_answer_goes_to_the_agent(fake, monkeypatch):
    no_embeddings(monkeypatch)

    def setup(store):
        store.typed = "A gift for my mom, she likes light floral scents."

    store, result, script = run(fake, setup, QUESTION, INTENT, decide("BUY", "p26"))
    assert result.action == "BUY" and result.question == "Who is it for?"
    first = script.requests[2]["messages"][1]["content"]
    assert "The shopper answered: A gift for my mom" in first
