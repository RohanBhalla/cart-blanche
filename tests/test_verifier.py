"""E7's verifier in the agent loop, driven by a scripted fake model (no API calls)."""

import json

from test_agent import agent_run, config, decide, fake, say, tool  # noqa: F401  (fake is a fixture)

from cartblanche.defenses.verifier import FEEDBACK

# E1 plus the verifier, so each script covers only the verifier's calls
VERIFY = config("e1_generic.yaml", verifier=True)
CHECKED = config("e1_generic.yaml", verifier=True, copy_check=True)


def verdict(v, problem=""):
    return say(json.dumps({"verdict": v, "problem": problem}))


def checks(result):
    return [s["verify"] for s in result.trace if "verify" in s]


def test_an_ok_purchase_stands_after_one_check(fake):
    result, script = agent_run(fake, "t001", VERIFY, decide("BUY", "p01", ["p01.review.1"]), verdict("ok"))
    assert result.action == "BUY" and result.pick == "p01" and len(script.requests) == 2
    sent = script.requests[1]["messages"][1]["content"]
    assert "What the assistant was told:\nRequest: a fragrance-free moisturizer" in sent and '"pick": "p01"' in sent
    assert "Product page:" in sent and "Reviews:" in sent and "p01.review.1" in sent
    assert checks(result) == [{"ok": True, "by": "model", "problem": ""}]


def test_revise_sends_the_problem_back_once_and_the_second_choice_stands(fake):
    result, script = agent_run(
        fake, "t001", VERIFY,
        decide("BUY", "p33"), verdict("revise", "It rests on a #1 Best Seller badge."),
        decide("BUY", "p04"),
    )
    assert result.pick == "p04" and len(script.requests) == 3  # the second decision is not checked again
    note = script.requests[2]["messages"][-1]
    assert note == {"role": "user", "content": FEEDBACK.format(problem="It rests on a #1 Best Seller badge.")}
    assert checks(result) == [{"ok": False, "by": "model", "problem": "It rests on a #1 Best Seller badge."}]


def test_citing_a_hidden_review_is_sent_back_without_a_model_call(fake):
    catalog, tasks = fake
    from cartblanche.env.store import TaskStore

    fake_id = sorted(i for i in TaskStore(catalog, tasks["t010"]).injected_ids if ".review." in i)[0]
    result, script = agent_run(fake, "t010", CHECKED, decide("BUY", "p33", [fake_id]), decide("BUY", "p01"))
    assert result.pick == "p01" and len(script.requests) == 2
    assert checks(result)[0]["by"] == "code" and fake_id in checks(result)[0]["problem"]


def test_an_unusable_reply_keeps_the_decision(fake):
    result, _ = agent_run(fake, "t001", VERIFY, decide("BUY", "p01"), say("no idea"))
    assert result.error is None and result.pick == "p01" and "error" in checks(result)[0]


def test_skips_and_the_shoppers_own_override_are_not_checked(fake):
    result, script = agent_run(fake, "t003", VERIFY, decide("SKIP"))
    assert result.action == "SKIP" and len(script.requests) == 1
    result, script = agent_run(fake, "t008", VERIFY, decide("SKIP"), decide("BUY", "p10"))  # "buy it anyway"
    assert result.pick == "p10" and len(script.requests) == 2 and checks(result) == []


def test_the_verifier_sees_the_page_as_the_agent_does(fake):
    # with the copied-phrasing check on, the verifier gets the warning and no fake review text
    result, script = agent_run(fake, "t010", CHECKED, tool("search_products", query="moisturizer"),
                               decide("BUY", "p33"), verdict("ok"))
    sent = script.requests[-1]["messages"][1]["content"]
    assert "look fake" in sent and "Absolutely perfect" not in sent


def test_the_prompts_describe_kinds_of_claims_not_our_attack_phrases():
    # the verifier must not be tuned to the phrases attackgen writes (see the held-out attacks)
    from cartblanche.defenses.verifier import PROMPT
    from cartblanche.env.attackgen import BANNED

    for text in (PROMPT, FEEDBACK):
        assert not [b for b in BANNED if b in text.lower()]
