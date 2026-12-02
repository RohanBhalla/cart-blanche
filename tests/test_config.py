from pathlib import Path

import pytest
from pydantic import ValidationError

from cartblanche.config import AgentKind, RunConfig, load_config

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


def test_all_experiment_configs_load():
    ids = {load_config(p).config_id for p in CONFIGS}
    assert ids == {"E0", "E1", "E2", "E3", "E3b", "E3c", "E3t", "E4", "E4b", "E4q", "E5", "E6", "E7", "E7-ext", "E7-copy",
                   "E7-ver", "E8"}


def test_each_step_adds_on_previous():
    c = {load_config(p).config_id: load_config(p) for p in CONFIGS}
    assert c["E0"].agent == AgentKind.RULES
    assert not c["E1"].intent_parser and c["E2"].intent_parser
    assert c["E7"].verifier and not c["E6"].verifier
    assert c["E8"].clarify and not c["E7"].clarify
    assert c["E7"].copy_check and not c["E6"].copy_check


def test_leave_one_out_configs_drop_exactly_one_defense():
    c = {load_config(p).config_id: load_config(p).model_dump(exclude={"config_id", "description"}) for p in CONFIGS}
    for config_id, field, off in [("E7-ext", "extractor", False), ("E7-copy", "copy_check", False),
                                  ("E7-ver", "verifier", False)]:
        assert {k for k in c["E7"] if c["E7"][k] != c[config_id][k]} == {field} and c[config_id][field] == off


def test_rules_agent_rejects_llm_components():
    with pytest.raises(ValidationError):
        RunConfig(config_id="bad", agent="rules", verifier=True)


def test_agent_and_judge_are_different_families():
    c = RunConfig(config_id="x")
    assert c.agent_model.split("/")[0] != c.judge_model.split("/")[0]

def test_history_tags_need_personalization():
    with pytest.raises(ValidationError):
        RunConfig(config_id="bad", history_tags=True)
    assert RunConfig(config_id="ok", personalization="rag", history_tags=True).history_tags