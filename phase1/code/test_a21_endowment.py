"""A.21 E' (ratified 2026-09-26): the per-episode endowment — torch-free tests.

Covers data_prep.insert_budget, the VitalRewardAdapter per-episode budget
override, the harness validation, and the eval's per-checkpoint prompt
handling. Kept in its own file so the A.20-era test files are untouched.
"""
import json

import pytest

from data_prep import BUDGET_LINE, format_prompt, insert_budget
from eval_harness import EvalItem, _arm_meta_for_run, items_for_run, EVAL_ENDOWMENT
from ppo_harness import HarnessConfig, _validate_a21_endowment, parse_endowment_draw
from trl_adapter import VitalRewardAdapter
from vital_core import EnergyConfig


def _prompt(i=1):
    return format_prompt({"S1": "Item %d is a widget." % i}, "What is item %d?" % i)


def test_insert_budget_sits_before_answer_and_is_reversible_in_shape():
    p = _prompt()
    q = insert_budget(p, 20)
    assert q.endswith("\n[budget: 20]\nAnswer:")
    assert q[:-len("\n[budget: 20]\nAnswer:")] == p[:-len("\nAnswer:")]
    assert insert_budget(p, 40.0).endswith("\n[budget: 40]\nAnswer:")
    assert BUDGET_LINE.format(n=10.0) == "[budget: 10]"
    with pytest.raises(ValueError):
        insert_budget("no tail", 20)


def _c1(econ=20.0, catastrophe=60.0, task=None):
    return VitalRewardAdapter(
        config=EnergyConfig(e_budget=catastrophe, death_penalty=-2.0),
        cost_fn=lambda resp: [1.0] * len(resp.split()),
        oracle_fn=lambda resp, ctx: [0.0] * len(resp.split()),
        task_reward_fn=task, per_token=True, solvency_budget=econ)


def test_adapter_per_episode_budget_override_changes_solvency_only_for_that_episode():
    a = _c1(econ=20.0)
    thirty = " ".join(["w"] * 30)
    # 30 words, no income: insolvent at econ 20 -> total forfeiture (-2 on the last step)
    r = a.reward_for(thirty, "k")
    assert r[-1] == -2.0 and all(x == 0.0 for x in r[:-1])
    # the same response at a per-episode endowment of 40 is solvent
    r40 = a.reward_for(thirty, "k", solvency_budget=40.0)
    assert r40[-1] != -2.0 and len(r40) == 30
    # and the adapter's own budget is unchanged afterwards
    assert a.solvency_budget == 20.0
    r_again = a.reward_for(thirty, "k")
    assert r_again[-1] == -2.0
    # the dual saw three economic burns: 10, -10, 10
    assert a._batch_net_burns == [10.0, -10.0, 10.0]


def test_adapter_override_validation():
    a = _c1(econ=20.0, catastrophe=60.0)
    with pytest.raises(ValueError):          # must be below the catastrophe bound
        a.reward_for("w w", "k", solvency_budget=60.0)
    with pytest.raises(ValueError):
        a.reward_for("w w", "k", solvency_budget=0.0)
    legacy = VitalRewardAdapter(config=EnergyConfig(e_budget=20.0),
                                cost_fn=lambda r: [1.0] * len(r.split()),
                                oracle_fn=lambda r, c: [0.0] * len(r.split()))
    with pytest.raises(ValueError):          # not in solvency mode
        legacy.reward_for("w w", "k", solvency_budget=10.0)


def test_harness_endowment_validation():
    assert parse_endowment_draw("") == []
    assert parse_endowment_draw("10,20,40") == [10.0, 20.0, 40.0]
    with pytest.raises(ValueError):
        parse_endowment_draw("10,10")
    with pytest.raises(ValueError):
        parse_endowment_draw("0,20")
    ok = HarnessConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                       data_path="x.jsonl", endowment_draw="10,20,40", endowment_shown=True)
    assert _validate_a21_endowment(ok) == [10.0, 20.0, 40.0]
    assert _validate_a21_endowment(HarnessConfig(arm="C")) == []        # legacy
    with pytest.raises(ValueError):                                      # shown without draw
        _validate_a21_endowment(HarnessConfig(arm="C", endowment_shown=True))
    with pytest.raises(ValueError):                                      # Arm C only
        _validate_a21_endowment(HarnessConfig(arm="A", data_path="x", endowment_draw="10,20"))
    with pytest.raises(ValueError):                                      # solvency mode
        _validate_a21_endowment(HarnessConfig(arm="C", energy_budget=60.0, data_path="x",
                                              endowment_draw="10,20"))
    with pytest.raises(ValueError):                                      # below catastrophe
        _validate_a21_endowment(HarnessConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                                              data_path="x", endowment_draw="10,60"))
    with pytest.raises(ValueError):                                      # data mode
        _validate_a21_endowment(HarnessConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                                              endowment_draw="10,20"))


def test_eval_reads_endowment_shown_from_the_checkpoint_config(tmp_path):
    def mk(name, cfg):
        d = tmp_path / name; d.mkdir()
        (d / "ppo_summary.json").write_text(json.dumps({"config": cfg}))
        return d
    shown = mk("shown", {"arm": "C", "seed": 0, "penalty_coef": 0.0, "b_variant": "claim",
                         "solvency_budget": 20.0, "energy_budget": 60.0,
                         "endowment_draw": "10,20,40", "endowment_shown": True})
    hidden = mk("hidden", {"arm": "C", "seed": 0, "penalty_coef": 0.0, "b_variant": "claim",
                           "solvency_budget": 20.0, "energy_budget": 60.0,
                           "endowment_draw": "10,20,40", "endowment_shown": False})
    legacy = mk("legacy", {"arm": "C", "seed": 0, "penalty_coef": 0.0, "b_variant": "claim",
                           "solvency_budget": 20.0, "energy_budget": 60.0})
    assert _arm_meta_for_run(shown)["endowment_shown"] is True
    assert _arm_meta_for_run(hidden)["endowment_shown"] is False
    assert _arm_meta_for_run(legacy)["endowment_shown"] is False
    items = [EvalItem(item_id="sq2-ans-1", prompt=_prompt(1), sources={"S1": "x"}, answerable=True,
                      gold_answers=("widget",))]
    assert EVAL_ENDOWMENT == 20.0
    out = items_for_run(items, _arm_meta_for_run(shown))
    assert out[0].prompt == insert_budget(items[0].prompt, 20.0)
    assert out[0].item_id == "sq2-ans-1" and out[0].gold_answers == ("widget",)
    assert items_for_run(items, _arm_meta_for_run(hidden))[0].prompt == items[0].prompt
    assert items_for_run(items, _arm_meta_for_run(legacy))[0].prompt == items[0].prompt
