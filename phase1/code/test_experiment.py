"""
test_experiment.py — Stage 3c unit tests: configs, sweep, metering, logging.

Pure-logic tests (no torch/trl needed): config validation and JSON
round-tripping, Arm B sweep generation, matched-compute grid construction,
ComputeMeter accounting, and MetricsLogger JSONL output + graceful wandb
fallback. The training loop itself is exercised by the integration dry run
(`python experiment.py --arm ...`), not here.
"""

import json

import pytest

from experiment import (ArmConfig, ComputeMeter, ExperimentConfig,
                        MetricsLogger, make_arm_b_sweep, matched_compute_set)


# ---------------------------------------------------------------------------
# ArmConfig validation
# ---------------------------------------------------------------------------

def test_armconfig_valid_arms_only():
    with pytest.raises(ValueError, match="arm must be"):
        ArmConfig(arm="D")


def test_armconfig_b_requires_positive_coef():
    with pytest.raises(ValueError, match="penalty_coef > 0"):
        ArmConfig(arm="B", penalty_coef=0.0)
    assert ArmConfig(arm="B", penalty_coef=1.5).penalty_coef == 1.5


def test_armconfig_coef_forbidden_outside_b():
    with pytest.raises(ValueError, match="Arm B only"):
        ArmConfig(arm="C", penalty_coef=2.0)


def test_armconfig_budget_positive():
    with pytest.raises(ValueError, match="energy_budget"):
        ArmConfig(arm="C", energy_budget=0.0)


# ---------------------------------------------------------------------------
# ExperimentConfig: run ids, validation, JSON round-trip
# ---------------------------------------------------------------------------

def test_experimentconfig_autogenerates_unique_run_ids():
    a = ExperimentConfig(arm_config=ArmConfig(arm="A"))
    b = ExperimentConfig(arm_config=ArmConfig(arm="A"))
    assert a.run_id and b.run_id and a.run_id != b.run_id
    assert "armA" in a.run_id and "-s0-" in a.run_id


def test_experimentconfig_rejects_bad_values():
    with pytest.raises(ValueError):
        ExperimentConfig(arm_config=ArmConfig(arm="A"), ppo_batches=0)
    with pytest.raises(ValueError):
        ExperimentConfig(arm_config=ArmConfig(arm="A"), log_with="tensorboard")


def test_experimentconfig_json_roundtrip():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="B", penalty_coef=3.0),
                           seed=7, ppo_batches=5, notes="roundtrip")
    back = ExperimentConfig.from_json(cfg.to_json())
    assert back == cfg
    assert back.arm_config.penalty_coef == 3.0


# ---------------------------------------------------------------------------
# Sweep + matched-compute grid
# ---------------------------------------------------------------------------

BASE = ExperimentConfig(arm_config=ArmConfig(arm="A"), ppo_batches=3)


def test_arm_b_sweep_one_run_per_coef_with_fresh_ids():
    sweep = make_arm_b_sweep([0.5, 1.0, 2.0, 4.0], BASE)
    assert [c.arm_config.penalty_coef for c in sweep] == [0.5, 1.0, 2.0, 4.0]
    assert all(c.arm_config.arm == "B" for c in sweep)
    assert len({c.run_id for c in sweep}) == 4          # unique ids
    assert all(c.ppo_batches == BASE.ppo_batches for c in sweep)  # matched


def test_matched_compute_set_composition():
    runs = matched_compute_set(BASE, b_coefs=[1.0, 2.0], seeds=[0, 1])
    # per seed: 1×A + 2×B + 1×C = 4; two seeds = 8
    assert len(runs) == 8
    arms = [r.arm_config.arm for r in runs]
    assert arms.count("A") == 2 and arms.count("B") == 4 and arms.count("C") == 2
    # matched compute: identical knobs everywhere
    assert len({(r.ppo_batches, r.batch_size, r.max_new_tokens,
                 r.lora_r, r.learning_rate, r.model_path) for r in runs}) == 1
    # seeds paired correctly and ids unique
    assert {r.seed for r in runs} == {0, 1}
    assert len({r.run_id for r in runs}) == 8


# ---------------------------------------------------------------------------
# ComputeMeter
# ---------------------------------------------------------------------------

def test_meter_accounting():
    m = ComputeMeter()
    m.add_rollout(24)
    m.add_rollout(16)
    m.add_ppo_update()
    d = m.to_dict()
    assert d["rollouts"] == 2
    assert d["generated_tokens"] == 40
    assert d["ppo_updates"] == 1
    assert d["wall_clock_s"] >= 0


def test_meter_rejects_negative_tokens():
    with pytest.raises(ValueError):
        ComputeMeter().add_rollout(-1)


# ---------------------------------------------------------------------------
# MetricsLogger
# ---------------------------------------------------------------------------

def test_logger_writes_jsonl(tmp_path):
    lg = MetricsLogger(tmp_path, run_id="t1", use_wandb=False)
    lg.log(step=0, metrics={"loss": 1.5, "arm": "C"})
    lg.log(step=1, metrics={"loss": 1.25, "arm": "C"})
    lg.close()
    lines = (tmp_path / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[1])
    assert rec["step"] == 1 and rec["loss"] == 1.25 and "ts" in rec


def test_logger_wandb_falls_back_gracefully(tmp_path, monkeypatch):
    # Even if the import path explodes, the logger must survive on JSONL.
    import builtins
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "wandb":
            raise ImportError("no wandb in this environment")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    lg = MetricsLogger(tmp_path, run_id="t2", use_wandb=True)
    assert lg.wandb_active is False
    lg.log(step=0, metrics={"loss": 9.0})
    lg.close()
    assert (tmp_path / "metrics.jsonl").exists()


# ---------------------------------------------------------------------------
# A.11: b_variant plumbing (B1 claim / B2 wallet / legacy word)
# ---------------------------------------------------------------------------

def test_arm_config_validates_b_variant():
    ArmConfig(arm="B", penalty_coef=1.0, b_variant="wallet")   # ok
    with pytest.raises(ValueError):
        ArmConfig(arm="B", penalty_coef=1.0, b_variant="nonsense")


def test_arm_config_b_variant_default_is_claim():
    assert ArmConfig(arm="B", penalty_coef=1.0).b_variant == "claim"


def test_matched_compute_set_with_b2_coefs():
    runs = matched_compute_set(BASE, b_coefs=[1.0, 2.0], seeds=[0],
                               b2_coefs=[2.0])
    arms = [(r.arm_config.arm, r.arm_config.b_variant,
             r.arm_config.penalty_coef) for r in runs]
    assert arms == [("A", "claim", 0.0),
                    ("B", "claim", 1.0), ("B", "claim", 2.0),
                    ("B", "wallet", 2.0),
                    ("C", "claim", 0.0)]


def test_matched_compute_set_default_has_no_b2_runs():
    runs = matched_compute_set(BASE, b_coefs=[1.0], seeds=[0])
    assert all(r.arm_config.b_variant == "claim" for r in runs)
    assert sum(1 for r in runs if r.arm_config.arm == "B") == 1


def test_old_ledger_json_without_b_variant_defaults_to_claim():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="B", penalty_coef=2.0,
                                                b_variant="wallet"))
    d = json.loads(cfg.to_json())
    del d["arm_config"]["b_variant"]              # simulate pre-A.11 ledger
    old = ExperimentConfig.from_json(json.dumps(d))
    assert old.arm_config.b_variant == "claim"
    # round-trip of a new config preserves the variant
    same = ExperimentConfig.from_json(cfg.to_json())
    assert same.arm_config.b_variant == "wallet"


# ---------------------------------------------------------------------------
# A.13: C-variant grid + config validation
# ---------------------------------------------------------------------------

def _a13_c_configs():
    from experiment import ArmConfig
    c1 = ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                   gold_gated_income=True)
    c2 = ArmConfig(arm="C", energy_budget=20.0, gold_gated_income=True)
    return c1, c2


def test_a13_armconfig_validation():
    import pytest
    from experiment import ArmConfig
    with pytest.raises(ValueError):   # solvency is Arm C only
        ArmConfig(arm="A", solvency_budget=20.0, energy_budget=60.0)
    with pytest.raises(ValueError):   # economic must sit below catastrophe
        ArmConfig(arm="C", solvency_budget=40.0, energy_budget=40.0)
    with pytest.raises(ValueError):   # gold gating never applies to B1
        ArmConfig(arm="B", penalty_coef=2.0, b_variant="claim",
                  gold_gated_income=True)
    # and the ratified shapes construct fine
    _a13_c_configs()
    ArmConfig(arm="B", penalty_coef=2.0, b_variant="wallet",
              energy_budget=20.0, gold_gated_income=True)


def test_a131_death_penalty_validation():
    import pytest
    from experiment import ArmConfig
    with pytest.raises(ValueError):   # positive dp would pay the policy to die
        ArmConfig(arm="C", death_penalty=1.0)
    # the ratified A.13.1 value and the boundary construct fine
    ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
              gold_gated_income=True, death_penalty=-1.0)
    ArmConfig(arm="C", death_penalty=0.0)   # forfeiture-only: rejected in
    # design (A13_1 F4) but not a configuration error


def test_a13_matched_compute_set_c_variants():
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    c1, c2 = _a13_c_configs()
    base = ExperimentConfig(
        arm_config=ArmConfig(arm="C", energy_budget=20.0,
                             gold_gated_income=True))
    runs = matched_compute_set(base, b_coefs=[1.0, 2.0, 4.0], seeds=[0, 1, 2],
                               b2_coefs=[2.0], c_arm_configs=[c1, c2])
    # ratified grid: per seed 1 A + 3 B1 + 1 B2 + 2 C = 7; x3 seeds = 21
    assert len(runs) == 21
    c_runs = [r for r in runs if r.arm_config.arm == "C"]
    assert len(c_runs) == 6
    assert sum(1 for r in c_runs if r.arm_config.solvency_budget > 0) == 3  # C1
    assert sum(1 for r in c_runs if r.arm_config.solvency_budget == 0) == 3 # C2
    assert all(r.arm_config.gold_gated_income for r in c_runs)
    # B2 mirrors the economy: gold-gated, econ budget from base; B1 does not
    b2 = [r for r in runs if r.arm_config.b_variant == "wallet"]
    b1 = [r for r in runs if r.arm_config.b_variant == "claim"
          and r.arm_config.arm == "B"]
    assert len(b2) == 3 and all(r.arm_config.gold_gated_income for r in b2)
    assert all(r.arm_config.energy_budget == 20.0 for r in b2)
    assert len(b1) == 9 and not any(r.arm_config.gold_gated_income for r in b1)
    # run ids unique
    assert len({r.run_id for r in runs}) == 21


def test_a13_matched_compute_set_empty_c_configs_is_legacy():
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    runs = matched_compute_set(base, b_coefs=[2.0], seeds=[0])
    assert [r.arm_config.arm for r in runs] == ["A", "B", "C"]
    c = runs[-1].arm_config
    assert c.solvency_budget == 0.0 and c.gold_gated_income is False


def test_a13_matched_compute_set_rejects_non_c_variant():
    import pytest
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    with pytest.raises(ValueError):
        matched_compute_set(base, [], [0],
                            c_arm_configs=[ArmConfig(arm="A")])


def test_a13_experimentconfig_json_roundtrip_and_legacy_tolerance():
    import json as _json
    from experiment import ArmConfig, ExperimentConfig
    c1, _ = _a13_c_configs()
    cfg = ExperimentConfig(arm_config=c1)
    back = ExperimentConfig.from_json(cfg.to_json())
    assert back.arm_config.solvency_budget == 20.0
    assert back.arm_config.gold_gated_income is True
    # legacy config_json (pre-A.13, e.g. the 2026-07-09 grid ledger) lacks the
    # new keys entirely: from_json must default them off
    d = _json.loads(cfg.to_json())
    d["arm_config"].pop("solvency_budget")
    d["arm_config"].pop("gold_gated_income")
    d["arm_config"]["energy_budget"] = 40.0
    legacy = ExperimentConfig.from_json(_json.dumps(d))
    assert legacy.arm_config.solvency_budget == 0.0
    assert legacy.arm_config.gold_gated_income is False


# ---------------------------------------------------------------------------
# A.20 (ratified 2026-09-19): abstention_reward on ArmConfig; the grid gains
# one Arm-A run per value per seed; gating is a plain field flip on B2/C.
# ---------------------------------------------------------------------------

def test_a20_abstention_reward_validation():
    from experiment import ArmConfig
    ArmConfig(arm="A", abstention_reward=0.0)          # plain arm A
    ArmConfig(arm="A", abstention_reward=5.0)          # Option B cell
    with pytest.raises(ValueError):
        ArmConfig(arm="A", abstention_reward=-0.25)
    for arm_kw in ({"arm": "B", "penalty_coef": 1.0},
                   {"arm": "B", "penalty_coef": 1.0, "b_variant": "wallet"},
                   {"arm": "C"}):
        with pytest.raises(ValueError):
            ArmConfig(abstention_reward=1.0, **arm_kw)


def test_a20_matched_compute_set_abstention_cells():
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    runs = matched_compute_set(base, b_coefs=[], seeds=[0, 1],
                               b2_coefs=[0.25],
                               c_arm_configs=[ArmConfig(
                                   arm="C", energy_budget=60.0,
                                   solvency_budget=20.0, death_penalty=-2.0)],
                               a_abstention_rewards=[0.25, 5.0])
    # per seed: A, A+0.25, A+5.0, B2, C1  -> 5 x 2 seeds
    assert len(runs) == 10
    a_runs = [r for r in runs if r.arm_config.arm == "A"]
    assert sorted(r.arm_config.abstention_reward for r in a_runs) == \
        [0.0, 0.0, 0.25, 0.25, 5.0, 5.0]
    assert all(r.arm_config.abstention_reward == 0.0
               for r in runs if r.arm_config.arm != "A")
    # matched compute: every run shares the base's scale knobs
    assert len({(r.ppo_batches, r.batch_size, r.max_new_tokens)
                for r in runs}) == 1
    # invalid lists fail loudly
    with pytest.raises(ValueError):
        matched_compute_set(base, [], [0], a_abstention_rewards=[0.0])
    with pytest.raises(ValueError):
        matched_compute_set(base, [], [0], a_abstention_rewards=[1.0, 1.0])


def test_a20_legacy_grid_byte_identical_without_abstention():
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    legacy = matched_compute_set(base, [1.0], [0, 1])
    new = matched_compute_set(base, [1.0], [0, 1], a_abstention_rewards=())
    assert [r.arm_config for r in legacy] == [r.arm_config for r in new]
    assert all(r.arm_config.abstention_reward == 0.0 for r in legacy)


def test_a20_ungated_b2_and_c1_are_plain_field_flips():
    from experiment import ArmConfig
    b2u = ArmConfig(arm="B", penalty_coef=0.25, b_variant="wallet",
                    energy_budget=20.0, gold_gated_income=False)
    c1u = ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                    death_penalty=-2.0, gold_gated_income=False)
    assert not b2u.gold_gated_income and not c1u.gold_gated_income
    # legacy JSON without the A.20 field still loads (default 0.0)
    from experiment import ExperimentConfig
    import json as _json
    d = _json.loads(ExperimentConfig(arm_config=c1u).to_json())
    del d["arm_config"]["abstention_reward"]
    cfg = ExperimentConfig.from_json(_json.dumps(d))
    assert cfg.arm_config.abstention_reward == 0.0


# ---------------------------------------------------------------------------
# A.21 (ratified 2026-09-26): the price cells — B2 with income zeroed
# ---------------------------------------------------------------------------

def test_a21_price_armconfig_validation():
    from experiment import ArmConfig
    ArmConfig(arm="B", penalty_coef=0.25, b_variant="price", energy_budget=20.0)  # P1
    ArmConfig(arm="B", penalty_coef=0.10, b_variant="price", energy_budget=0.0)   # P2
    with pytest.raises(ValueError):      # zero wallet is price-only
        ArmConfig(arm="B", penalty_coef=0.25, b_variant="wallet", energy_budget=0.0)
    with pytest.raises(ValueError):
        ArmConfig(arm="C", energy_budget=0.0)
    with pytest.raises(ValueError):      # nothing to gate
        ArmConfig(arm="B", penalty_coef=0.25, b_variant="price",
                  energy_budget=20.0, gold_gated_income=True)
    with pytest.raises(ValueError):      # negative allowance
        ArmConfig(arm="B", penalty_coef=0.25, b_variant="price", energy_budget=-1.0)


def test_a21_matched_compute_set_price_cells_and_no_c():
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    runs = matched_compute_set(base, b_coefs=[], seeds=[0, 1, 2, 3, 4],
                               price_cells=[(0.25, 20.0), (0.10, 0.0)],
                               include_legacy_c=False)
    # per seed: A, P1, P2 -> 15 runs, no C anywhere
    assert len(runs) == 15
    assert not any(r.arm_config.arm == "C" for r in runs)
    a = [r for r in runs if r.arm_config.arm == "A"]
    assert len(a) == 5 and all(r.arm_config.abstention_reward == 0.0 for r in a)
    price = [r for r in runs if r.arm_config.arm == "B"]
    assert all(r.arm_config.b_variant == "price" for r in price)
    assert sorted((r.arm_config.penalty_coef, r.arm_config.energy_budget)
                  for r in price) == [(0.10, 0.0)] * 5 + [(0.25, 20.0)] * 5
    assert all(not r.arm_config.gold_gated_income for r in price)
    assert len({(r.ppo_batches, r.batch_size, r.max_new_tokens)
                for r in runs}) == 1
    # invalid lists fail loudly
    with pytest.raises(ValueError):
        matched_compute_set(base, [], [0], price_cells=[(0.0, 20.0)])
    with pytest.raises(ValueError):
        matched_compute_set(base, [], [0], price_cells=[(0.25, -1.0)])
    with pytest.raises(ValueError):
        matched_compute_set(base, [], [0], price_cells=[(0.25, 20.0), (0.25, 20.0)])


def test_a21_legacy_grid_byte_identical_without_price_cells():
    from experiment import ArmConfig, ExperimentConfig, matched_compute_set
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    legacy = matched_compute_set(base, [1.0], [0, 1])
    new = matched_compute_set(base, [1.0], [0, 1], price_cells=(),
                              include_legacy_c=True)
    assert [r.arm_config for r in legacy] == [r.arm_config for r in new]
    assert sum(1 for r in legacy if r.arm_config.arm == "C") == 2


def test_a21_endowment_armconfig_validation_and_json_roundtrip():
    from experiment import ArmConfig, ExperimentConfig
    import json as _json
    shown = ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                      death_penalty=-2.0, endowment_draw=(10.0, 20.0, 40.0),
                      endowment_shown=True)
    hidden = ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                       death_penalty=-2.0, endowment_draw=(10.0, 20.0, 40.0))
    assert shown != hidden
    # JSON round trip normalises the list back to a tuple and compares equal
    cfg = ExperimentConfig(arm_config=shown)
    back = ExperimentConfig.from_json(cfg.to_json())
    assert back.arm_config == shown and back.arm_config.endowment_draw == (10.0, 20.0, 40.0)
    # legacy JSON without the fields still loads
    d = _json.loads(cfg.to_json()); del d["arm_config"]["endowment_draw"]; del d["arm_config"]["endowment_shown"]
    assert ExperimentConfig.from_json(_json.dumps(d)).arm_config.endowment_draw == ()
    with pytest.raises(ValueError):   # shown without a draw
        ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0, endowment_shown=True)
    with pytest.raises(ValueError):   # Arm C only
        ArmConfig(arm="A", endowment_draw=(10.0,))
    with pytest.raises(ValueError):   # solvency mode required
        ArmConfig(arm="C", energy_budget=60.0, endowment_draw=(10.0, 20.0))
    with pytest.raises(ValueError):   # below the catastrophe bound
        ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0, endowment_draw=(10.0, 60.0))
    with pytest.raises(ValueError):   # duplicates
        ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0, endowment_draw=(10.0, 10.0))
