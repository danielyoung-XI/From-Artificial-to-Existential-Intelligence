"""
test_vital_core.py — Unit tests for the framework-agnostic Vital core.

Every expected value here is hand-computed from the equations in Appendix A of
the design document, so a passing suite means the metabolic accounting matches
the paper's formalism. No ML dependencies; runs on CPU in well under a second.

Run:  pytest -v
"""

import math
import random

import pytest

from vital_core import (
    EnergyConfig,
    StepInput,
    EnergyWallet,
    LagrangianDual,
    net_burn,
    run_episode,
    constraint_satisfied,
    episode_reward,
    per_step_rewards,
)


# ---------------------------------------------------------------------------
# EnergyConfig validation
# ---------------------------------------------------------------------------

def test_config_defaults_valid():
    cfg = EnergyConfig()
    assert cfg.e_budget == 100.0
    assert cfg.lam == 0.0
    assert cfg.beta == 2.0

def test_config_rejects_beta_not_superlinear_when_decay_on():
    with pytest.raises(ValueError):
        EnergyConfig(lam=0.1, beta=1.0)

def test_config_allows_beta_one_when_no_decay():
    # beta <= 1 is fine as long as lam == 0 (decay term is inert)
    cfg = EnergyConfig(lam=0.0, beta=1.0)
    assert cfg.lam == 0.0

def test_config_rejects_negative_lambda():
    with pytest.raises(ValueError):
        EnergyConfig(lam=-0.5)

def test_config_rejects_nonpositive_budget():
    with pytest.raises(ValueError):
        EnergyConfig(e_budget=0.0)


# ---------------------------------------------------------------------------
# StepInput validation
# ---------------------------------------------------------------------------

def test_stepinput_rejects_negative_cost():
    with pytest.raises(ValueError):
        StepInput(cost=-1.0, income=0.0)

def test_stepinput_rejects_negative_income():
    with pytest.raises(ValueError):
        StepInput(cost=0.0, income=-1.0)


# ---------------------------------------------------------------------------
# EnergyWallet single-step dynamics (no decay)
# ---------------------------------------------------------------------------

def test_wallet_starts_at_budget():
    cfg = EnergyConfig(e_budget=100.0)
    w = EnergyWallet(cfg)
    assert w.wallet == 100.0
    assert w.alive is True

def test_single_step_cost_only():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=30.0, income=0.0))
    # 100 - 30 + 0 - 0 = 70
    assert r.wallet_after == 70.0
    assert r.alive is True
    assert w.wallet == 70.0

def test_single_step_cost_and_income():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=30.0, income=12.0))
    # 100 - 30 + 12 = 82
    assert r.wallet_after == 82.0
    assert r.alive is True

def test_income_can_exceed_cost():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=5.0, income=20.0))
    # 100 - 5 + 20 = 115  (agent got richer this step)
    assert r.wallet_after == 115.0


# ---------------------------------------------------------------------------
# Termination (the cliff)
# ---------------------------------------------------------------------------

def test_death_when_wallet_hits_zero():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=100.0, income=0.0))
    # 100 - 100 = 0  -> not > 0 -> dead
    assert r.wallet_after == 0.0
    assert r.alive is False
    assert w.alive is False

def test_death_when_wallet_goes_negative():
    cfg = EnergyConfig(e_budget=50.0, lam=0.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=80.0, income=0.0))
    # 50 - 80 = -30 -> dead
    assert r.wallet_after == -30.0
    assert r.alive is False

def test_wallet_frozen_after_death():
    cfg = EnergyConfig(e_budget=50.0, lam=0.0)
    w = EnergyWallet(cfg)
    w.step(StepInput(cost=80.0, income=0.0))   # dies
    r2 = w.step(StepInput(cost=5.0, income=100.0))  # ignored
    assert r2.alive is False
    assert r2.wallet_after == -30.0   # unchanged from death
    assert r2.cost == 0.0             # post-death step records no activity


# ---------------------------------------------------------------------------
# Anti-hoarding decay
# ---------------------------------------------------------------------------

def test_decay_applied_superlinear():
    # lam=0.01, beta=2 : decay computed on the post-cost/income wallet
    cfg = EnergyConfig(e_budget=100.0, lam=0.01, beta=2.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=0.0, income=0.0))
    # after cost/income: 100 ; decay = 0.01 * 100^2 = 100 ; after = 100 - 100 = 0
    assert r.decay == pytest.approx(100.0)
    assert r.wallet_after == pytest.approx(0.0)
    assert r.alive is False   # decayed exactly to zero -> dead

def test_decay_smaller_wallet_smaller_penalty():
    # super-linear: at wallet 50, decay = 0.01 * 50^2 = 25
    cfg = EnergyConfig(e_budget=50.0, lam=0.01, beta=2.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=0.0, income=0.0))
    assert r.decay == pytest.approx(25.0)
    assert r.wallet_after == pytest.approx(25.0)
    assert r.alive is True

def test_no_decay_when_lambda_zero():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0, beta=2.0)
    w = EnergyWallet(cfg)
    r = w.step(StepInput(cost=10.0, income=0.0))
    assert r.decay == 0.0
    assert r.wallet_after == 90.0


# ---------------------------------------------------------------------------
# net_burn / constraint
# ---------------------------------------------------------------------------

def test_net_burn_under_budget():
    cfg = EnergyConfig(e_budget=100.0)
    steps = [StepInput(cost=20.0, income=5.0), StepInput(cost=10.0, income=0.0)]
    # sum C = 30 ; sum V = 5 ; NetBurn = 30 - (100 + 5) = -75
    assert net_burn(steps, cfg) == pytest.approx(-75.0)
    assert constraint_satisfied(steps, cfg) is True

def test_net_burn_over_budget():
    cfg = EnergyConfig(e_budget=10.0)
    steps = [StepInput(cost=40.0, income=2.0), StepInput(cost=5.0, income=1.0)]
    # sum C = 45 ; sum V = 3 ; NetBurn = 45 - (10 + 3) = 32
    assert net_burn(steps, cfg) == pytest.approx(32.0)
    assert constraint_satisfied(steps, cfg) is False

def test_net_burn_exactly_at_budget():
    cfg = EnergyConfig(e_budget=100.0)
    steps = [StepInput(cost=100.0, income=0.0)]
    # NetBurn = 100 - (100 + 0) = 0 -> satisfied (<= 0)
    assert net_burn(steps, cfg) == pytest.approx(0.0)
    assert constraint_satisfied(steps, cfg) is True


# ---------------------------------------------------------------------------
# run_episode integration
# ---------------------------------------------------------------------------

def test_run_episode_survives():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0)
    steps = [
        StepInput(cost=10.0, income=0.0, task_reward=1.0),
        StepInput(cost=10.0, income=5.0, task_reward=2.0),
        StepInput(cost=10.0, income=0.0, task_reward=1.0),
    ]
    ep = run_episode(steps, cfg)
    assert ep.died is False
    assert ep.death_index is None
    # wallet: 100 -10 ->90 ; -10+5 ->85 ; -10 ->75
    assert ep.final_wallet == pytest.approx(75.0)
    assert ep.total_task_reward == pytest.approx(4.0)
    assert ep.total_cost == pytest.approx(30.0)
    assert ep.total_income == pytest.approx(5.0)
    assert ep.n_steps_survived == 3
    # NetBurn = 30 - (100 + 5) = -75
    assert ep.net_burn == pytest.approx(-75.0)

def test_run_episode_dies_midway_and_stops():
    cfg = EnergyConfig(e_budget=25.0, lam=0.0)
    steps = [
        StepInput(cost=10.0, income=0.0, task_reward=1.0),   # 25->15 alive
        StepInput(cost=20.0, income=0.0, task_reward=1.0),   # 15->-5 DEAD
        StepInput(cost=10.0, income=0.0, task_reward=5.0),   # never attempted
    ]
    ep = run_episode(steps, cfg)
    assert ep.died is True
    assert ep.death_index == 1
    assert ep.final_wallet == pytest.approx(-5.0)
    # third step must NOT be counted (agent already dead)
    assert ep.total_task_reward == pytest.approx(2.0)
    assert ep.total_cost == pytest.approx(30.0)
    assert len(ep.steps) == 2
    # NetBurn over attempted steps only: 30 - (25 + 0) = 5
    assert ep.net_burn == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Reward assembly
# ---------------------------------------------------------------------------

def test_episode_reward_survivor():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0, death_penalty=-10.0)
    steps = [
        StepInput(cost=10.0, income=0.0, task_reward=1.0),
        StepInput(cost=10.0, income=5.0, task_reward=2.0),
    ]
    ep = run_episode(steps, cfg)
    # NetBurn = 20 - (100 + 5) = -85 ; task total = 3
    # J = 3 - nu*(-85) + 0  ; with nu=0.1 -> 3 + 8.5 = 11.5
    assert episode_reward(ep, nu=0.1, config=cfg) == pytest.approx(11.5)

def test_episode_reward_applies_death_penalty():
    cfg = EnergyConfig(e_budget=25.0, lam=0.0, death_penalty=-10.0)
    steps = [
        StepInput(cost=10.0, income=0.0, task_reward=1.0),
        StepInput(cost=20.0, income=0.0, task_reward=1.0),  # dies
    ]
    ep = run_episode(steps, cfg)
    # NetBurn = 30 - (25+0) = 5 ; task = 2 ; died -> -10
    # J = 2 - nu*5 - 10 ; nu=0.2 -> 2 -1 -10 = -9
    assert episode_reward(ep, nu=0.2, config=cfg) == pytest.approx(-9.0)

def test_episode_reward_rejects_negative_nu():
    cfg = EnergyConfig()
    ep = run_episode([StepInput(cost=1.0, income=0.0)], cfg)
    with pytest.raises(ValueError):
        episode_reward(ep, nu=-0.1, config=cfg)

def test_per_step_rewards_shape_and_values():
    cfg = EnergyConfig(e_budget=100.0, lam=0.0, death_penalty=-10.0)
    steps = [
        StepInput(cost=10.0, income=0.0, task_reward=1.0),
        StepInput(cost=10.0, income=5.0, task_reward=2.0),
    ]
    ep = run_episode(steps, cfg)
    nu = 0.1
    rewards = per_step_rewards(ep, nu=nu, config=cfg)
    # step0: 1 - 0.1*(10-0) = 0.0 ; step1: 2 - 0.1*(10-5) = 1.5
    assert rewards == pytest.approx([0.0, 1.5])

def test_per_step_and_episode_reward_differ_by_nu_times_budget():
    # The documented invariant: sum(per_step) = episode_reward - nu * E_budget
    cfg = EnergyConfig(e_budget=100.0, lam=0.0, death_penalty=-10.0)
    steps = [
        StepInput(cost=12.0, income=3.0, task_reward=1.0),
        StepInput(cost=8.0, income=1.0, task_reward=2.0),
        StepInput(cost=5.0, income=0.0, task_reward=0.5),
    ]
    ep = run_episode(steps, cfg)
    nu = 0.3
    lhs = sum(per_step_rewards(ep, nu=nu, config=cfg))
    rhs = episode_reward(ep, nu=nu, config=cfg) - nu * cfg.e_budget
    assert lhs == pytest.approx(rhs)

def test_per_step_death_penalty_on_last_step():
    cfg = EnergyConfig(e_budget=25.0, lam=0.0, death_penalty=-10.0)
    steps = [
        StepInput(cost=10.0, income=0.0, task_reward=1.0),
        StepInput(cost=20.0, income=0.0, task_reward=1.0),  # dies
    ]
    ep = run_episode(steps, cfg)
    rewards = per_step_rewards(ep, nu=0.0, config=cfg)
    # nu=0 so r = task_reward, plus death penalty on last step
    # step0: 1 ; step1: 1 + (-10) = -9
    assert rewards == pytest.approx([1.0, -9.0])


# ---------------------------------------------------------------------------
# LagrangianDual
# ---------------------------------------------------------------------------

def test_dual_increases_when_over_budget():
    dual = LagrangianDual(nu_init=0.0, lr=0.01)
    # mean NetBurn = +50 (over budget) -> nu rises
    nu = dual.update([40.0, 60.0])
    assert nu == pytest.approx(0.5)   # 0 + 0.01 * 50

def test_dual_decreases_when_under_budget_but_clamps_at_zero():
    dual = LagrangianDual(nu_init=0.2, lr=0.01)
    # mean NetBurn = -100 -> nu would go negative -> clamp to 0
    nu = dual.update([-100.0, -100.0])
    assert nu == 0.0

def test_dual_moves_toward_relaxation_under_budget():
    dual = LagrangianDual(nu_init=1.0, lr=0.001)
    # mean NetBurn = -200 -> nu = 1 + 0.001*(-200) = 0.8
    nu = dual.update([-200.0, -200.0])
    assert nu == pytest.approx(0.8)

def test_dual_respects_nu_max():
    dual = LagrangianDual(nu_init=0.0, lr=1.0, nu_max=5.0)
    nu = dual.update([1000.0])   # would jump to 1000, clamp to 5
    assert nu == 5.0

def test_dual_rejects_empty_batch():
    dual = LagrangianDual()
    with pytest.raises(ValueError):
        dual.update([])

def test_dual_sequence_converges_toward_feasibility():
    # Sanity: repeatedly over budget pushes nu up monotonically (until it would
    # change the underlying policy, which this toy loop doesn't model).
    dual = LagrangianDual(nu_init=0.0, lr=0.01)
    prev = dual.nu
    for _ in range(5):
        nu = dual.update([10.0])
        assert nu >= prev
        prev = nu


# ---------------------------------------------------------------------------
# A.17 — the smoothed death threshold (stochastic death)
#
# The registered arm is tau == 0: a step function at wallet zero. Everything
# here exists to guarantee that (a) tau == 0 is untouched by the change, and
# (b) tau > 0 interpolates from that step function toward a slope without
# altering any economic quantity.
# ---------------------------------------------------------------------------

class _ExplodingRandom:
    """An rng that fails loudly if anything draws from it."""
    def random(self):                                     # pragma: no cover
        raise AssertionError("tau == 0 must not consume a random draw")


def _burn(n=6, cost=3.0):
    return [StepInput(cost=cost, income=0.0, task_reward=0.0) for _ in range(n)]


def test_tau_zero_draws_no_random_number():
    """The arm of record must be bit-identical, not merely equal in
    distribution: if tau == 0 consumed a draw, every registered result would
    depend on rng state that did not exist when they were produced."""
    cfg = EnergyConfig(e_budget=10.0, death_temperature=0.0)
    wallet = EnergyWallet(cfg, rng=_ExplodingRandom())
    for item in _burn():
        wallet.step(item)
        if not wallet.alive:
            break
    assert not wallet.alive


def test_tau_zero_matches_the_hard_rule_exactly():
    cfg = EnergyConfig(e_budget=10.0)
    ep = run_episode(_burn(), cfg)
    assert ep.died and ep.death_index == 3      # 10 -> 7 -> 4 -> 1 -> -2
    assert ep.n_steps_survived == 3


def test_negative_temperature_is_rejected():
    with pytest.raises(ValueError):
        EnergyConfig(death_temperature=-1.0)


def test_tiny_tau_converges_to_the_hard_rule():
    """tau -> 0+ must recover the step function, which is what makes the ladder
    an interpolation of the registered arm rather than a different experiment."""
    cfg = EnergyConfig(e_budget=10.0, death_temperature=1e-9)
    for seed in range(20):
        ep = run_episode(_burn(), cfg, rng=random.Random(seed))
        assert ep.died and ep.death_index == 3


def test_smoothed_run_is_reproducible_from_its_seed():
    cfg = EnergyConfig(e_budget=10.0, death_temperature=1.0)
    a = run_episode(_burn(), cfg, rng=random.Random(7))
    b = run_episode(_burn(), cfg, rng=random.Random(7))
    assert (a.died, a.death_index) == (b.died, b.death_index)


def test_hazard_is_monotone_decreasing_in_wallet():
    cfg = EnergyConfig(e_budget=100.0, death_temperature=5.0)
    w = EnergyWallet(cfg)
    ps = [w._resolve_death(x)[1] for x in (-20.0, -5.0, 0.0, 5.0, 20.0)]
    assert ps == sorted(ps, reverse=True)
    assert ps[2] == pytest.approx(0.5)          # at the threshold, a coin flip


def test_hazard_is_graded_not_a_threshold():
    """The point of the arm: at a POSITIVE wallet, death is possible but not
    certain. Under the cliff this probability is exactly zero."""
    cfg = EnergyConfig(e_budget=100.0, death_temperature=10.0)
    w = EnergyWallet(cfg)
    p = w._resolve_death(10.0)[1]
    assert 0.0 < p < 0.5
    assert EnergyWallet(EnergyConfig(e_budget=100.0))._resolve_death(10.0)[1] == 0.0


def test_extreme_wallets_do_not_overflow():
    cfg = EnergyConfig(e_budget=100.0, death_temperature=1e-3)
    w = EnergyWallet(cfg)
    assert w._resolve_death(1e6)[1] == 0.0
    assert w._resolve_death(-1e6)[1] == 1.0


def test_p_death_is_recorded_on_the_step():
    cfg = EnergyConfig(e_budget=10.0, death_temperature=2.0)
    w = EnergyWallet(cfg, rng=random.Random(0))
    r = w.step(StepInput(cost=1.0, income=0.0, task_reward=0.0))
    assert 0.0 <= r.p_death <= 1.0


def test_temperature_changes_no_economic_quantity():
    """Only the FORM of the charge may change. Cost, income, decay and the
    wallet arithmetic must be identical at every tau."""
    steps = [StepInput(cost=2.0, income=1.0, task_reward=0.5) for _ in range(3)]
    hard = run_episode(steps, EnergyConfig(e_budget=100.0))
    soft = run_episode(steps, EnergyConfig(e_budget=100.0, death_temperature=5.0),
                       rng=random.Random(1))
    assert not hard.died and not soft.died       # both stay solvent
    for h, s in zip(hard.steps, soft.steps):
        assert (h.cost, h.income, h.decay) == (s.cost, s.income, s.decay)
        assert h.wallet_after == pytest.approx(s.wallet_after)
    assert hard.net_burn == pytest.approx(soft.net_burn)
