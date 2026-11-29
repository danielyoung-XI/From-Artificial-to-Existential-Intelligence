"""
test_trl_adapter.py — Tests for the TRL adapter using pure-Python stubs.

Confirms the adapter (a) imports without any ML dependencies, (b) assembles
StepInputs correctly from cost/oracle/task callables, (c) produces the same
numbers the verified core would, and (d) manages the nu dual update per batch.
"""

import pytest

from vital_core import EnergyConfig, LagrangianDual
from trl_adapter import (
    ClaimPenaltyRewardAdapter,
    SoftPenaltyRewardAdapter,
    SoftWalletRewardAdapter,
    VitalRewardAdapter,
    build_steps,
)


# Stub callables (stand in for tokenizer/FLOP-cost and entailment oracle)
def _cost(resp):
    # one "step" per whitespace token, unit cost 10 each
    return [10.0] * len(resp.split())

def _oracle(resp, ctx):
    # a token earns income 5 iff it is tagged [cite]
    return [5.0 if tok.startswith("[cite]") else 0.0 for tok in resp.split()]

def _task(resp, ctx):
    return [1.0] * len(resp.split())


def test_build_steps_aligns_lengths():
    steps = build_steps("[cite]a b c", "ctx", _cost, _oracle, _task)
    assert len(steps) == 3
    assert steps[0].cost == 10.0 and steps[0].income == 5.0
    assert steps[1].income == 0.0

def test_build_steps_raises_on_mismatch():
    with pytest.raises(ValueError):
        build_steps("a b", "ctx", lambda r: [1.0, 2.0], lambda r, c: [1.0], None)

def test_vital_adapter_scalar_reward_matches_hand_calc():
    adapter = VitalRewardAdapter(
        config=EnergyConfig(e_budget=100.0, lam=0.0),
        cost_fn=_cost, oracle_fn=_oracle, task_reward_fn=_task,
    )
    # "[cite]Paris is the capital" -> 4 tokens
    # cost sum = 40 ; income sum = 5 ; task = 4 ; NetBurn = 40-(100+5) = -65
    # nu = 0 -> reward = 4 - 0 = 4 ; survives (wallet stays positive)
    r = adapter.reward_for("[cite]Paris is the capital", "France")
    assert r == pytest.approx(4.0)

def test_vital_adapter_records_net_burn_and_updates_nu():
    # STRUCTURAL NOTE: in a single episode, positive NetBurn (over budget) only
    # occurs when the agent DIES — if it survives to the end, NetBurn is
    # necessarily negative (wallet > 0  <=>  sum_cost - sum_income < budget  <=>
    # NetBurn < 0). So to exercise "nu rises when over budget," we need a death
    # trajectory. Here: budget 25, costs [10, 20] -> 25->15 (alive) ->-5 (dead).
    adapter = VitalRewardAdapter(
        config=EnergyConfig(e_budget=25.0, lam=0.0),
        cost_fn=lambda resp: [10.0, 20.0],
        oracle_fn=lambda resp, ctx: [0.0, 0.0],
        task_reward_fn=lambda resp, ctx: [1.0, 1.0],
        dual=LagrangianDual(nu_init=0.0, lr=0.01),
    )
    adapter.reward_for("dummy", "ctx")
    # attempted steps = [10, 20]; NetBurn = 30 - (25 + 0) = 5 (over budget)
    new_nu = adapter.update_nu()
    assert new_nu == pytest.approx(0.05)   # 0 + 0.01*5

def test_soft_penalty_adapter_matches_hand_calc():
    soft = SoftPenaltyRewardAdapter(
        cost_fn=_cost, oracle_fn=_oracle, penalty_coef=0.2, task_reward_fn=_task,
    )
    # "[cite]Paris is the capital": task=4 ; unverified cost = (10-5)+10+10+10 = 35
    # reward = 4 - 0.2*35 = -3.0
    r = soft.reward_for("[cite]Paris is the capital", "France")
    assert r == pytest.approx(-3.0)

def test_soft_penalty_frontier_monotonic_in_coef():
    # Sweeping the penalty coefficient should monotonically decrease reward for a
    # response that has unverified cost (this is what traces Arm B's frontier).
    resp = "[cite]a b c d"
    rewards = []
    for coef in [0.0, 0.1, 0.5, 1.0]:
        soft = SoftPenaltyRewardAdapter(
            cost_fn=_cost, oracle_fn=_oracle, penalty_coef=coef, task_reward_fn=_task,
        )
        rewards.append(soft.reward_for(resp, "ctx"))
    assert rewards == sorted(rewards, reverse=True)   # strictly non-increasing


# ---------------------------------------------------------------------------
# A.11: Arm B re-specification — B1 (claim-level) and B2 (soft wallet)
# ---------------------------------------------------------------------------

def _words(resp):
    return resp.split()


def test_claim_penalty_adapter_hand_checked():
    # 3 claims, 2 verified; task 5 -> 5 + 10*2 - 2.0*1 = 23
    adapter = ClaimPenaltyRewardAdapter(
        claim_stats_fn=lambda r, c: (3, 2), penalty_coef=2.0,
        income_per_verified_claim=10.0,
        task_reward_fn=lambda r, c: [5.0])
    assert adapter.reward_for("anything", "ctx") == pytest.approx(23.0)


def test_claim_penalty_all_unverified_is_negative():
    adapter = ClaimPenaltyRewardAdapter(
        claim_stats_fn=lambda r, c: (2, 0), penalty_coef=4.0)
    assert adapter.reward_for("x", "c") == pytest.approx(-8.0)


def test_claim_penalty_rejects_impossible_stats():
    adapter = ClaimPenaltyRewardAdapter(
        claim_stats_fn=lambda r, c: (1, 2), penalty_coef=1.0)
    with pytest.raises(ValueError):
        adapter.reward_for("x", "c")


def test_claim_penalty_fixes_the_autopsy_misspecification():
    """THE A.11 regression: a fully verified, fully cited, task-correct
    26-word answer must beat silence. Under the as-run word-level penalty it
    scored 5 - coef*25 (optimum = silence); under B1 it earns income."""
    n_words = 26
    coef = 2.0
    # as-run word variant: income 10 on the verified claim's LAST word only
    word_cost = lambda r: [1.0] * len(_words(r))
    def word_income(r, c):
        inc = [0.0] * len(_words(r))
        inc[-1] = 10.0                       # one verified claim, last word
        return inc
    legacy = SoftPenaltyRewardAdapter(
        cost_fn=word_cost, oracle_fn=word_income, penalty_coef=coef,
        task_reward_fn=lambda r, c: [5.0])
    b1 = ClaimPenaltyRewardAdapter(
        claim_stats_fn=lambda r, c: (1, 1), penalty_coef=coef,
        income_per_verified_claim=10.0,
        task_reward_fn=lambda r, c: [5.0])
    resp = " ".join(["w"] * n_words)
    legacy_r = legacy.reward_for(resp, "ctx")
    b1_r = b1.reward_for(resp, "ctx")
    assert legacy_r == pytest.approx(5.0 - coef * (n_words - 1))  # -45: bug
    assert legacy_r < 0.0                  # silence beats the perfect answer
    assert b1_r == pytest.approx(15.0)     # 5 task + 10 income - 0 penalty
    assert b1_r > 0.0                      # perfect answer beats silence


def test_soft_wallet_within_budget_is_penalty_free():
    # 26 words * 1.0 cost, one verified claim (10), budget 40:
    # NetBurn = 26 - (40 + 10) = -24 -> max(.,0)=0 -> reward = task
    resp = " ".join(["w"] * 26)
    def income(r, c):
        inc = [0.0] * len(_words(r)); inc[-1] = 10.0; return inc
    adapter = SoftWalletRewardAdapter(
        cost_fn=lambda r: [1.0] * len(_words(r)), oracle_fn=income,
        penalty_coef=3.0, e_budget=40.0, task_reward_fn=lambda r, c: [5.0])
    assert adapter.reward_for(resp, "ctx") == pytest.approx(5.0)


def test_soft_wallet_prices_overshoot_linearly():
    # 12 words, zero income, budget 5: NetBurn = 12 - 5 = 7 -> -coef*7
    resp = " ".join(["w"] * 12)
    adapter = SoftWalletRewardAdapter(
        cost_fn=lambda r: [1.0] * len(_words(r)),
        oracle_fn=lambda r, c: [0.0] * len(_words(r)),
        penalty_coef=2.0, e_budget=5.0)
    assert adapter.reward_for(resp, "ctx") == pytest.approx(-14.0)


def test_soft_wallet_matches_vital_core_net_burn_quantity():
    """B2 must price EXACTLY the quantity vital_core.net_burn measures:
    NetBurn = sum(cost) - (e_budget + sum(income))."""
    from vital_core import StepInput, net_burn
    words = ["a", "b", "c", "d", "e", "f"]
    costs = [1.0] * 6
    incomes = [0.0, 0.0, 10.0, 0.0, 0.0, 0.0]
    cfg = EnergyConfig(e_budget=2.0)
    steps = [StepInput(cost=c, income=v) for c, v in zip(costs, incomes)]
    expected_burn = net_burn(steps, cfg)     # 6 - (2 + 10) = -6
    adapter = SoftWalletRewardAdapter(
        cost_fn=lambda r: costs, oracle_fn=lambda r, c: incomes,
        penalty_coef=1.5, e_budget=2.0)
    reward = adapter.reward_for(" ".join(words), "ctx")
    assert reward == pytest.approx(-1.5 * max(expected_burn, 0.0))


def test_soft_wallet_length_mismatch_raises():
    adapter = SoftWalletRewardAdapter(
        cost_fn=lambda r: [1.0, 1.0], oracle_fn=lambda r, c: [0.0],
        penalty_coef=1.0)
    with pytest.raises(ValueError):
        adapter.reward_for("x y", "ctx")


# ---------------------------------------------------------------------------
# A.13 item 2 (C1): solvency-at-completion with total forfeiture
# ---------------------------------------------------------------------------

def _c1_adapter(per_token=True, econ=5.0, catastrophe=60.0, incomes=None,
                task=None):
    """Adapter with unit word cost and injectable income/task vectors."""
    from trl_adapter import VitalRewardAdapter
    from vital_core import EnergyConfig
    inc = incomes or {}
    return VitalRewardAdapter(
        config=EnergyConfig(e_budget=catastrophe),
        cost_fn=lambda resp: [1.0] * len(resp.split()),
        oracle_fn=lambda resp, ctx: inc.get(
            ctx, [0.0] * len(resp.split())),
        task_reward_fn=task,
        per_token=per_token,
        solvency_budget=econ)


def test_solvency_solvent_episode_matches_legacy_rewards():
    # 3 words, econ budget 5: cost 3 < 5 -> solvent; rewards identical to the
    # pre-A.13 path at the same nu (0.0): task-free, so all zeros.
    a = _c1_adapter()
    assert a.reward_for("one two three", "k") == [0.0, 0.0, 0.0]


def test_solvency_insolvent_total_forfeiture_per_token():
    # 8 words, econ 5, no income: econ_burn = 8 - 5 = 3 >= 0 -> insolvent.
    # TOTAL forfeiture: everything zeroed, death_penalty on the final step —
    # even task reward earned along the way is forfeited.
    def task(resp, ctx):
        v = [0.0] * len(resp.split()); v[-1] = 5.0; return v
    a = _c1_adapter(task=task)
    vec = a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k")
    assert vec == [0.0] * 7 + [-10.0]
    assert sum(vec) == -10.0          # the whole episode is worth the penalty


def test_solvency_insolvent_scalar_mode():
    a = _c1_adapter(per_token=False)
    assert a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k") == -10.0


def test_solvency_income_restores_solvency():
    # 8 words with +10 income on the last word: econ_burn = 8 - (5+10) < 0
    # -> solvent; per-step rewards at nu=0 are just zeros (income visible to
    # the wallet/constraint, not the nu=0 reward) — the pre-A.13 contract.
    inc = {"k": [0.0] * 7 + [10.0]}
    a = _c1_adapter(incomes=inc)
    vec = a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k")
    assert vec == [0.0] * 8


def test_solvency_dual_ascends_on_economic_budget_not_catastrophe():
    # Wallet (catastrophe 60) never binds, but the ECONOMIC budget is
    # violated: nu must rise. Pre-A.13 this exact episode left nu at 0 —
    # the measured cause-1 failure (nu = 0.0 on all 124 batches x 3 seeds).
    a = _c1_adapter()
    a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k")   # econ_burn = +3
    nu = a.update_nu()
    assert nu > 0.0
    # and a solvent batch relaxes it back toward 0 (projected at 0)
    a.reward_for("one two", "k")                     # econ_burn = 2-5 = -3
    assert a.update_nu() < nu


def test_solvency_catastrophe_death_also_total_forfeiture():
    # cost 2.5/word, catastrophe budget 6: death mid-episode at word 3 of 4.
    # Under solvency mode ANY death is the cliff: total forfeiture, penalty
    # on the last ATTEMPTED step (3 attempted, not 4) — the vector length
    # matches attempted steps, preserving the pad_dead_word_rewards contract.
    from trl_adapter import VitalRewardAdapter
    from vital_core import EnergyConfig
    a = VitalRewardAdapter(
        config=EnergyConfig(e_budget=6.0),
        cost_fn=lambda resp: [2.5] * len(resp.split()),
        oracle_fn=lambda resp, ctx: [0.0] * len(resp.split()),
        per_token=True, solvency_budget=5.0)
    vec = a.reward_for("w1 w2 w3 w4", "k")
    assert len(vec) == 3               # attempted steps only (died at step 3)
    assert vec == [0.0, 0.0, -10.0]


def test_solvency_empty_response_is_solvent():
    a = _c1_adapter()
    assert a.reward_for("", "k") == []
    assert a.update_nu() == 0.0        # econ_burn = -5, projected at nu_min 0


def test_solvency_validation():
    import pytest
    from trl_adapter import VitalRewardAdapter
    from vital_core import EnergyConfig
    kw = dict(cost_fn=lambda r: [], oracle_fn=lambda r, c: [])
    with pytest.raises(ValueError):
        VitalRewardAdapter(config=EnergyConfig(e_budget=60.0),
                           solvency_budget=0.0, **kw)
    with pytest.raises(ValueError):   # economic must sit BELOW catastrophe
        VitalRewardAdapter(config=EnergyConfig(e_budget=20.0),
                           solvency_budget=20.0, **kw)


def test_solvency_none_is_byte_identical_legacy():
    # The A.13 knob off => the exact pre-A.13 accounting (A.10 semantics):
    # death penalty on last attempted step, income/task rewards KEPT.
    from trl_adapter import VitalRewardAdapter
    from vital_core import EnergyConfig
    def mk(solvency):
        kw = dict(config=EnergyConfig(e_budget=6.0),
                  cost_fn=lambda resp: [2.5] * len(resp.split()),
                  oracle_fn=lambda resp, ctx: [0.0] * len(resp.split()),
                  per_token=True)
        if solvency is not None:
            kw["solvency_budget"] = solvency
        return VitalRewardAdapter(**kw)
    legacy = mk(None).reward_for("w1 w2 w3 w4", "k")
    assert legacy == [0.0, 0.0, -10.0]   # A.10: penalty on death step, no zeroing of earlier task/income (none here)


# ---------------------------------------------------------------------------
# A.13.1: death/hinged-mean batch telemetry (P1' gate) + threaded penalty
# ---------------------------------------------------------------------------

def test_a131_batch_telemetry_counts_insolvency_deaths():
    # One insolvent (8 words vs econ 5) + one solvent episode per batch.
    a = _c1_adapter()
    a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k")   # econ_burn +3 -> death
    a.reward_for("one two", "k")                    # econ_burn -3 -> lives
    t = a.batch_telemetry()
    assert t["deaths"] == 1
    # hinged mean = mean(max(burn,0)) = (3 + 0) / 2 — the signal a hinged
    # dual WOULD see; the signed mean is (3 - 3)/2 = 0, the exact property
    # that kept nu at 0.0 through the 2026-07-11 pathology.
    assert t["hinged_mean_netburn"] == pytest.approx(1.5)


def test_a131_telemetry_cleared_by_update_nu():
    a = _c1_adapter()
    a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k")
    assert a.batch_telemetry()["deaths"] == 1
    a.update_nu()
    t = a.batch_telemetry()
    assert t == {"deaths": 0, "hinged_mean_netburn": 0.0}
    a.update_nu()                       # empty-buffer path also resets
    assert a.batch_telemetry()["deaths"] == 0


def test_a131_telemetry_counts_legacy_midepisode_deaths():
    # C2/legacy path (solvency_budget None): wallet death must count too.
    from trl_adapter import VitalRewardAdapter
    from vital_core import EnergyConfig
    a = VitalRewardAdapter(
        config=EnergyConfig(e_budget=6.0),
        cost_fn=lambda resp: [2.5] * len(resp.split()),
        oracle_fn=lambda resp, ctx: [0.0] * len(resp.split()),
        per_token=True)
    a.reward_for("w1 w2 w3 w4", "k")    # dies at word 3
    a.reward_for("w1 w2", "k")          # cost 5 < 6 -> lives
    assert a.batch_telemetry()["deaths"] == 1


def test_a131_death_penalty_threads_from_energy_config():
    # The A.13.1 EV fix: dp -1 instead of -10 — total forfeiture retained
    # (vector zeroed), only the terminal charge shrinks.
    from trl_adapter import VitalRewardAdapter
    from vital_core import EnergyConfig
    a = VitalRewardAdapter(
        config=EnergyConfig(e_budget=60.0, death_penalty=-1.0),
        cost_fn=lambda resp: [1.0] * len(resp.split()),
        oracle_fn=lambda resp, ctx: [0.0] * len(resp.split()),
        per_token=True, solvency_budget=5.0)
    vec = a.reward_for("w1 w2 w3 w4 w5 w6 w7 w8", "k")
    assert vec == [0.0] * 7 + [-1.0]
