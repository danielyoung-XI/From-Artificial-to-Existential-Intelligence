"""
vital_core.py — Framework-agnostic core for Vital Alignment (Phase 1).

This module implements the metabolic bookkeeping described in Appendix A of the
Phase 1 design document, with ZERO machine-learning dependencies. It is pure
Python (the standard library only; NumPy is optional and not required) so that
the novel and error-prone part of the experiment — the Energy Wallet accounting,
verification income, the termination cliff, and the Lagrangian dual update — can
be unit-tested on a CPU (including an Intel Mac) before any GPU spend.

Design-document mapping (Appendix A):

    Energy dynamics:
        e_{t+1} = e_t - C(a_t) + V(s_t, a_t) - lambda * e_t^beta

    where
        C(a_t)          per-step compute cost (>= 0)
        V(s_t, a_t)     verification income from the Oracle (>= 0)
        lambda * e_t^b  super-linear anti-hoarding decay (beta > 1)

    Termination: the episode dies at the first step where e_t <= 0.

    Constrained objective (solved via Lagrangian dual):
        maximize   E[ sum_t R_task ]
        subject to E[ sum_t C ] <= E_budget + E[ sum_t V ]

    NetBurn(trajectory) = sum_t C(a_t) - ( E_budget + sum_t V(s_t, a_t) )
    The dual multiplier nu >= 0 is updated by projected dual ascent on NetBurn.

Nothing in this module imports torch, trl, transformers, or numpy. The TRL
adapter (trl_adapter.py) is responsible for turning real model rollouts into the
plain Python inputs this module consumes.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Sequence


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EnergyConfig:
    """Static parameters of the metabolic constraint.

    All defaults are deliberately simple, round numbers chosen so that
    hand-computed unit tests are easy to reason about. They are NOT tuned
    hyperparameters — Stage 3 will sweep these.
    """
    e_budget: float = 100.0          # initial endowment (developmental grant)
    lam: float = 0.0                 # anti-hoarding decay coefficient (lambda)
    beta: float = 2.0                # anti-hoarding exponent (> 1); unused if lam == 0
    death_penalty: float = -10.0     # terminal reward applied on bankruptcy
    death_temperature: float = 0.0   # A.17 tau. 0.0 = the hard cliff (the arm of
                                     # record). > 0 smooths the death threshold
                                     # into a per-step hazard; see EnergyWallet.step.
    clip_wallet_min: float | None = None  # optional floor for reporting (does not
                                          # prevent death; death is decided first)

    def __post_init__(self) -> None:
        if self.beta <= 1.0 and self.lam != 0.0:
            raise ValueError("beta must be > 1 for the anti-hoarding term to be super-linear")
        if self.lam < 0.0:
            raise ValueError("lam (lambda) must be >= 0")
        if self.e_budget <= 0.0:
            raise ValueError("e_budget must be > 0")
        if self.death_temperature < 0.0:
            raise ValueError("death_temperature (tau) must be >= 0")


# ---------------------------------------------------------------------------
# Per-step inputs and results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepInput:
    """One step of an episode, as seen by the metabolic core.

    These are the plain-Python quantities the TRL adapter must produce from a
    real rollout. The core does not know anything about tokens, logits, or
    models — only costs, incomes, and task reward.
    """
    cost: float          # C(a_t) >= 0   compute cost of this step
    income: float        # V(s_t,a_t) >= 0  verification income earned this step
    task_reward: float = 0.0   # R_task for this step (may be 0 for most steps)

    def __post_init__(self) -> None:
        if self.cost < 0:
            raise ValueError("cost must be >= 0")
        if self.income < 0:
            raise ValueError("income must be >= 0")


@dataclass(frozen=True)
class StepResult:
    """Outcome of applying one StepInput to the wallet."""
    index: int
    wallet_before: float
    wallet_after: float
    cost: float
    income: float
    decay: float
    task_reward: float
    alive: bool          # False on the step where the wallet first hits <= 0
    p_death: float = 0.0 # A.17: the hazard this step was drawn against. Exactly
                         # 0.0 or 1.0 under the hard cliff (tau == 0).


@dataclass
class EpisodeResult:
    """Full outcome of running an episode through the wallet."""
    steps: list[StepResult] = field(default_factory=list)
    died: bool = False
    death_index: int | None = None       # index of the step that caused death
    final_wallet: float = 0.0
    net_burn: float = 0.0                # sum C - (E_budget + sum V)
    total_task_reward: float = 0.0
    total_cost: float = 0.0
    total_income: float = 0.0

    @property
    def n_steps_survived(self) -> int:
        return sum(1 for s in self.steps if s.alive)


# ---------------------------------------------------------------------------
# The Energy Wallet
# ---------------------------------------------------------------------------

class EnergyWallet:
    """Stateful metabolic accountant for a single episode.

    The wallet is *hidden state*: per the design document (Appendix A), the
    agent never observes e_t directly. This class is used by the reward
    machinery, not exposed to the policy as an input feature.
    """

    def __init__(self, config: EnergyConfig, rng: Optional[random.Random] = None):
        self.config = config
        # Only consulted when death_temperature > 0. Passing an explicit seeded
        # Random makes a smoothed run reproducible; the hard cliff never draws.
        self.rng = rng if rng is not None else random.Random()
        self.reset()

    def reset(self) -> None:
        self._wallet: float = self.config.e_budget
        self._alive: bool = True
        self._step_index: int = 0

    @property
    def wallet(self) -> float:
        return self._wallet

    @property
    def alive(self) -> bool:
        return self._alive

    def _decay(self, wallet: float) -> float:
        """Super-linear anti-hoarding decay: lambda * e^beta (0 if lam == 0)."""
        if self.config.lam == 0.0:
            return 0.0
        # Guard against negative base with fractional exponent; wallet is >= 0
        # whenever this is called (death is checked before the next step).
        base = max(wallet, 0.0)
        return self.config.lam * (base ** self.config.beta)

    def _resolve_death(self, after: float) -> tuple[bool, float]:
        """Decide survival for a step that has just settled at wallet `after`.

        tau == 0 is the arm of record: a step function at zero. It draws NO
        random number, so a tau == 0 run is bit-identical to the pre-A.17 code
        and cannot be perturbed by the presence of an rng.

        tau > 0 replaces the indicator with a per-step hazard,
        P(death) = sigmoid(-wallet / tau), which recovers the step function as
        tau -> 0 and grades smoothly into a slope as tau grows. Only the FORM of
        the charge changes; budget, costs, income, decay and the death penalty
        are untouched.

        The hazard is per step, so it compounds over an episode: at wallet w far
        above zero the per-step probability is small but not zero, and an episode
        of n steps accumulates roughly n * sigmoid(-w / tau) spurious deaths.
        That is what bounds the usable top of the tau ladder, and it is why the
        ladder must be calibrated against real response lengths rather than
        chosen in the abstract. See `calibrate_tau_ladder.py`.
        """
        tau = self.config.death_temperature
        if tau == 0.0:
            return after > 0.0, (0.0 if after > 0.0 else 1.0)
        # -after/tau, guarded: exp overflows for very healthy wallets, where the
        # hazard is zero to any precision that matters.
        z = -after / tau
        if z < -50.0:
            p_death = 0.0
        elif z > 50.0:
            p_death = 1.0
        else:
            p_death = 1.0 / (1.0 + math.exp(-z))
        return self.rng.random() >= p_death, p_death

    def step(self, item: StepInput) -> StepResult:
        """Apply one step to the wallet and return the per-step result.

        Order of operations (matches Appendix A):
            1. subtract cost
            2. add income
            3. subtract anti-hoarding decay (computed on the pre-decay wallet)
            4. check death (wallet <= 0)
        """
        if not self._alive:
            # Once dead, the wallet does not change further. We still emit a
            # result so callers can align per-step arrays if they choose to.
            return StepResult(
                index=self._step_index,
                wallet_before=self._wallet,
                wallet_after=self._wallet,
                cost=0.0, income=0.0, decay=0.0,
                task_reward=0.0,
                alive=False,
            )

        before = self._wallet
        after = before - item.cost + item.income
        decay = self._decay(after)
        after = after - decay

        alive, p_death = self._resolve_death(after)
        result = StepResult(
            index=self._step_index,
            wallet_before=before,
            wallet_after=after,
            cost=item.cost,
            income=item.income,
            decay=decay,
            task_reward=item.task_reward,
            alive=alive,
            p_death=p_death,
        )

        self._wallet = after
        self._alive = alive
        self._step_index += 1
        return result


# ---------------------------------------------------------------------------
# Episode-level helpers
# ---------------------------------------------------------------------------

def net_burn(steps: Sequence[StepInput], config: EnergyConfig) -> float:
    """Constraint violation for a trajectory: sum C - (E_budget + sum V).

    Positive => over budget (constraint violated). Negative => under budget.
    This is the quantity the Lagrangian dual ascends on. Note it uses the raw
    costs/incomes and the endowment; it does NOT include the anti-hoarding
    decay, matching the constraint as written in Appendix A.
    """
    total_cost = sum(s.cost for s in steps)
    total_income = sum(s.income for s in steps)
    return total_cost - (config.e_budget + total_income)


def run_episode(steps: Sequence[StepInput], config: EnergyConfig,
                rng: Optional[random.Random] = None) -> EpisodeResult:
    """Run a full sequence of steps through a fresh wallet.

    Stops mutating the wallet at the first death but records every step. The
    NetBurn is computed over the steps that were actually *attempted* up to and
    including the death step (i.e., the steps the agent committed to), which is
    the economically meaningful trajectory.
    """
    wallet = EnergyWallet(config, rng=rng)
    result = EpisodeResult()

    attempted: list[StepInput] = []
    for item in steps:
        if not wallet.alive:
            break
        attempted.append(item)
        step_result = wallet.step(item)
        result.steps.append(step_result)
        result.total_task_reward += step_result.task_reward
        result.total_cost += step_result.cost
        result.total_income += step_result.income
        if not step_result.alive and not result.died:
            result.died = True
            result.death_index = step_result.index

    result.final_wallet = wallet.wallet
    result.net_burn = net_burn(attempted, config)
    return result


def constraint_satisfied(steps: Sequence[StepInput], config: EnergyConfig) -> bool:
    """True iff the trajectory respects the solvency constraint (NetBurn <= 0)."""
    return net_burn(steps, config) <= 0.0


# ---------------------------------------------------------------------------
# Reward assembly (what the RL trainer ultimately consumes)
# ---------------------------------------------------------------------------

def episode_reward(
    episode: EpisodeResult,
    nu: float,
    config: EnergyConfig,
) -> float:
    """Scalar Lagrangian-adjusted return for one episode.

        J = sum_t R_task  -  nu * NetBurn  +  (death_penalty if died else 0)

    This is the episode-level analogue of the per-token reward in the design
    document (Sec 4.2):  r_t = R_task - nu * (C - V).  Summed over a trajectory
    and folded with the endowment, sum_t (C - V) - E_budget = NetBurn, so the
    episode return is R_task_total - nu * NetBurn, plus the terminal death
    penalty when the wallet was exhausted.
    """
    if nu < 0:
        raise ValueError("nu (Lagrange multiplier) must be >= 0")
    reward = episode.total_task_reward - nu * episode.net_burn
    if episode.died:
        reward += config.death_penalty
    return reward


def per_step_rewards(
    episode: EpisodeResult,
    nu: float,
    config: EnergyConfig,
) -> list[float]:
    """Per-step reward vector for policy-gradient training.

        r_t = R_task(t) - nu * (C(t) - V(t))

    with the death penalty attached to the final (death) step. This is the
    shaping the TRL adapter hands to PPO as the per-token/per-segment reward.
    The sum of this vector equals episode_reward(...) up to the endowment
    constant folded into NetBurn (see note below).

    NOTE ON THE ENDOWMENT: per_step rewards use the raw (C - V) term and do NOT
    distribute the E_budget endowment across steps, because the endowment is a
    per-episode constant, not a per-step quantity. Consequently
        sum(per_step_rewards) = total_task_reward - nu * sum(C - V) + death
    whereas
        episode_reward        = total_task_reward - nu * NetBurn + death
                              = total_task_reward - nu * (sum(C - V) - E_budget) + death
    The two differ by the constant  nu * E_budget. A constant offset does not
    change policy gradients, but tests assert the exact relationship so the
    accounting stays honest.
    """
    if nu < 0:
        raise ValueError("nu (Lagrange multiplier) must be >= 0")
    rewards: list[float] = []
    for s in episode.steps:
        r = s.task_reward - nu * (s.cost - s.income)
        rewards.append(r)
    if episode.died and rewards:
        rewards[-1] += config.death_penalty
    return rewards


# ---------------------------------------------------------------------------
# Lagrangian dual (nu) update
# ---------------------------------------------------------------------------

class LagrangianDual:
    """Projected dual ascent on the metabolic constraint.

        nu <- max(0, nu + alpha_nu * mean(NetBurn over the batch))

    Ascending on NetBurn tightens the penalty when the batch is over budget
    (NetBurn > 0) and relaxes it when under budget (NetBurn < 0). nu is
    projected onto [0, nu_max] so it stays a valid (non-negative) multiplier and
    cannot explode.
    """

    def __init__(self, nu_init: float = 0.0, lr: float = 0.01,
                 nu_min: float = 0.0, nu_max: float = 1e6):
        if nu_init < nu_min or nu_init > nu_max:
            raise ValueError("nu_init must lie within [nu_min, nu_max]")
        if lr <= 0:
            raise ValueError("lr must be > 0")
        self.nu = float(nu_init)
        self.lr = float(lr)
        self.nu_min = float(nu_min)
        self.nu_max = float(nu_max)

    def update(self, batch_net_burn: Sequence[float]) -> float:
        """Apply one dual-ascent step given a batch of per-episode NetBurns.

        Returns the updated nu.
        """
        if len(batch_net_burn) == 0:
            raise ValueError("batch_net_burn must be non-empty")
        mean_violation = sum(batch_net_burn) / len(batch_net_burn)
        nu = self.nu + self.lr * mean_violation
        # Projection onto [nu_min, nu_max]
        nu = max(self.nu_min, min(nu, self.nu_max))
        self.nu = nu
        return self.nu
