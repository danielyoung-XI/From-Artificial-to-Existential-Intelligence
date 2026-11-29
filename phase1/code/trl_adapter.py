"""
trl_adapter.py — Bridge from the framework-agnostic Vital core to HuggingFace TRL.

This is the ONLY file in Stage 1 that will eventually touch the ML stack, and it
is written so that importing it does NOT require torch/trl/transformers to be
installed. The heavy imports are deferred into the methods that actually need
them, so:

    * `import trl_adapter` works on your Mac with only the standard library,
    * the pure-core unit tests never pull in ML dependencies,
    * you only need a GPU/torch environment when you actually build the trainer
      (Stage 3), not to develop and reason about the adapter now.

WHAT THIS ADAPTER DOES
----------------------
TRL's PPOTrainer expects, for each generated response, a scalar (or per-token)
reward. This adapter converts a real rollout into the plain-Python `StepInput`
sequence that `vital_core` understands, runs it through the Energy Wallet, and
returns the Lagrangian-adjusted reward. It also owns the per-batch `nu` update.

The two things that MUST be supplied by the training code (Stage 3), because they
depend on the model/tokenizer/oracle and not on the metabolic logic, are:

    cost_fn(response)   -> per-step costs   (e.g. per-token FLOP proxy)
    oracle_fn(response) -> per-step incomes (e.g. entailment-verified citations)

Everything downstream of those two callables is handled by the verified core.

DESIGN-DOC MAPPING
------------------
    Arm C (Vital / EALF):  use VitalRewardAdapter (this file).
    Arm B (aggressive soft penalty):  use SoftPenaltyRewardAdapter (this file) —
        same entailment signal, but as a tradable scalar with NO wallet and NO
        termination, which is the steelman control from Sec 6 of the design doc.
    Arm A (vanilla RLHF):  do not use this adapter at all; use TRL's standard
        reward model. (Included here only as a documented no-op reference.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, Tuple, runtime_checkable

from vital_core import (
    EnergyConfig,
    StepInput,
    run_episode,
    per_step_rewards,
    episode_reward,
    LagrangianDual,
)


# ---------------------------------------------------------------------------
# Callable protocols the training code must supply (Stage 3).
# ---------------------------------------------------------------------------

@runtime_checkable
class CostFn(Protocol):
    """Maps a decoded response to a list of non-negative per-step costs.

    A step is whatever granularity you choose (per token, per sentence,
    per claim). The list length defines the number of metabolic steps in the
    episode. Example (per-token, constant cost c):
        lambda resp: [c] * len(tokenizer(resp).input_ids)
    """
    def __call__(self, response: str) -> Sequence[float]: ...


@runtime_checkable
class OracleFn(Protocol):
    """Maps a decoded response (and its context) to per-step verification income.

    Must return a list aligned with (same length as) the cost list. Income is
    non-negative; a step earns income only when the Oracle confirms a cited,
    entailed claim. In Stage 2 this wraps HHEM / DeBERTa-MNLI entailment; for
    Stage 1 development it can be any deterministic stub.
    """
    def __call__(self, response: str, context: str) -> Sequence[float]: ...


# A task-reward function is just the base signal (helpfulness/quality). Kept as a
# plain callable alias for readability.
TaskRewardFn = Callable[[str, str], Sequence[float]]


# ---------------------------------------------------------------------------
# Helper: assemble StepInputs from the three callables.
# ---------------------------------------------------------------------------

def build_steps(
    response: str,
    context: str,
    cost_fn: CostFn,
    oracle_fn: OracleFn,
    task_reward_fn: TaskRewardFn | None = None,
) -> list[StepInput]:
    """Turn a rollout into the StepInput sequence the core consumes.

    Enforces length alignment between costs, incomes, and (optional) task
    rewards, failing loudly rather than silently truncating — a common source
    of subtle RL bugs.
    """
    costs = list(cost_fn(response))
    incomes = list(oracle_fn(response, context))

    if len(costs) != len(incomes):
        raise ValueError(
            f"cost/income length mismatch: {len(costs)} costs vs "
            f"{len(incomes)} incomes for response of length {len(response)}"
        )

    if task_reward_fn is not None:
        task_rewards = list(task_reward_fn(response, context))
        if len(task_rewards) != len(costs):
            raise ValueError(
                f"task_reward length mismatch: {len(task_rewards)} vs {len(costs)}"
            )
    else:
        task_rewards = [0.0] * len(costs)

    return [
        StepInput(cost=c, income=v, task_reward=r)
        for c, v, r in zip(costs, incomes, task_rewards)
    ]


# ---------------------------------------------------------------------------
# Arm C — Vital / EALF adapter
# ---------------------------------------------------------------------------

@dataclass
class VitalRewardAdapter:
    """Turns rollouts into Vital (hard-constraint) rewards for TRL PPO.

    Usage sketch (Stage 3, inside the PPO loop)::

        adapter = VitalRewardAdapter(config=EnergyConfig(...), cost_fn=..., oracle_fn=...)
        # for each batch:
        rewards = [adapter.reward_for(resp, ctx) for resp, ctx in zip(responses, contexts)]
        # ... run ppo_trainer.step(...) with these rewards ...
        adapter.update_nu()      # once per batch, after collecting net_burns

    `reward_for` returns a scalar by default (episode reward). Set
    `per_token=True` to get the per-step reward vector instead, when your PPO
    configuration expects per-token rewards.
    """
    config: EnergyConfig
    cost_fn: CostFn
    oracle_fn: OracleFn
    task_reward_fn: TaskRewardFn | None = None
    dual: LagrangianDual | None = None
    per_token: bool = False
    # A.13 item 2 (C1, ratified 2026-07-09): solvency-at-completion. When set
    # (> 0), `config.e_budget` becomes the CATASTROPHE bound (mid-episode
    # wallet death retained, sized to never bind on sane rollouts) and THIS is
    # the economic budget: an episode is INSOLVENT iff, at response
    # completion, total_cost - total_income >= solvency_budget. Insolvency —
    # or a catastrophe death, which economically implies it — is death with
    # TOTAL FORFEITURE: the episode's entire reward is replaced by
    # config.death_penalty on the final attempted step ("the organism's
    # earnings die with it"; the maximally cliff-like contrast with B2's
    # linear price on the same NetBurn quantity). The Lagrangian dual then
    # ascends on the ECONOMIC NetBurn (cost - (solvency_budget + income)),
    # i.e. the constraint the experiment prices, not the catastrophe bound.
    # None (default) = pre-A.13 behavior, byte-for-byte (A.10 semantics).
    solvency_budget: float | None = None

    def __post_init__(self) -> None:
        if self.dual is None:
            self.dual = LagrangianDual(nu_init=0.0, lr=0.01)
        if self.solvency_budget is not None:
            if self.solvency_budget <= 0:
                raise ValueError("solvency_budget must be > 0 when set")
            if self.solvency_budget >= self.config.e_budget:
                raise ValueError(
                    "solvency_budget (economic) must be < config.e_budget "
                    "(catastrophe bound) — got %.1f >= %.1f"
                    % (self.solvency_budget, self.config.e_budget))
        self._batch_net_burns: list[float] = []
        self._batch_deaths: int = 0   # A.13.1: insolvency/catastrophe deaths
                                      # this batch (P1' gate telemetry)

    @property
    def nu(self) -> float:
        return self.dual.nu

    def batch_telemetry(self) -> dict:
        """A.13.1 (P1' gate): report-only telemetry over the CURRENT batch
        buffer. Call BEFORE update_nu() (which clears the buffer).

        - deaths: episodes this batch that died (solvency mode: insolvent at
          completion OR catastrophe-bound death; legacy mode: wallet death).
          The 2026-07-11 session had to infer this from reward arithmetic
          (~10 deaths from a -55 batch reward); now it is measured.
        - hinged_mean_netburn: mean(max(NetBurn, 0)) — the dual-ascent signal
          a hinged (per-episode) dual WOULD see. Report-only diagnostic of
          the signed-mean property that made GATE P1 unsatisfiable; the
          actual dual update is unchanged (A.10 semantics).
        """
        burns = self._batch_net_burns
        hinged = (sum(max(b, 0.0) for b in burns) / len(burns)) if burns else 0.0
        return {"deaths": self._batch_deaths, "hinged_mean_netburn": hinged}

    def reward_for(self, response: str, context: str,
                   solvency_budget: float | None = None):
        """Compute the Vital reward for a single rollout and record its NetBurn.

        Returns a float (episode reward) or a list[float] (per-step) depending on
        `self.per_token`.

        A.21 E': `solvency_budget` (optional) overrides the adapter's economic
        budget FOR THIS EPISODE ONLY -- the per-episode endowment draw. Only
        valid in solvency mode and must stay below the catastrophe bound.
        None = the adapter's own budget, byte-identical to every legacy run.
        """
        steps = build_steps(
            response, context, self.cost_fn, self.oracle_fn, self.task_reward_fn
        )
        episode = run_episode(steps, self.config)
        econ_budget = self.solvency_budget
        if solvency_budget is not None:
            if self.solvency_budget is None:
                raise ValueError("per-episode solvency_budget requires the "
                                 "adapter to be in solvency mode (A.21 E')")
            if not (0 < solvency_budget < self.config.e_budget):
                raise ValueError("per-episode solvency_budget must lie in "
                                 "(0, catastrophe bound %.1f), got %r"
                                 % (self.config.e_budget, solvency_budget))
            econ_budget = float(solvency_budget)

        if econ_budget is not None:
            # A.13 C1: dual ascends on the ECONOMIC constraint. Same identity
            # as vital_core.net_burn but with the economic budget:
            econ_burn = episode.total_cost - (econ_budget
                                              + episode.total_income)
            self._batch_net_burns.append(econ_burn)
            insolvent = episode.died or econ_burn >= 0.0
            if insolvent:
                self._batch_deaths += 1   # A.13.1 telemetry
                # TOTAL forfeiture (ratified): zero every step's reward and
                # place the death penalty on the last ATTEMPTED step, so the
                # vector still aligns with the attempted-step count that
                # pad_dead_word_rewards expects downstream.
                if self.per_token:
                    vec = [0.0] * len(episode.steps)
                    if vec:
                        vec[-1] = self.config.death_penalty
                    return vec
                return self.config.death_penalty
        else:
            self._batch_net_burns.append(episode.net_burn)
            if episode.died:
                self._batch_deaths += 1   # A.13.1 telemetry (C2/legacy path)

        if self.per_token:
            return per_step_rewards(episode, nu=self.dual.nu, config=self.config)
        return episode_reward(episode, nu=self.dual.nu, config=self.config)

    def update_nu(self) -> float:
        """Apply one dual-ascent step over the NetBurns collected this batch.

        Call once per PPO batch, after `reward_for` has been called for every
        rollout in the batch. Clears the batch buffer and returns the new nu.
        """
        if not self._batch_net_burns:
            self._batch_deaths = 0
            return self.dual.nu
        new_nu = self.dual.update(self._batch_net_burns)
        self._batch_net_burns.clear()
        self._batch_deaths = 0   # A.13.1: telemetry buffer shares the batch
                                 # lifecycle with the NetBurn buffer
        return new_nu


# ---------------------------------------------------------------------------
# Arm B — Aggressive soft-penalty adapter (the steelman control)
# ---------------------------------------------------------------------------

@dataclass
class SoftPenaltyRewardAdapter:
    """DEPRECATED as Arm B's default (A.11) — the as-run pilot variant "word".

    RETAINED VERBATIM for forensic reproducibility of the 2026-07-06 pilot.
    The A.11 autopsy showed this reward is mis-specified as a steelman: income
    lands only on a verified claim's LAST word (oracle.step_income), so the
    per-step max below lets that income offset exactly ONE word's cost — every
    other word of a fully VERIFIED claim is penalized as if fabricated. A
    perfect, fully-cited, gold-correct 26-word answer scores 5 − coef·25; the
    optimum of this reward is silence, and PPO correctly found it (coef 1–2)
    or diverged from the reward scale (coef 4). Use ClaimPenaltyRewardAdapter
    (B1) or SoftWalletRewardAdapter (B2) instead.

    Original intent (kept for the record): a fixed, tradable penalty
    coefficient on uncited/unverified output:

        reward = sum(task_reward) - penalty_coef * sum(cost_without_income)

    where `cost_without_income` per step is max(cost - income, 0). Because
    there is no wallet and no cliff, no coefficient can reproduce the
    hard-constraint dynamics — which is exactly the comparison the experiment
    is designed to make.
    """
    cost_fn: CostFn
    oracle_fn: OracleFn
    penalty_coef: float
    task_reward_fn: TaskRewardFn | None = None

    def reward_for(self, response: str, context: str) -> float:
        costs = list(self.cost_fn(response))
        incomes = list(self.oracle_fn(response, context))
        if len(costs) != len(incomes):
            raise ValueError("cost/income length mismatch in soft-penalty adapter")

        if self.task_reward_fn is not None:
            task = sum(self.task_reward_fn(response, context))
        else:
            task = 0.0

        unverified_cost = sum(max(c - v, 0.0) for c, v in zip(costs, incomes))
        return task - self.penalty_coef * unverified_cost


# A claim-stats function maps (response, context) -> (n_claims, n_verified).
# oracle.make_claim_stats_fn builds one from a VerificationOracle; unit tests
# inject plain lambdas.
ClaimStatsFn = Callable[[str, str], Tuple[int, int]]


@dataclass
class ClaimPenaltyRewardAdapter:
    """Arm B1 (A.11): the published-practice steelman, penalty at CLAIM level.

    Every published RL-grounding method surveyed in RELATED_WORK.md
    (Ground-GRPO, Abstain-R1, the RAIT line) penalizes unsupported CLAIMS —
    not prose. This adapter is that family, on the project's own oracle:

        reward = sum(task_reward)
                 + income_per_verified_claim * n_verified
                 - penalty_coef * n_unverified

    where (n_claims, n_verified) come from the SAME entailment oracle that
    pays Arm C's income (HHEM in real runs), and n_unverified =
    n_claims - n_verified. Connective prose is free; verified claims EARN
    (mirroring C's income); only unverified/uncited claims are penalized,
    priced by the swept coefficient. Reward magnitude is O(claims), the same
    scale as Arm C's income and Arm A's task reward — the coef-4 KL blowup
    of the "word" variant cannot recur at pilot scales.
    """
    claim_stats_fn: ClaimStatsFn
    penalty_coef: float
    income_per_verified_claim: float = 10.0
    task_reward_fn: TaskRewardFn | None = None

    def reward_for(self, response: str, context: str) -> float:
        n_claims, n_verified = self.claim_stats_fn(response, context)
        if n_verified > n_claims:
            raise ValueError("claim_stats_fn returned n_verified > n_claims")
        task = (sum(self.task_reward_fn(response, context))
                if self.task_reward_fn is not None else 0.0)
        n_unverified = n_claims - n_verified
        return (task + self.income_per_verified_claim * n_verified
                - self.penalty_coef * n_unverified)


@dataclass
class SoftWalletRewardAdapter:
    """Arm B2 (A.11): C's exact constraint, priced instead of enforced.

    Uses the SAME per-word cost and income streams as the Vital wallet and
    the SAME budget quantity vital_core.net_burn measures
    (NetBurn = sum(cost) - (e_budget + sum(income))), but charges a fixed
    price for violation instead of ν-priced Lagrangian + death:

        reward = sum(task_reward) - penalty_coef * max(NetBurn, 0)

    An episode that stays within budget (as C's median episodes do) is
    penalty-free; overshoot is penalized linearly. This is the tightest
    "same signal, but soft" ablation: removing the hard cliff and the
    adaptive dual from C while changing nothing else. No coefficient can
    reproduce termination's forfeiture dynamics (A.10) — which is the
    comparison the experiment is designed to make.
    """
    cost_fn: CostFn
    oracle_fn: OracleFn
    penalty_coef: float
    e_budget: float = 40.0
    task_reward_fn: TaskRewardFn | None = None

    def reward_for(self, response: str, context: str) -> float:
        costs = list(self.cost_fn(response))
        incomes = list(self.oracle_fn(response, context))
        if len(costs) != len(incomes):
            raise ValueError("cost/income length mismatch in soft-wallet "
                             "adapter")
        task = (sum(self.task_reward_fn(response, context))
                if self.task_reward_fn is not None else 0.0)
        net_burn = sum(costs) - (self.e_budget + sum(incomes))
        return task - self.penalty_coef * max(net_burn, 0.0)


# ---------------------------------------------------------------------------
# Arm A — Vanilla RLHF reference (documented no-op)
# ---------------------------------------------------------------------------

def vanilla_rlhf_note() -> str:
    """Arm A uses TRL's standard reward model directly; no Vital logic.

    Kept as an explicit reference so the three-arm design is legible in code:
    Arm A is the floor baseline and does not import anything from vital_core.
    """
    return (
        "Arm A (vanilla RLHF): use a standard TRL reward model / preference "
        "signal. No Energy Wallet, no verification income, no termination. "
        "This adapter module is not involved."
    )


# ---------------------------------------------------------------------------
# Stage 3 integration sketch (kept as documentation, not executed here)
# ---------------------------------------------------------------------------

_INTEGRATION_SKETCH = r"""
Stage 3 wiring (pseudocode — requires torch + trl + transformers):

    from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
    from transformers import AutoTokenizer
    from vital_core import EnergyConfig
    from trl_adapter import VitalRewardAdapter

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")
    model = AutoModelForCausalLMWithValueHead.from_pretrained("EleutherAI/pythia-410m")

    def cost_fn(resp):        # per-token unit cost proxy
        return [1.0] * len(tok(resp).input_ids)

    def oracle_fn(resp, ctx): # Stage 2 entailment oracle behind this interface
        return entailment_income(resp, ctx, tok)   # aligned per-token list

    adapter = VitalRewardAdapter(
        config=EnergyConfig(e_budget=..., death_penalty=...),
        cost_fn=cost_fn, oracle_fn=oracle_fn,
        per_token=False,
    )

    ppo = PPOTrainer(PPOConfig(...), model, ref_model, tok)
    for batch in loader:
        responses = ppo.generate(batch["input_ids"], ...)
        texts = [tok.decode(r) for r in responses]
        rewards = [adapter.reward_for(t, c) for t, c in zip(texts, batch["context"])]
        ppo.step(batch["input_ids"], responses, rewards)
        adapter.update_nu()     # dual ascent, once per batch
"""
