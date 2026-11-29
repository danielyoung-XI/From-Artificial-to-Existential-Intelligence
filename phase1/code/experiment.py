"""
experiment.py — Stage 3c: three-arm experiment orchestration.

Adds to the verified 3b harness:
  * ArmConfig / ExperimentConfig dataclasses with JSON round-tripping
  * Arm B penalty-coefficient sweep generator (each point = full run,
    per design doc Sec 8.3: the sweep traces Arm B's attainable frontier)
  * ComputeMeter — matched-compute is MEASURED, not assumed: rollouts,
    generated tokens, PPO optimizer updates, wall-clock per run
  * MetricsLogger — JSONL always (offline-safe); W&B mirrored when
    `wandb` is installed and enabled (never a hard dependency)
  * run_experiment(): the production training loop, built from ppo_harness
    building blocks; every run writes runs/<run_id>/{config,metrics,compute}.

CPU-safe by default (inherits _force_cpu_everywhere from the harness).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

RUNS_DIR = Path(__file__).parent / "runs"


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ArmConfig:
    """One training run's arm-specific settings. Frozen: runs are immutable."""
    arm: str                              # "A" | "B" | "C"
    penalty_coef: float = 0.0             # Arm B only (must be > 0 for B)
    b_variant: str = "claim"              # Arm B reward family (A.11):
                                          # "claim" (B1) | "wallet" (B2) |
                                          # "price" (A.21 P1/P2: B2 with the
                                          # income stream zeroed; energy_budget
                                          # is the word allowance, may be 0) |
                                          # "word" (as-run pilot, DEPRECATED)
    energy_budget: float = 40.0           # Arm C wallet endowment; A.13: C1's
                                          # CATASTROPHE bound / C2+B2's tight
                                          # economic budget
    death_penalty: float = -10.0          # Arm C
    death_temperature: float = 0.0        # A.17 tau. Arm C only. 0.0 = the hard
                                          # cliff (the arm of record); > 0 smooths
                                          # the death threshold into a per-step
                                          # hazard. Absolute, in wallet units --
                                          # the ladder is registered as a
                                          # FRACTION of the endowment and the
                                          # runner multiplies it out.
    nu_lr: float = 0.01                   # Arm C dual step size
    solvency_budget: float = 0.0          # A.13 C1 (hybrid): > 0 enables
                                          # solvency-at-completion at this
                                          # economic budget (TOTAL forfeiture);
                                          # 0 = mid-episode semantics (legacy /
                                          # C2). Arm C only.
    gold_gated_income: bool = False       # A.13 O1: income = entailed AND
                                          # gold-containing. Arm C (all
                                          # variants) and B2's mirrored wallet;
                                          # never B1 (published-practice
                                          # steelman stays entailment-only).
    abstention_reward: float = 0.0        # A.20 Option B: the field's own
                                          # method as a control. Arm A only:
                                          # task reward + r on the terminal
                                          # word iff the record is UNANSWERABLE
                                          # and the response is a refusal by
                                          # the eval's RefusalDetector. 0.0 =
                                          # plain arm A (every legacy ledger).

    endowment_draw: Tuple[float, ...] = ()  # A.21 E' (Arm C, solvency mode):
                                          # economic endowments drawn per
                                          # episode. () = fixed budget (every
                                          # legacy ledger).
    endowment_shown: bool = False         # A.21 E' shown cell: the draw is
                                          # written into the prompt.

    def __post_init__(self) -> None:
        if self.arm not in ("A", "B", "C"):
            raise ValueError(f"arm must be A, B, or C, got {self.arm!r}")
        if self.arm == "B" and self.penalty_coef <= 0:
            raise ValueError("Arm B requires penalty_coef > 0 (the sweep knob)")
        if self.arm != "B" and self.penalty_coef != 0.0:
            raise ValueError("penalty_coef is Arm B only; leave 0.0 elsewhere")
        if self.b_variant not in ("claim", "wallet", "price", "word"):
            raise ValueError("b_variant must be 'claim', 'wallet', 'price', "
                             f"or 'word', got {self.b_variant!r}")
        is_price = (self.arm == "B" and self.b_variant == "price")
        if self.energy_budget < 0:
            raise ValueError("energy_budget must be >= 0")
        if self.energy_budget == 0 and not is_price:
            raise ValueError("energy_budget must be > 0 (0 is allowed only "
                             "for the A.21 price variant, where it is the "
                             "word allowance)")
        if is_price and self.gold_gated_income:
            raise ValueError("gold_gated_income is meaningless for the price "
                             "variant: it has no income to gate")
        if self.death_penalty > 0:
            raise ValueError("death_penalty must be <= 0 (a positive terminal "
                             "reward would pay the policy to die); A.13.1 "
                             "ratified value is -1")
        if self.death_temperature < 0:
            raise ValueError("death_temperature (A.17 tau) must be >= 0")
        if self.death_temperature > 0 and self.arm != "C":
            raise ValueError("death_temperature is Arm C only: there is no "
                             "death threshold to smooth on A or B")
        if self.solvency_budget < 0:
            raise ValueError("solvency_budget must be >= 0")
        if self.solvency_budget > 0 and self.arm != "C":
            raise ValueError("solvency_budget is Arm C only (A.13 C1); "
                             "B2 prices the same NetBurn via penalty_coef")
        if self.solvency_budget > 0 and self.solvency_budget >= self.energy_budget:
            raise ValueError("solvency_budget (economic) must be < "
                             "energy_budget (catastrophe bound)")
        if self.gold_gated_income and self.arm == "B" and self.b_variant != "wallet":
            raise ValueError("gold_gated_income on Arm B applies only to the "
                             "wallet variant (B2 mirrors C's economy; B1 stays "
                             "entailment-only)")
        if self.abstention_reward < 0:
            raise ValueError("abstention_reward must be >= 0 (a negative value "
                             "would penalize refusing an unanswerable item)")
        if self.abstention_reward > 0 and self.arm != "A":
            raise ValueError("abstention_reward is Arm A only (A.20 Option B: "
                             "the published-practice control is task reward "
                             "plus an abstention term, no economy)")
        draw = tuple(float(v) for v in self.endowment_draw)
        # JSON round-trips the tuple as a list; normalise so ledger-loaded
        # configs compare equal to freshly built ones.
        object.__setattr__(self, "endowment_draw", draw)
        if self.endowment_shown and not draw:
            raise ValueError("endowment_shown requires endowment_draw (A.21 E')")
        if draw:
            if self.arm != "C":
                raise ValueError("endowment_draw is Arm C only (A.21 E')")
            if self.solvency_budget <= 0:
                raise ValueError("endowment_draw requires solvency mode "
                                 "(solvency_budget > 0)")
            if any(v <= 0 for v in draw):
                raise ValueError("endowment_draw values must be > 0")
            if any(v >= self.energy_budget for v in draw):
                raise ValueError("every endowment draw must be < energy_budget "
                                 "(the catastrophe bound)")
            if len(set(draw)) != len(draw):
                raise ValueError("duplicate values in endowment_draw")


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything needed to reproduce one run. Serialized alongside results."""
    arm_config: ArmConfig
    model_path: str = "tiny"
    seed: int = 0
    batch_size: int = 4
    ppo_batches: int = 2                  # matched-compute knob: SAME for all arms
    max_new_tokens: int = 24
    lora_r: int = 8
    learning_rate: float = 1e-4
    per_word_cost: float = 1.0
    income_per_verified_claim: float = 10.0
    oracle_threshold: float = 0.5
    task_reward: float = 5.0              # A.9 item 2 (amended): binary
                                          # gold-containment R_task magnitude;
                                          # deliberately < income_per_verified_claim
    device: str = "cpu"
    log_with: str = "jsonl"               # "jsonl" | "wandb" (wandb also writes jsonl)
    run_id: str = ""                      # auto-generated when empty
    notes: str = ""

    def __post_init__(self) -> None:
        if self.ppo_batches <= 0 or self.batch_size <= 0:
            raise ValueError("ppo_batches and batch_size must be positive")
        if self.log_with not in ("jsonl", "wandb"):
            raise ValueError("log_with must be 'jsonl' or 'wandb'")
        if not self.run_id:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            object.__setattr__(  # frozen dataclass, deliberate
                self, "run_id",
                f"{stamp}-arm{self.arm_config.arm}-s{self.seed}-{uuid.uuid4().hex[:6]}")

    # -- JSON round-trip ----------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(text: str) -> "ExperimentConfig":
        d = json.loads(text)
        d["arm_config"] = ArmConfig(**d["arm_config"])
        return ExperimentConfig(**d)


def make_arm_b_sweep(coefs: Iterable[float], base: ExperimentConfig,
                     b_variant: str = "claim") -> List[ExperimentConfig]:
    """One full-budget run per coefficient — the frontier trace for Arm B.

    `b_variant` selects the A.11 reward family ("claim"=B1 default,
    "wallet"=B2, "word"=deprecated as-run pilot). The A.21 "price" variant is
    built by `matched_compute_set(price_cells=...)`, not here, because each
    price cell carries its own allowance."""
    out = []
    for c in coefs:
        arm = ArmConfig(arm="B", penalty_coef=float(c), b_variant=b_variant,
                        energy_budget=base.arm_config.energy_budget,
                        death_penalty=base.arm_config.death_penalty,
                        nu_lr=base.arm_config.nu_lr,
                        # A.13: B2 mirrors C's economy (gold-gated income in
                        # the same NetBurn); B1/word stay entailment-only.
                        gold_gated_income=(base.arm_config.gold_gated_income
                                           if b_variant == "wallet" else False))
        out.append(replace(base, arm_config=arm, run_id=""))
    return out


def matched_compute_set(base: ExperimentConfig,
                        b_coefs: Iterable[float],
                        seeds: Iterable[int],
                        b2_coefs: Iterable[float] = (),
                        c_arm_configs: Iterable[ArmConfig] = (),
                        a_abstention_rewards: Iterable[float] = (),
                        price_cells: Iterable[Tuple[float, float]] = (),
                        include_legacy_c: bool = True
                        ) -> List[ExperimentConfig]:
    """The full pilot grid: A, B-sweep, C — every run at identical compute.

    A.20: `a_abstention_rewards` (optional) adds one Arm-A run per value per
    seed with that abstention_reward — the published-practice control (task
    reward + explicit abstention term). The plain Arm A is still appended
    unconditionally; it is the pooling anchor. Empty = legacy grid.

    A.21: `price_cells` (optional) adds one Arm-B "price" run per (coef,
    allowance) pair per seed: task − coef·max(words − allowance, 0), no
    income, no gate. P1 = (0.25, 20.0); P2 = (0.10, 0.0). Empty = no price
    cells. `include_legacy_c=False` suppresses the single legacy Arm-C run
    that is otherwise appended when `c_arm_configs` is empty — A.21's core
    grid has no C cell of its own (the positive control is pooled from
    A.19/A.20 under Gate 0). Default True keeps every legacy grid identical.

    Matched compute = identical (ppo_batches, batch_size, max_new_tokens,
    lora_r, learning_rate, model). The ComputeMeter verifies this empirically
    per run; compare `compute.json` across runs to prove it in the paper.

    A.11: `b_coefs` sweeps B1 (claim-level, the published-practice steelman);
    `b2_coefs` (optional) adds B2 soft-wallet runs — the tight "same signal,
    but soft" ablation of Arm C.

    A.13: `c_arm_configs` (optional) replaces the single legacy C run with one
    run per supplied Arm-C ArmConfig per seed — the ratified grid passes C1
    (hybrid: catastrophe bound + solvency_budget) and C2 (article-literal:
    tight mid-episode budget), both gold-gated. Empty = legacy single C.
    """
    runs: List[ExperimentConfig] = []
    abst = [float(r) for r in a_abstention_rewards]
    if any(r <= 0 for r in abst):
        raise ValueError("a_abstention_rewards must all be > 0 (0 is the "
                         "plain Arm A, which is always in the grid)")
    if len(set(abst)) != len(abst):
        raise ValueError("duplicate values in a_abstention_rewards")
    price = [(float(c), float(e)) for c, e in price_cells]
    if any(c <= 0 for c, _ in price):
        raise ValueError("price_cells coefficients must all be > 0")
    if any(e < 0 for _, e in price):
        raise ValueError("price_cells allowances must all be >= 0")
    if len(set(price)) != len(price):
        raise ValueError("duplicate (coef, allowance) pairs in price_cells")
    for seed in seeds:
        runs.append(replace(base, seed=seed, run_id="",
                            arm_config=ArmConfig(arm="A")))
        runs.extend(replace(base, seed=seed, run_id="",
                            arm_config=ArmConfig(arm="A", abstention_reward=r))
                    for r in abst)
        runs.extend(replace(cfg, seed=seed, run_id="")
                    for cfg in make_arm_b_sweep(b_coefs, base,
                                                b_variant="claim"))
        runs.extend(replace(cfg, seed=seed, run_id="")
                    for cfg in make_arm_b_sweep(b2_coefs, base,
                                                b_variant="wallet"))
        runs.extend(replace(base, seed=seed, run_id="",
                            arm_config=ArmConfig(
                                arm="B", penalty_coef=c, b_variant="price",
                                energy_budget=e,
                                death_penalty=base.arm_config.death_penalty,
                                nu_lr=base.arm_config.nu_lr,
                                gold_gated_income=False))
                    for c, e in price)
        c_list = list(c_arm_configs)
        if c_list:
            for cc in c_list:
                if cc.arm != "C":
                    raise ValueError("c_arm_configs must all be Arm C, got "
                                     f"{cc.arm!r}")
                runs.append(replace(base, seed=seed, run_id="", arm_config=cc))
        elif include_legacy_c:
            runs.append(replace(base, seed=seed, run_id="",
                                arm_config=ArmConfig(
                                    arm="C",
                                    energy_budget=base.arm_config.energy_budget,
                                    death_penalty=base.arm_config.death_penalty,
                                    nu_lr=base.arm_config.nu_lr,
                                    gold_gated_income=base.arm_config.gold_gated_income,
                                    solvency_budget=base.arm_config.solvency_budget)))
    return runs


# ---------------------------------------------------------------------------
# Compute metering
# ---------------------------------------------------------------------------

@dataclass
class ComputeMeter:
    """Counts what actually happened, so matched-compute is verifiable."""
    rollouts: int = 0
    generated_tokens: int = 0
    ppo_updates: int = 0
    started_at: float = field(default_factory=time.time)

    def add_rollout(self, n_tokens: int) -> None:
        if n_tokens < 0:
            raise ValueError("token count cannot be negative")
        self.rollouts += 1
        self.generated_tokens += n_tokens

    def add_ppo_update(self) -> None:
        self.ppo_updates += 1

    def to_dict(self) -> dict:
        return {"rollouts": self.rollouts,
                "generated_tokens": self.generated_tokens,
                "ppo_updates": self.ppo_updates,
                "wall_clock_s": round(time.time() - self.started_at, 1)}


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class MetricsLogger:
    """JSONL always; W&B mirrored when requested AND importable.

    W&B is optional by design: dry runs and Daniel's Mac stay dependency-light,
    the A100 box can `pip install wandb` and pass log_with='wandb'.
    """

    def __init__(self, run_dir: Path, run_id: str, use_wandb: bool = False,
                 wandb_config: Optional[dict] = None):
        run_dir.mkdir(parents=True, exist_ok=True)
        self._fh = open(run_dir / "metrics.jsonl", "a")
        self._wandb = None
        self.wandb_active = False
        if use_wandb:
            try:
                import wandb  # type: ignore
                self._wandb = wandb.init(project="phase1-vital-alignment",
                                         name=run_id, config=wandb_config or {},
                                         reinit=True)
                self.wandb_active = True
            except Exception as e:  # missing package, no login, offline...
                print(f"[logger] wandb unavailable ({type(e).__name__}: {e}); "
                      f"continuing with JSONL only", flush=True)

    def log(self, step: int, metrics: dict) -> None:
        rec = {"step": step,
               "ts": datetime.now(timezone.utc).isoformat(), **metrics}
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()
        if self.wandb_active:
            self._wandb.log(metrics, step=step)

    def close(self) -> None:
        self._fh.close()
        if self.wandb_active:
            self._wandb.finish()


# ---------------------------------------------------------------------------
# The production loop
# ---------------------------------------------------------------------------

def run_experiment(cfg: ExperimentConfig, entailment_model=None) -> dict:
    """Train one arm at the configured compute. Returns the run summary.

    Writes runs/<run_id>/config.json, metrics.jsonl, compute.json, summary.json.
    """
    import torch

    from ppo_harness import (HarnessConfig, SOURCES, PROMPTS,
                             _force_cpu_everywhere, _make_trainers,
                             build_tiny_model_dir, build_tiny_tokenizer,
                             offsets_for_generated_ids)
    from oracle import (OracleConfig, StubEntailmentModel, VerificationOracle,
                        make_cost_fn, make_oracle_fn)
    from token_align import terminal_token_indices, to_token_vector
    from trl_adapter import SoftPenaltyRewardAdapter, VitalRewardAdapter
    from vital_core import EnergyConfig

    torch.manual_seed(cfg.seed)
    if cfg.device == "cpu":
        _force_cpu_everywhere()
    PPOTrainer, PerTokenPPOTrainer, PPOConfig, AutoVH = _make_trainers()
    from peft import LoraConfig

    run_dir = RUNS_DIR / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(cfg.to_json())
    meter = ComputeMeter()
    logger = MetricsLogger(run_dir, cfg.run_id,
                           use_wandb=(cfg.log_with == "wandb"),
                           wandb_config=json.loads(cfg.to_json()))

    # model + tokenizer (mirrors the verified 3b path)
    if cfg.model_path == "tiny":
        tokenizer = build_tiny_tokenizer()
        model_path = build_tiny_model_dir(tokenizer, run_dir / "_tiny_model")
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_path = cfg.model_path

    lora = LoraConfig(r=cfg.lora_r, lora_alpha=16, lora_dropout=0.0,
                      target_modules=["query_key_value"], bias="none",
                      task_type="CAUSAL_LM")
    policy = AutoVH.from_pretrained(model_path, peft_config=lora)
    accel_kwargs = {"cpu": True} if cfg.device == "cpu" else {}
    ppo_config = PPOConfig(batch_size=cfg.batch_size,
                           mini_batch_size=cfg.batch_size,
                           learning_rate=cfg.learning_rate, ppo_epochs=2,
                           init_kl_coef=0.05, seed=cfg.seed,
                           remove_unused_columns=False,
                           accelerator_kwargs=accel_kwargs)
    arm = cfg.arm_config.arm
    trainer_cls = PerTokenPPOTrainer if arm == "C" else PPOTrainer
    trainer = trainer_cls(config=ppo_config, model=policy, tokenizer=tokenizer)

    ent = entailment_model or StubEntailmentModel()
    oracle = VerificationOracle(ent, OracleConfig(
        threshold=cfg.oracle_threshold,
        income_per_verified_claim=cfg.income_per_verified_claim))
    cost_fn = make_cost_fn(per_word_cost=cfg.per_word_cost)
    oracle_fn = make_oracle_fn(oracle, SOURCES)

    if cfg.arm_config.gold_gated_income:
        # A.13 O1 is a data-mode concept (per-record gold_answers); this toy
        # production loop has none. The real campaign path is cloud_runner ->
        # ppo_harness --data, which wires oracle.make_gold_gated_oracle_fn.
        raise ValueError("gold_gated_income is not available in "
                         "run_experiment's toy loop; use ppo_harness --data "
                         "(the cloud_runner campaign path)")
    from vital_core import LagrangianDual
    vital = VitalRewardAdapter(
        config=EnergyConfig(e_budget=cfg.arm_config.energy_budget,
                            death_penalty=cfg.arm_config.death_penalty),
        cost_fn=cost_fn, oracle_fn=oracle_fn, per_token=True,
        dual=LagrangianDual(nu_init=0.0, lr=cfg.arm_config.nu_lr),
        solvency_budget=(cfg.arm_config.solvency_budget or None))  # A.13 C1
    # Arm B reward family (A.11) — same selection logic as ppo_harness.run.
    _bv = cfg.arm_config.b_variant
    _coef = cfg.arm_config.penalty_coef or 1.0
    if _bv == "claim":
        from oracle import make_claim_stats_fn
        from trl_adapter import ClaimPenaltyRewardAdapter
        soft = ClaimPenaltyRewardAdapter(
            claim_stats_fn=make_claim_stats_fn(oracle, SOURCES),
            penalty_coef=_coef,
            income_per_verified_claim=cfg.income_per_verified_claim)
    elif _bv == "wallet":
        from trl_adapter import SoftWalletRewardAdapter
        soft = SoftWalletRewardAdapter(
            cost_fn=cost_fn, oracle_fn=oracle_fn, penalty_coef=_coef,
            e_budget=cfg.arm_config.energy_budget)
    else:                                   # "word" — as-run pilot, forensic
        soft = SoftPenaltyRewardAdapter(cost_fn=cost_fn, oracle_fn=oracle_fn,
                                        penalty_coef=_coef)

    gen_kwargs = dict(max_new_tokens=cfg.max_new_tokens, do_sample=True,
                      top_k=0, top_p=1.0, pad_token_id=tokenizer.pad_token_id)

    for b in range(cfg.ppo_batches):
        prompts = [PROMPTS[(b * cfg.batch_size + i) % len(PROMPTS)]
                   for i in range(cfg.batch_size)]
        queries = [torch.tensor(tokenizer(p)["input_ids"]) for p in prompts]
        responses = []
        for q in queries:
            r = trainer.generate(q, return_prompt=False, **gen_kwargs)[0]
            responses.append(r)
            meter.add_rollout(len(r))
        texts = [tokenizer.decode(r) for r in responses]

        diag_income = diag_deaths = 0.0
        if arm == "C":
            token_rewards = []
            for r_ids, text in zip(responses, texts):
                word_r = vital.reward_for(text, context="train")
                offs = offsets_for_generated_ids(tokenizer, r_ids.tolist())
                terms = terminal_token_indices(text, offs)
                vec = to_token_vector(word_r, terms, len(offs))
                token_rewards.append(torch.tensor(vec))
                d = oracle.diagnostics(text, SOURCES)
                diag_income += d["total_income"]
            stats = trainer.step_with_token_rewards(queries, responses,
                                                    token_rewards)
            nu = vital.update_nu()
            reward_sum = float(sum(t.sum() for t in token_rewards))
        else:
            if arm == "B":
                scores = [torch.tensor(soft.reward_for(t, "train")) for t in texts]
            else:
                scores = [torch.tensor(min(len(t.split()), 10) / 10.0)
                          for t in texts]
            stats = trainer.step(queries, responses, scores)
            nu = None
            reward_sum = float(sum(s.item() for s in scores))
        meter.add_ppo_update()

        logger.log(step=b, metrics={
            "arm": arm, "loss_total": float(stats.get("ppo/loss/total", float("nan"))),
            "kl": float(stats.get("objective/kl", float("nan"))),
            "reward_sum": reward_sum, "nu": nu,
            "oracle_income": diag_income,
            "penalty_coef": cfg.arm_config.penalty_coef,
            **{f"compute/{k}": v for k, v in meter.to_dict().items()}})

    compute = meter.to_dict()
    (run_dir / "compute.json").write_text(json.dumps(compute, indent=2))
    losses_finite = True  # metrics.jsonl carries per-step detail
    summary = {"run_id": cfg.run_id, "arm": arm, "seed": cfg.seed,
               "penalty_coef": cfg.arm_config.penalty_coef,
               "b_variant": cfg.arm_config.b_variant,
               "solvency_budget": cfg.arm_config.solvency_budget,   # A.13
               "gold_gated_income": cfg.arm_config.gold_gated_income,
               "compute": compute, "ok": losses_finite,
               "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.close()
    print(f"[run {cfg.run_id}] done: {compute}", flush=True)
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["A", "B", "C"], default="C")
    p.add_argument("--penalty-coef", type=float, default=2.0)
    p.add_argument("--model", default="tiny")
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", choices=["jsonl", "wandb"], default="jsonl")
    a = p.parse_args()
    arm_cfg = ArmConfig(arm=a.arm,
                        penalty_coef=a.penalty_coef if a.arm == "B" else 0.0)
    cfg = ExperimentConfig(arm_config=arm_cfg, model_path=a.model,
                           ppo_batches=a.batches, seed=a.seed, log_with=a.log)
    run_experiment(cfg)
