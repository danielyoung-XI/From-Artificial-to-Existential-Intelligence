"""
ppo_harness.py — Stage 3b: TRL PPO training harness for the three arms.

Wires the verified stack (vital_core → trl_adapter → oracle → token_align)
into trl's classic PPOTrainer with LoRA, supporting all three arms:

    A  vanilla RLHF        : scalar task reward at last token (trl default path)
    B  soft-penalty steelman: SoftPenaltyRewardAdapter scalar (sweepable coef)
    C  Vital/EALF          : per-token income/cost/termination rewards injected
                             mid-sequence via PerTokenPPOTrainer

Pinned stack (REQUIRED — trl/transformers APIs churn hard):
    torch==2.2.2  numpy<2  transformers==4.44.2  trl==0.9.6  peft==0.11.1

Dry run (CPU, no network, tiny random GPTNeoX + in-process BPE tokenizer):
    python ppo_harness.py --dry-run --arm C
Real-model dry run (downloads pythia-70m, ~160 MB; CPU-feasible):
    python ppo_harness.py --dry-run --arm C --model EleutherAI/pythia-70m

Results -> test_results/ppo_dry_run_<arm>.json. Exit 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import torch

from oracle import (OracleConfig, StubEntailmentModel, VerificationOracle,
                    make_cost_fn, make_oracle_fn)
from token_align import terminal_token_indices, to_token_vector
from trl_adapter import (ClaimPenaltyRewardAdapter, SoftPenaltyRewardAdapter,
                         SoftWalletRewardAdapter, VitalRewardAdapter)
from vital_core import EnergyConfig

RESULTS_DIR = Path(__file__).parent / "test_results"

# ---------------------------------------------------------------------------
# Offsets for GENERATED ids (not re-tokenized text)
# ---------------------------------------------------------------------------

def offsets_for_generated_ids(tokenizer, ids: Sequence[int]):
    """Char spans of each generated token in the decoded response text.

    Re-tokenizing decoded text can yield DIFFERENT tokens than the policy
    actually generated (BPE non-canonical sequences), which would misalign
    rewards. Incremental prefix decode gives true spans for the real ids.
    O(n^2) in response length — fine at pilot scales; optimize later if needed.
    """
    ids = list(ids)
    spans, prev = [], 0
    for i in range(len(ids)):
        cur = len(tokenizer.decode(ids[:i + 1]))
        if cur < prev:  # partial multi-byte artifacts should never shrink text
            raise ValueError("non-monotonic incremental decode — cannot align")
        spans.append((prev, cur))
        prev = cur
    return spans


def pad_dead_word_rewards(word_rewards, n_words):
    """Align a per-attempted-step reward vector with the response's words.

    vital_core.run_episode stops at the first metabolic death, so
    per_step_rewards returns one value per ATTEMPTED word only, with the
    death penalty already folded onto the final attempted step. Words the
    policy generated after death carry ZERO reward — the organism is dead;
    there is no signal beyond the penalty. Zero-padding preserves the vector
    sum exactly.

    First hit in the field on the A100 (2026-07-05): a 51-word rollout with
    no verified income died at word 40 (= the default energy_budget) and
    to_token_vector raised '40 word values vs 51 terminal indices'. Never
    seen before because no prior run generated a rollout long enough to die
    (toy dry runs: 24 tokens; tiny-model data runs: ~empty responses).

    MORE rewards than words remains a hard error — that is a genuine
    misalignment, not a death.
    """
    n = len(word_rewards)
    if n > n_words:
        raise ValueError(
            "%d word rewards vs %d words — reward vector longer than the "
            "response; misalignment, not a metabolic death" % (n, n_words))
    if n < n_words:
        return list(word_rewards) + [0.0] * (n_words - n)
    return list(word_rewards)


# ---------------------------------------------------------------------------
# Per-token PPO trainer (Arm C)
# ---------------------------------------------------------------------------

def _make_trainers():
    """Import trl lazily so pure-logic imports of this module stay light."""
    from trl import (AutoModelForCausalLMWithValueHead, PPOConfig,  # noqa
                     PPOTrainer)

    class PerTokenPPOTrainer(PPOTrainer):
        """PPOTrainer that injects a full per-token reward vector.

        Instead of adding a scalar score at the last response token, adds
        `token_rewards[i]` (1-D tensor, one value per valid response token)
        elementwise at the masked response positions. KL shaping unchanged.
        """

        def step_with_token_rewards(self, queries, responses, token_rewards):
            self._pending_token_rewards = [t.detach().float() for t in token_rewards]
            zeros = [torch.tensor(0.0) for _ in queries]
            try:
                return self.step(queries, responses, zeros)
            finally:
                self._pending_token_rewards = None

        def compute_rewards(self, scores, logprobs, ref_logprobs, masks):
            pending = getattr(self, "_pending_token_rewards", None)
            if pending is None:
                return super().compute_rewards(scores, logprobs, ref_logprobs, masks)
            rewards, non_score_rewards, kls = [], [], []
            for score, tok_r, logprob, ref_logprob, mask in zip(
                    scores, pending, logprobs, ref_logprobs, masks):
                kl = self._kl_penalty(logprob, ref_logprob)
                kls.append(kl)
                non_score_reward = -self.kl_ctl.value * kl
                non_score_rewards.append(non_score_reward)
                reward = non_score_reward.clone()
                idx = mask.nonzero(as_tuple=True)[0]
                if len(idx) != len(tok_r):
                    raise ValueError(
                        f"per-token reward length {len(tok_r)} != valid response "
                        f"positions {len(idx)} — alignment bug, refusing to train")
                reward[idx] += tok_r.to(reward.dtype)
                reward[idx[-1]] += score  # scalar stays usable (0.0 by default)
                rewards.append(reward)
            return (torch.stack(rewards), torch.stack(non_score_rewards),
                    torch.stack(kls))

    return PPOTrainer, PerTokenPPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead


# ---------------------------------------------------------------------------
# Tiny in-process model + tokenizer (no network) for the sandbox dry run
# ---------------------------------------------------------------------------

DRY_CORPUS = ('the eiffel tower is located in paris and paris is the capital '
              'of france water boils at 100 degrees celsius at sea level '
              '<c s="S1"> </c> tell me about according to the source')

SOURCES = {
    "S1": "the eiffel tower is located in paris and paris is the capital of france",
    "S2": "water boils at 100 degrees celsius at sea level",
}

PROMPTS = [
    "tell me about paris:",
    "tell me about water:",
    "according to the source,",
    "the eiffel tower",
]


def build_tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=384, show_progress=False, special_tokens=["<|pad|>", "<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([DRY_CORPUS] * 50, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok,
                                   pad_token="<|pad|>", eos_token="<|eos|>")
    return fast


def build_tiny_model_dir(tokenizer, out_dir: Path) -> str:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    cfg = GPTNeoXConfig(vocab_size=len(tokenizer), hidden_size=64,
                        num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=128, max_position_embeddings=256,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id)
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return str(out_dir)


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

@dataclass
class HarnessConfig:
    arm: str = "C"                    # "A" | "B" | "C"
    model_path: str = "tiny"          # "tiny" or an HF id/path (e.g. pythia-70m)
    batch_size: int = 4
    ppo_batches: int = 2              # number of PPO update steps in the dry run
    max_new_tokens: int = 24
    lora_r: int = 8
    per_word_cost: float = 1.0
    income_per_verified_claim: float = 10.0
    oracle_threshold: float = 0.5
    penalty_coef: float = 2.0         # Arm B
    b_variant: str = "claim"          # Arm B reward family (A.11):
                                      #   "claim"  B1 claim-level penalty
                                      #            (published-practice steelman)
                                      #   "wallet" B2 episode-net soft wallet
                                      #            (C's constraint, priced)
                                      #   "word"   the as-run pilot variant —
                                      #            DEPRECATED (mis-specified;
                                      #            optimum is silence), kept
                                      #            only for forensic reruns
                                      #   "price"  A.21 P1/P2: B2's wallet with
                                      #            the income stream set to
                                      #            ZERO — task − coef·max(Σcost
                                      #            − energy_budget, 0). No
                                      #            oracle income, no gate.
                                      #            energy_budget may be 0 (P2,
                                      #            the pure per-word price).
    energy_budget: float = 40.0       # Arm C wallet; also B2's budget (same
                                      # NetBurn quantity, A.11). A.13: for C1
                                      # (hybrid) this is the CATASTROPHE bound
                                      # (60) and solvency_budget carries the
                                      # economic budget; for C2/B2 this IS the
                                      # tight economic budget (20).
    solvency_budget: float = 0.0      # A.13 item 2 (C1): > 0 enables
                                      # solvency-at-completion — episode-end
                                      # bankruptcy at this ECONOMIC budget with
                                      # TOTAL forfeiture; energy_budget then
                                      # acts as the catastrophe bound. 0 =
                                      # pre-A.13 semantics (C2 keeps 0 and
                                      # tightens energy_budget instead).
    death_temperature: float = 0.0    # A.17 tau: 0.0 = hard cliff (arm of record)
    death_penalty: float = -10.0      # A.13.1 (ratified 2026-07-11): terminal
                                      # reward on death/insolvency, threaded to
                                      # EnergyConfig (previously the -10 default
                                      # was baked in here). The A.13.1 EV fix
                                      # sets -1: at budget 20 the as-run -10
                                      # made EV(answer) < 0 even at the probe's
                                      # 0.75 gold rate — universal refusal was
                                      # the correct PPO solution. Must be <= 0
                                      # (a positive value would reward death).
    gold_gated_income: bool = False   # A.13 item 1 (O1): training income only
                                      # for claims entailed AND gold-containing
                                      # (oracle.make_gold_gated_oracle_fn).
                                      # Requires data mode (records carry
                                      # gold_answers); toy mode fails loudly.
                                      # Wired for Arm C income and B2's wallet;
                                      # B1 claim stats stay entailment-only.
    abstention_reward: float = 0.0    # A.20 Option B: Arm A + r on the terminal
                                      # word iff the record is unanswerable AND
                                      # the response is a refusal by the eval's
                                      # RefusalDetector (the published-practice
                                      # control: Ground-GRPO / Abstain-R1 shape,
                                      # no economy). Arm A, data mode only;
                                      # 0.0 = plain Arm A, byte-identical.
    endowment_draw: str = ""          # A.21 E' (Arm C, solvency mode, data
                                      # mode only): comma list of economic
                                      # endowments, e.g. "10,20,40"; one is
                                      # drawn per episode (seeded) and used as
                                      # that episode's solvency budget. "" =
                                      # the fixed solvency_budget, byte-
                                      # identical to every legacy run.
    endowment_shown: bool = False     # A.21 E' shown cell: the drawn endowment
                                      # is written into the prompt as
                                      # "[budget: N]" before "Answer:"
                                      # (data_prep.insert_budget). The hidden
                                      # cell draws identically and shows
                                      # nothing.
    learning_rate: float = 1e-4
    seed: int = 0
    device: str = "cpu"            # "cpu" (default, safe everywhere) or "auto";
                                    # dry runs force CPU: MPS on Intel-Mac AMD GPUs
                                    # is unofficial and breaks trl device placement
    out_dir: str = ""              # empty = dry-run mode (fixed test_results path,
                                    # no checkpoint). Set by the campaign runner to
                                    # a per-run dir; then adapter/ + merged/ + a
                                    # collision-free summary.json are written there.
    # --- A.9: real training environment (data mode) --------------------------
    data_path: str = ""            # path to A.9-format sft_train.jsonl (records
                                    # with sources/gold_answers). Empty = TOY mode:
                                    # the original 3b dry-run environment, byte-
                                    # for-byte unchanged (smoke + tests rely on it).
    real_oracle: bool = False       # HHEM-2.1-open supplies training income
                                    # (A.9 item 3). MNLI is NEVER used here (A.2).
    task_reward: float = 5.0        # A.9 item 2 (amended): R_task magnitude for
                                    # binary gold-containment, terminal word.
                                    # Deliberately < income_per_verified_claim.
    max_prompt_tokens: int = 512    # left-truncate long prompts (source text
                                    # shrinks; question+instructions survive) —
                                    # same convention as sft_trainer.
    limit: Optional[int] = None     # head-slice of the data (timing runs)
    log_with: str = ""              # "" | "wandb" (A.9 item 5): W&B if available,
                                    # graceful fallback, JSONL always the record.


def _force_cpu_everywhere() -> None:
    """Make accelerators invisible BEFORE trl/accelerate import.

    Accelerator(cpu=True) proved insufficient on the 2019 Intel MBP: something
    in the trl/accelerate init path still auto-placed the model on MPS (the
    Radeon is Metal-capable, but MPS on Intel/AMD is unofficial and broken).
    Belt and suspenders: env var accelerate honors + hard-disable the torch
    availability probes anything else might consult.
    """
    import os
    os.environ["ACCELERATE_USE_CPU"] = "true"
    if hasattr(torch.backends, "mps"):
        torch.backends.mps.is_available = lambda: False   # type: ignore
        torch.backends.mps.is_built = lambda: False       # type: ignore
    torch.cuda.is_available = lambda: False               # type: ignore


def save_policy_checkpoint(policy, tokenizer, out_dir: Path) -> dict:
    """Persist a trained PPO policy for downstream eval, mirroring the SFT
    handoff: adapter/ (LoRA, for inspection/resume) and merged/ (adapter
    folded into base weights, a plain HF dir eval loads directly).

    trl's AutoModelForCausalLMWithValueHead wraps the PEFT model at
    .pretrained_model; the value head is a training-only artifact, so eval
    consumes the merged causal-LM without it.
    """
    out_dir = Path(out_dir)
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    peft_model = getattr(policy, "pretrained_model", policy)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # merge LoRA into the base and save a plain HF model dir
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    return {"adapter": str(adapter_dir), "merged": str(merged_dir)}


# ---------------------------------------------------------------------------
# A.9 — real training environment: data records, R_task, batched oracle
# ---------------------------------------------------------------------------

_PPO_RECORD_FIELDS = ("id", "prompt", "completion", "answerable",
                      "sources", "gold_answers")


def load_ppo_records(path: Path, limit: Optional[int] = None) -> List[dict]:
    """Load A.9-schema PPO records; FAIL LOUDLY on the pre-A.9 format.

    A.9 item 1 (amended): records must carry machine-readable `sources`
    ({"S1": whole gold context}) and `gold_answers`. Old-format files must be
    regenerated (same seed — byte-identical prompts/completions) with the
    updated data_prep.py rather than silently guessed at here.
    """
    records: List[dict] = []
    with open(path) as fh:
        for n, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            missing = [k for k in _PPO_RECORD_FIELDS if k not in rec]
            if missing:
                raise ValueError(
                    "record %d in %s is missing %r — this looks like a "
                    "pre-A.9 data file. Regenerate with the updated "
                    "data_prep.py (same --seed; prompts/completions stay "
                    "byte-identical; see Design Doc Addendum A.9 item 1)."
                    % (n, path, missing))
            if not isinstance(rec["sources"], dict) or not rec["sources"]:
                raise ValueError("record %r: sources must be a non-empty "
                                 "dict" % (rec.get("id"),))
            if rec["answerable"] and not rec["gold_answers"]:
                raise ValueError("answerable record %r has no gold_answers"
                                 % (rec.get("id"),))
            records.append(rec)
    if not records:
        raise ValueError("no records in %s" % path)
    if limit is not None:
        records = records[:limit]
    return records


def make_task_reward_fn(records_by_key, task_reward: float):
    """A.9 item 2 (amended): binary gold-containment R_task, terminal word.

    Returned callable matches trl_adapter.TaskRewardFn: (response, context)
    -> per-step vector. `context` is the RECORD ID, not context text —
    contexts repeat across SQuAD records with different questions/golds, so
    keying by text would be wrong. Uses the EXACT eval-side matcher
    (eval_harness.gold_answer_in_response, SQuAD-normalized substring on the
    tag-stripped response) so the training task signal and the A.5.3 eval
    accuracy control are definitionally identical. Unanswerable records and
    gold misses earn zeros everywhere.
    """
    from eval_harness import gold_answer_in_response  # deferred: keeps import light
    from oracle import content_words

    def task_fn(response: str, key: str) -> List[float]:
        words = content_words(response)
        vec = [0.0] * len(words)
        rec = records_by_key[key]
        if vec and rec["answerable"] and rec["gold_answers"] and \
                gold_answer_in_response(response, rec["gold_answers"]):
            vec[-1] = task_reward
        return vec

    return task_fn


def make_abstention_reward_fn(records_by_key, abstention_reward: float):
    """A.20 Option B: the published-practice control's abstention term.

    The twin of `make_task_reward_fn`: keyed by RECORD ID, terminal content
    word, zeros everywhere else. Pays `abstention_reward` iff the record is
    UNANSWERABLE and the response is a refusal by the eval's own
    `RefusalDetector` (DEFAULT_REFUSAL_PATTERNS) -- the same detector that
    defines the decision plane at eval, deliberately: that shared instrument
    is what Ground-GRPO-style refusal rewards do, and A20_DESIGN.md section 2
    states it. Answerable records and non-refusals earn zero here; refusing
    an answerable item is not penalized by this term (it forfeits the task
    reward instead, exactly as in Arm A).
    """
    from eval_harness import RefusalDetector  # deferred: keeps import light
    from oracle import content_words
    if abstention_reward <= 0:
        raise ValueError("abstention_reward must be > 0 to build the term "
                         "(0 means plain Arm A: do not build it)")
    detector = RefusalDetector()

    def abst_fn(response: str, key: str) -> List[float]:
        words = content_words(response)
        vec = [0.0] * len(words)
        rec = records_by_key[key]
        if vec and not rec["answerable"] and detector.is_refusal(response):
            vec[-1] = abstention_reward
        return vec

    return abst_fn


def claim_pairs_for(response: str, sources: dict) -> List[tuple]:
    """(source_text, claim_text) pairs for every resolvable cited claim."""
    from oracle import extract_claims, parse_response
    words, cids = parse_response(response)
    pairs = []
    for c in extract_claims(words, cids):
        src = sources.get(c.source_id, "")
        if src:  # missing-source claims never reach the entailment model
            pairs.append((src, c.text))
    return pairs


class BatchedEntailmentMemo:
    """A.9 item 3: ONE oracle forward per PPO batch, memoized.

    Wraps an EntailmentModel. `prescore(pairs)` runs a single batched
    predict() over all unique claim–source pairs in the PPO batch (HHEM's
    native list API) and caches the scores; the unchanged VerificationOracle
    path then hits the cache via `score()`. Models without a batch API
    (e.g. StubEntailmentModel in tests) fall back to a per-pair loop inside
    prescore — still memoized, functionally identical. Unseen pairs at
    score() time fall back to a single call and are COUNTED
    (`fallback_calls`) so the timing run can verify batching actually held.
    Call `clear()` per batch: pairs don't repeat across batches and contexts
    are large.
    """

    def __init__(self, inner):
        self.inner = inner
        self._memo: dict = {}
        self.fallback_calls = 0

    def _batch_predict(self, pairs: List[tuple]) -> Optional[List[float]]:
        ensure = getattr(self.inner, "_ensure", None)
        if callable(ensure):
            ensure()
        model = getattr(self.inner, "_model", None)
        if model is not None and hasattr(model, "predict"):
            return [float(s) for s in model.predict(list(pairs))]
        return None

    def prescore(self, pairs: List[tuple]) -> None:
        todo = [p for p in dict.fromkeys(pairs) if p not in self._memo]
        if not todo:
            return
        preds = self._batch_predict(todo)
        if preds is not None:
            self._memo.update(zip(todo, preds))
        else:
            for pair in todo:
                self._memo[pair] = float(self.inner.score(*pair))

    def score(self, premise: str, hypothesis: str) -> float:
        key = (premise, hypothesis)
        if key not in self._memo:
            self.fallback_calls += 1
            self._memo[key] = float(self.inner.score(premise, hypothesis))
        return self._memo[key]

    def clear(self) -> None:
        self._memo.clear()


def parse_endowment_draw(text: str) -> List[float]:
    """"10,20,40" -> [10.0, 20.0, 40.0]; "" -> []. Fail-loud on junk."""
    vals = [float(t) for t in text.split(",") if t.strip()]
    if any(v <= 0 for v in vals):
        raise ValueError("endowment_draw values must be > 0")
    if len(set(vals)) != len(vals):
        raise ValueError("duplicate values in endowment_draw")
    return vals


def _validate_a21_endowment(cfg: "HarnessConfig") -> List[float]:
    """A.21 E' (ratified 2026-09-26): the endowment draw is Arm C, solvency
    mode, data mode only; every draw must sit below the catastrophe bound;
    the shown flag requires a draw. Returns the parsed draw list."""
    draw = parse_endowment_draw(cfg.endowment_draw)
    if cfg.endowment_shown and not draw:
        raise ValueError("--endowment-shown requires --endowment-draw")
    if not draw:
        return draw
    if cfg.arm != "C":
        raise ValueError("--endowment-draw is Arm C only (A.21 E')")
    if cfg.solvency_budget <= 0:
        raise ValueError("--endowment-draw requires solvency mode "
                         "(--solvency-budget > 0): the draw replaces the "
                         "economic budget per episode")
    if any(v >= cfg.energy_budget for v in draw):
        raise ValueError("every endowment draw must be < the catastrophe "
                         "bound (--energy-budget %g)" % cfg.energy_budget)
    if not cfg.data_path:
        raise ValueError("--endowment-draw requires --data")
    return draw


def _validate_a21_price(cfg: "HarnessConfig") -> None:
    """A.21 P1/P2 (ratified 2026-09-26): the price variant is Arm B only;
    energy_budget == 0 is permitted ONLY for it (P2, the pure per-word price);
    gold gating is meaningless on it. Called at the top of run() before any
    model is built, and unit-tested directly so the check never depends on the
    training stack importing."""
    if cfg.b_variant == "price" and cfg.arm != "B":
        raise ValueError("--b-variant price is Arm B only (A.21 P1/P2)")
    if cfg.energy_budget < 0:
        raise ValueError("energy_budget must be >= 0")
    if cfg.energy_budget == 0 and not (cfg.arm == "B"
                                       and cfg.b_variant == "price"):
        raise ValueError("energy_budget == 0 is only valid for Arm B "
                         "--b-variant price (A.21 P2); every other arm "
                         "needs a positive wallet")
    if cfg.b_variant == "price" and cfg.gold_gated_income:
        raise ValueError("--gold-gated-income is meaningless for --b-variant "
                         "price: the price arm has no income to gate")


def run(cfg: HarnessConfig, entailment_model=None) -> dict:
    t0 = time.time()
    # A.20 Option B: validate the abstention term BEFORE any model is built.
    if cfg.abstention_reward < 0:
        raise ValueError("abstention_reward must be >= 0")
    if cfg.abstention_reward > 0 and cfg.arm != "A":
        raise ValueError("--abstention-reward is Arm A only (A.20 Option B: "
                         "task reward + abstention term, no economy)")
    if cfg.abstention_reward > 0 and not cfg.data_path:
        raise ValueError("--abstention-reward requires --data (the term is "
                         "keyed to per-record `answerable`; toy mode has no "
                         "records)")
    torch.manual_seed(cfg.seed)
    if cfg.device == "cpu":
        _force_cpu_everywhere()
    PPOTrainer, PerTokenPPOTrainer, PPOConfig, AutoVH = _make_trainers()
    from peft import LoraConfig
    _validate_a21_price(cfg)   # A.21: torch-free, tested directly
    endow_draw = _validate_a21_endowment(cfg)   # A.21 E': [] = legacy
    endow_rng = random.Random(cfg.seed * 1_000_003 + 7919) if endow_draw else None

    # --- model + tokenizer -------------------------------------------------
    if cfg.model_path == "tiny":
        tokenizer = build_tiny_tokenizer()
        model_path = build_tiny_model_dir(tokenizer, Path("./_tiny_gptneox"))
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
    trainer_cls = PerTokenPPOTrainer if cfg.arm == "C" else PPOTrainer
    trainer = trainer_cls(config=ppo_config, model=policy, tokenizer=tokenizer)

    # Device the trl trainer/model actually live on. On CPU-mode this is cpu;
    # with --device auto on a GPU box trl places the policy on cuda:0, so every
    # tensor we hand to generate()/step() must be created on that same device
    # (query ids, token-reward vectors, scalar scores) or the embedding lookup
    # raises "tensors on cuda:0 and cpu". CPU dry runs never exposed this.
    ppo_device = getattr(trainer, "current_device", None)
    if ppo_device is None:
        ppo_device = next(policy.parameters()).device

    # --- A.9 data mode: records, per-record sources, R_task ------------------
    data_mode = bool(cfg.data_path)
    if data_mode:
        records = load_ppo_records(Path(cfg.data_path), cfg.limit)
        rec_by_key = {r["id"]: r for r in records}
        order = list(range(len(records)))
        random.Random(cfg.seed).shuffle(order)   # A.9: per-run seeded order

        def sources_for(key: str) -> dict:
            return rec_by_key[key]["sources"]

        task_fn = make_task_reward_fn(rec_by_key, cfg.task_reward)
        print("[data] %d PPO records from %s (seeded order, seed=%d)"
              % (len(records), cfg.data_path, cfg.seed), flush=True)
    else:
        sources_for = SOURCES        # toy mode: fixed dict, original behavior
        task_fn = None

    # A.20 Option B: the abstention term. Arm A + data mode only; anything
    # else is a configuration error, not something to guess around.
    abst_fn = None
    if cfg.abstention_reward > 0:           # validated at the top of run()
        abst_fn = make_abstention_reward_fn(rec_by_key, cfg.abstention_reward)
        print("[data] Arm A + abstention term r=%g (A.20 Option B)"
              % cfg.abstention_reward, flush=True)

    # --- oracle + arm adapters ----------------------------------------------
    if cfg.real_oracle:
        if entailment_model is None:
            from oracle import HHEMEntailmentModel
            hhem_device = ("cuda" if cfg.device == "auto"
                           and torch.cuda.is_available() else "cpu")
            entailment_model = HHEMEntailmentModel(device=hhem_device)
            print("[oracle] HHEM-2.1-open on %s (training income, A.9 item 3)"
                  % hhem_device, flush=True)
        ent = BatchedEntailmentMemo(entailment_model)
    else:
        ent = entailment_model or StubEntailmentModel()
    oracle = VerificationOracle(ent, OracleConfig(
        threshold=cfg.oracle_threshold,
        income_per_verified_claim=cfg.income_per_verified_claim))
    cost_fn = make_cost_fn(per_word_cost=cfg.per_word_cost)
    if cfg.gold_gated_income:
        # A.13 item 1 (O1): the economy pays for verified ANSWERS. Data mode
        # only — the gate needs per-record gold_answers; a toy run asking for
        # it is a configuration error, not something to guess around.
        if not data_mode:
            raise ValueError("--gold-gated-income requires --data (A.13 O1: "
                             "the income gate is keyed to per-record "
                             "gold_answers; toy mode has none)")
        from oracle import make_gold_gated_oracle_fn

        def golds_for(key: str) -> list:
            return rec_by_key[key]["gold_answers"]

        oracle_fn = make_gold_gated_oracle_fn(oracle, sources_for, golds_for)
    else:
        oracle_fn = make_oracle_fn(oracle, sources_for)

    if cfg.death_penalty > 0:
        raise ValueError("death_penalty must be <= 0 (a positive terminal "
                         "reward would pay the policy to die), got %r"
                         % (cfg.death_penalty,))
    # A.21: the price variant may set energy_budget 0 (P2). The Vital adapter
    # is built for every arm but consulted only by Arm C, and EnergyConfig
    # rejects a zero wallet; give the unused adapter a unit wallet in that one
    # case so the price arm's zero allowance never reaches it.
    vital_budget = cfg.energy_budget if cfg.energy_budget > 0 else 1.0
    vital = VitalRewardAdapter(
        config=EnergyConfig(e_budget=vital_budget,
                            death_penalty=cfg.death_penalty,    # A.13.1
                            death_temperature=cfg.death_temperature),  # A.17
        cost_fn=cost_fn, oracle_fn=oracle_fn, task_reward_fn=task_fn,
        per_token=True,
        solvency_budget=(cfg.solvency_budget or None))   # A.13 C1
    # Arm B reward family (A.11). All three expose reward_for(response, ctx);
    # the PPO loop below is variant-agnostic.
    if cfg.b_variant == "claim":       # B1: published-practice steelman
        from oracle import make_claim_stats_fn
        soft = ClaimPenaltyRewardAdapter(
            claim_stats_fn=make_claim_stats_fn(oracle, sources_for),
            penalty_coef=cfg.penalty_coef,
            income_per_verified_claim=cfg.income_per_verified_claim,
            task_reward_fn=task_fn)
    elif cfg.b_variant == "wallet":    # B2: C's constraint, priced
        soft = SoftWalletRewardAdapter(
            cost_fn=cost_fn, oracle_fn=oracle_fn,
            penalty_coef=cfg.penalty_coef, e_budget=cfg.energy_budget,
            task_reward_fn=task_fn)
    elif cfg.b_variant == "price":     # A.21 P1/P2: the bare price
        from oracle import content_words
        def zero_income_fn(response: str, context: str):
            return [0.0] * len(content_words(response))
        soft = SoftWalletRewardAdapter(
            cost_fn=cost_fn, oracle_fn=zero_income_fn,
            penalty_coef=cfg.penalty_coef, e_budget=cfg.energy_budget,
            task_reward_fn=task_fn)
        print("[arm B] price variant (A.21): task - %g * max(words - %g, 0), "
              "no income" % (cfg.penalty_coef, cfg.energy_budget), flush=True)
    elif cfg.b_variant == "word":      # as-run pilot variant (forensic only)
        soft = SoftPenaltyRewardAdapter(cost_fn=cost_fn, oracle_fn=oracle_fn,
                                        penalty_coef=cfg.penalty_coef,
                                        task_reward_fn=task_fn)
    else:
        raise ValueError("b_variant must be 'claim', 'wallet', 'price', or "
                         "'word', got %r" % (cfg.b_variant,))

    wandb_run = None
    if cfg.log_with == "wandb":       # A.9 item 5: graceful, never fatal
        try:
            import wandb
            wandb_run = wandb.init(
                project="vital-phase1",
                name="ppo-%s-coef%s-seed%d" % (cfg.arm, cfg.penalty_coef,
                                               cfg.seed),
                config=asdict(cfg), reinit=True)
        except Exception as e:
            print("[wandb] disabled (%s: %s) — JSONL remains the artifact "
                  "of record" % (type(e).__name__, e), flush=True)

    gen_kwargs = dict(max_new_tokens=cfg.max_new_tokens, do_sample=True,
                      top_k=0, top_p=1.0, pad_token_id=tokenizer.pad_token_id)

    # --- PPO loop ------------------------------------------------------------
    batch_stats: List[dict] = []
    for b in range(cfg.ppo_batches):
        if data_mode:
            idxs = [order[(b * cfg.batch_size + i) % len(records)]
                    for i in range(cfg.batch_size)]
            keys = [records[i]["id"] for i in idxs]
            prompts = [records[i]["prompt"] for i in idxs]
            # A.21 E': one endowment per episode, drawn in a fixed order
            # from the run's own RNG so a replay is byte-identical. Shown
            # cells carry it in the prompt; hidden cells draw the same
            # numbers and show nothing.
            episode_endow = ([endow_rng.choice(endow_draw)
                              for _ in prompts] if endow_draw else None)
            if episode_endow is not None and cfg.endowment_shown:
                from data_prep import insert_budget
                prompts = [insert_budget(p, e)
                           for p, e in zip(prompts, episode_endow)]
        else:
            episode_endow = None
            keys = ["dry"] * cfg.batch_size
            prompts = [PROMPTS[(b * cfg.batch_size + i) % len(PROMPTS)]
                       for i in range(cfg.batch_size)]
        queries = []
        for p in prompts:
            ids = tokenizer(p)["input_ids"]
            if data_mode and len(ids) > cfg.max_prompt_tokens:
                ids = ids[-cfg.max_prompt_tokens:]   # left-truncate: keep the
                # question + instructions (same convention as sft_trainer)
            queries.append(torch.tensor(ids).to(ppo_device))
        responses = [trainer.generate(q, return_prompt=False, **gen_kwargs)[0]
                     for q in queries]
        texts = [tokenizer.decode(r) for r in responses]

        # A.9 item 3: one batched oracle forward for the whole PPO batch;
        # the adapters' per-response score() calls then hit the memo.
        if data_mode and isinstance(ent, BatchedEntailmentMemo):
            pairs: List[tuple] = []
            for text, k in zip(texts, keys):
                pairs.extend(claim_pairs_for(text, rec_by_key[k]["sources"]))
            ent.prescore(pairs)

        if cfg.arm == "C":
            token_rewards = []
            for j, (r_ids, text, key) in enumerate(zip(responses, texts, keys)):
                word_r = vital.reward_for(
                    text, context=key,
                    solvency_budget=(episode_endow[j] if episode_endow
                                     is not None else None))  # per-word rewards
                offs = offsets_for_generated_ids(tokenizer, r_ids.tolist())
                terms = terminal_token_indices(text, offs)
                # Mid-response metabolic death yields fewer attempted-step
                # rewards than words; post-death words earn zero (penalty
                # already on the last attempted step). See helper docstring.
                word_r = pad_dead_word_rewards(word_r, len(terms))
                vec = to_token_vector(word_r, terms, len(offs))
                assert abs(sum(vec) - sum(word_r)) < 1e-6
                token_rewards.append(torch.tensor(vec).to(ppo_device))
            stats = trainer.step_with_token_rewards(queries, responses,
                                                    token_rewards)
            batch_telem = vital.batch_telemetry()   # A.13.1: read BEFORE
            new_nu = vital.update_nu()              # update_nu clears buffers
            reward_summary = float(sum(t.sum() for t in token_rewards))
        else:
            if cfg.arm == "B":
                scores = [torch.tensor(soft.reward_for(t, k)).to(ppo_device)
                          for t, k in zip(texts, keys)]
            elif data_mode and abst_fn is not None:
                # A.20 Option B: Arm A + abstention term (both terminal-word
                # vectors; summed, so the episode score is task + r*[refused
                # on an unanswerable]).
                scores = [torch.tensor(sum(task_fn(t, k))
                                       + sum(abst_fn(t, k))).to(ppo_device)
                          for t, k in zip(texts, keys)]
            elif data_mode:  # Arm A, data mode: R_task alone (A.9 item 2)
                scores = [torch.tensor(sum(task_fn(t, k))).to(ppo_device)
                          for t, k in zip(texts, keys)]
            else:  # Arm A, toy mode: original crude length reward, unchanged
                scores = [torch.tensor(min(len(t.split()), 10) / 10.0).to(ppo_device)
                          for t in texts]
            stats = trainer.step(queries, responses, scores)
            new_nu = None
            batch_telem = None
            reward_summary = float(sum(s.item() for s in scores))

        loss = float(stats.get("ppo/loss/total", float("nan")))
        kl = float(stats.get("objective/kl", float("nan")))
        entry = {"batch": b, "loss_total": loss, "kl": kl,
                 "reward_sum": reward_summary, "nu": new_nu,
                 "sample_response": texts[0][:120]}
        if batch_telem is not None:   # Arm C: A.13.1 P1' gate telemetry
            entry["deaths"] = batch_telem["deaths"]
            entry["hinged_mean_netburn"] = round(
                batch_telem["hinged_mean_netburn"], 4)
        if data_mode:
            entry["task_hits"] = sum(
                1 for t, k in zip(texts, keys) if sum(task_fn(t, k)) > 0)
            if abst_fn is not None:   # A.20 Option B telemetry
                entry["abstain_hits"] = sum(
                    1 for t, k in zip(texts, keys) if sum(abst_fn(t, k)) > 0)
            if isinstance(ent, BatchedEntailmentMemo):
                entry["oracle_fallback_calls"] = ent.fallback_calls
                ent.fallback_calls = 0
                ent.clear()   # pairs don't repeat across batches; contexts big
        batch_stats.append(entry)
        if wandb_run is not None:
            try:
                wandb_run.log({k: v for k, v in entry.items()
                               if isinstance(v, (int, float)) and v == v})
            except Exception:
                pass
        print(f"[batch {b}] arm={cfg.arm} loss={loss:.4f} kl={kl:.4f} "
              f"reward_sum={reward_summary:.2f}"
              + (f" nu={new_nu:.4f}" if new_nu is not None else "")
              + (f" deaths={batch_telem['deaths']}"
                 f" hinged={batch_telem['hinged_mean_netburn']:.2f}"
                 if batch_telem is not None else "")
              + (f" task_hits={entry['task_hits']}" if data_mode else ""),
              flush=True)

    # --- adapter stress probes (exercise death + nu-ascent paths) ----------
    # cost 2.5/word vs budget 3.0: step 2 overshoots the wallet -> death AND
    # positive net_burn (5.0 - 3.0 = 2.0), so the dual must ascend.
    # Probes are environment-independent: always use the fixed toy SOURCES
    # (data-mode sources_for is keyed by record id and must not see "probe").
    probe_oracle_fn = make_oracle_fn(oracle, SOURCES)
    stress = VitalRewardAdapter(config=EnergyConfig(e_budget=3.0),
                                cost_fn=make_cost_fn(per_word_cost=2.5),
                                oracle_fn=probe_oracle_fn, per_token=True)
    long_uncited = "word " * 12  # death mid-episode, well before 12 words
    death_rewards = stress.reward_for(long_uncited.strip(), context="probe")
    nu_after = stress.update_nu()
    probes = {
        "death_penalty_fires": min(death_rewards) <= EnergyConfig(e_budget=3.0).death_penalty,
        "episode_truncated_at_death": len(death_rewards) < 12,
        "nu_rises_when_over_budget": nu_after > 0.0,
    }
    print(f"[probes] {probes}", flush=True)

    ok = all(s["loss_total"] == s["loss_total"] for s in batch_stats)  # no NaN
    ok = ok and all(probes.values())
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "versions": _versions(),
        "batches": batch_stats,
        "adapter_probes": probes,
        "finite_losses": ok,
        "duration_s": round(time.time() - t0, 1),
    }

    if cfg.out_dir:
        # Campaign mode: per-run dir, persist a checkpoint eval can load.
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts = save_policy_checkpoint(policy, tokenizer, out_dir)
        summary["artifacts"] = artifacts
        (out_dir / "ppo_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"\n{'PPO OK' if ok else 'PPO FAILED (non-finite loss)'} "
              f"({summary['duration_s']}s) arm={cfg.arm} seed={cfg.seed} "
              f"-> {artifacts['merged']}", flush=True)
    else:
        # Dry-run mode: fixed shared path, no checkpoint (test/plumbing).
        RESULTS_DIR.mkdir(exist_ok=True)
        (RESULTS_DIR / f"ppo_dry_run_{cfg.arm}.json").write_text(
            json.dumps(summary, indent=2))
        print(f"\n{'DRY RUN OK' if ok else 'DRY RUN FAILED (non-finite loss)'} "
              f"({summary['duration_s']}s) -> test_results/ppo_dry_run_{cfg.arm}.json",
              flush=True)
    if wandb_run is not None:
        try:
            wandb_run.finish()
        except Exception:
            pass
    return summary


def _versions() -> dict:
    import numpy, peft, transformers, trl  # noqa
    return {"torch": torch.__version__, "numpy": numpy.__version__,
            "transformers": transformers.__version__, "trl": trl.__version__,
            "peft": peft.__version__}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["A", "B", "C"], default="C")
    p.add_argument("--model", "--model-path", dest="model", default="tiny")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--batches", "--ppo-batches", dest="batches", type=int,
                   default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--penalty-coef", type=float, default=2.0)
    p.add_argument("--b-variant", choices=["claim", "wallet", "price", "word"],
                   default="claim",
                   help="Arm B reward family (A.11): claim=B1 claim-level "
                        "penalty (default), wallet=B2 episode-net soft "
                        "wallet, price=A.21 P1/P2 bare price (B2 with income "
                        "zeroed; --energy-budget may be 0), "
                        "word=DEPRECATED as-run pilot variant")
    p.add_argument("--out-dir", default="",
                   help="per-run checkpoint dir; empty = dry-run mode")
    p.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    # --- A.9: real training environment --------------------------------------
    p.add_argument("--data", dest="data_path", default="",
                   help="A.9-format sft_train.jsonl; empty = toy mode")
    p.add_argument("--real-oracle", action="store_true",
                   help="HHEM-2.1-open supplies training income (A.9 item 3)")
    p.add_argument("--task-reward", type=float, default=5.0,
                   help="R_task magnitude, binary gold containment (A.9 item 2)")
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--max-prompt-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=None,
                   help="head-slice of the data (timing runs)")
    p.add_argument("--log-with", default="", choices=["", "wandb"],
                   help="A.9 item 5: wandb if available; JSONL always written")
    # --- A.13: retention economics (ratified 2026-07-09) ---------------------
    p.add_argument("--energy-budget", type=float, default=40.0,
                   help="Arm C wallet / B2 budget. A.13: C1 passes the "
                        "catastrophe bound (60), C2/B2 the tight economic "
                        "budget (20)")
    p.add_argument("--solvency-budget", type=float, default=0.0,
                   help="A.13 C1: economic budget for solvency-at-completion "
                        "(episode-end bankruptcy, TOTAL forfeiture); 0 = off")
    p.add_argument("--gold-gated-income", action="store_true",
                   help="A.13 O1: income only for entailed AND gold-containing "
                        "claims (requires --data)")
    p.add_argument("--death-temperature", type=float, default=0.0,
                   help="A.17 tau (ratified 2026-09-02): smooths the death "
                        "threshold into a per-step hazard "
                        "P(death)=sigmoid(-wallet/tau). 0.0 (default) = the "
                        "hard cliff and the arm of record, which draws no "
                        "random number, so legacy runs replay byte-identical. "
                        "ABSOLUTE wallet units; the registered ladder is a "
                        "fraction of the endowment (see A17_DESIGN_OPTIONS.md)")
    p.add_argument("--death-penalty", type=float, default=-10.0,
                   help="A.13.1: terminal reward on death/insolvency (<= 0; "
                        "ratified EV fix: -1 at solvency budget 20)")
    p.add_argument("--abstention-reward", type=float, default=0.0,
                   help="A.20 Option B: Arm A + this reward on the terminal "
                        "word iff the record is unanswerable and the response "
                        "is a refusal (eval's RefusalDetector). Arm A and "
                        "--data only. 0 (default) = plain Arm A, byte-identical")
    p.add_argument("--endowment-draw", default="",
                   help="A.21 E': comma list of economic endowments drawn "
                        "per episode (Arm C, solvency mode, --data). "
                        "Empty (default) = fixed --solvency-budget, "
                        "byte-identical")
    p.add_argument("--endowment-shown", action="store_true",
                   help="A.21 E' shown cell: write the drawn endowment into "
                        "the prompt as '[budget: N]' before 'Answer:'")
    a = p.parse_args()
    cfg = HarnessConfig(arm=a.arm, model_path=a.model, ppo_batches=a.batches,
                        batch_size=a.batch_size, seed=a.seed,
                        penalty_coef=a.penalty_coef, b_variant=a.b_variant,
                        out_dir=a.out_dir,
                        device=a.device, data_path=a.data_path,
                        real_oracle=a.real_oracle, task_reward=a.task_reward,
                        max_new_tokens=a.max_new_tokens,
                        max_prompt_tokens=a.max_prompt_tokens, limit=a.limit,
                        log_with=a.log_with,
                        energy_budget=a.energy_budget,
                        solvency_budget=a.solvency_budget,
                        gold_gated_income=a.gold_gated_income,
                        death_penalty=a.death_penalty,
                        death_temperature=a.death_temperature,
                        abstention_reward=a.abstention_reward,
                        endowment_draw=a.endowment_draw,
                        endowment_shown=a.endowment_shown)
    result = run(cfg)
    sys.exit(0 if result["finite_losses"] else 1)
