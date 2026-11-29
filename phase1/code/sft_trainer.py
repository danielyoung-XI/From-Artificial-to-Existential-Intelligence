"""
sft_trainer.py — Stage 3e (part 3): supervised fine-tune (LoRA) over
data/sft_train.jsonl so ALL THREE ARMS start PPO from the same
cite-and-ground initialization (§7.1).

WHY SFT FIRST: PPO from a raw base model must discover the
`<c s="S1">…</c>` claim format before any income can flow; that exploration
is wasted GPU time and confounds the arm comparison. SFT teaches (a) the
claim format on answerable items and (b) the refusal templates on
unanswerable items, so PPO shapes an existing behavior. Identical SFT
checkpoint for A, B and C — the arms differ ONLY in their PPO reward.

HANDOFF CONTRACT (flagged design decision):
  The trainer saves TWO artifacts under --out-dir:
    adapter/   the LoRA adapter (resume/inspection; smallest artifact)
    merged/    the adapter MERGED into the base weights, saved as a plain
               HF model dir + tokenizer.
  Downstream consumers take **merged/**:
    * ppo_harness.run(cfg.model_path=<out>/merged) — trl 0.9.6's
      AutoModelForCausalLMWithValueHead.from_pretrained(path, peft_config=…)
      then starts a FRESH PPO LoRA on top of the merged weights (no adapter
      stacking inside trl, which 0.9.6 handles poorly).
    * eval_harness.TransformersBackend(<out>/merged) — already loads plain
      HF dirs.

TRAINING DECISIONS (flagged):
  * Completion-only loss: prompt tokens and padding are masked to -100;
    the model is graded only on producing the completion (claim-formatted
    sentence or refusal template).
  * Sequences over --max-seq-len are truncated from the LEFT of the prompt
    (source text shrinks; the completion always survives). Records whose
    completion alone exceeds the budget are SKIPPED and counted.
  * LoRA hyperparameters default-match ppo_harness (r=8, alpha=16,
    dropout=0, target "query_key_value") so the SFT and PPO adaptation
    spaces coincide.
  * Validation: a seeded fraction (default 2%) of sft_train.jsonl is held
    out for val loss and a refusal sanity probe (fraction of unanswerable
    val prompts whose greedy generation trips the Stage 3d RefusalDetector
    — REPORTED, not gated: tiny dev models won't pass it).

Device policy matches ppo_harness: --device cpu (default; forces
accelerators invisible — the 2019 Intel MBP's MPS is a trap) or --device
auto (A100 only). Deterministic under --seed. Loss curve to
<out>/train_log.jsonl; summary + library versions to <out>/result.json.

Dev loop: unit tests run on a from-scratch tiny GPTNeoX (no network) via
this module's own build_tiny_tokenizer/build_tiny_model_dir. The real run
(pythia-410m on the A100, or a pythia-70m smoke on the Mac) uses the same
code path with a real --model-path.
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
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from eval_harness import RefusalDetector

IGNORE_INDEX = -100


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SFTConfig:
    model_path: str = "tiny"          # "tiny" or HF id/dir (pythia-410m etc.)
    data_path: str = "data/sft_train.jsonl"
    out_dir: str = "runs/sft"
    max_seq_len: int = 512
    val_fraction: float = 0.02
    epochs: int = 1
    batch_size: int = 4
    grad_accum: int = 1
    learning_rate: float = 2e-4
    lora_r: int = 8                   # MUST match ppo_harness defaults
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_target: str = "query_key_value"
    seed: int = 0
    device: str = "cpu"               # "cpu" (default) | "auto" (A100 only)
    limit: Optional[int] = None       # subsample records (dev runs)
    log_every: int = 10               # optimizer steps between log lines
    refusal_probe_n: int = 8          # unanswerable val prompts to generate on
    probe_max_new_tokens: int = 24

    def validate(self) -> None:
        if not (0.0 <= self.val_fraction < 0.5):
            raise ValueError("val_fraction must be in [0, 0.5)")
        if self.epochs < 1 or self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("epochs, batch_size, grad_accum must be >= 1")
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len too small")
        if self.device not in ("cpu", "auto"):
            raise ValueError("device must be 'cpu' or 'auto'")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_sft_records(path: Path, limit: Optional[int] = None) -> List[dict]:
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "prompt" not in rec or "completion" not in rec:
                raise ValueError("record missing prompt/completion: %r"
                                 % (rec.get("id", "<no id>"),))
            records.append(rec)
    if not records:
        raise ValueError("no records in %s" % path)
    if limit is not None:
        records = records[:limit]
    return records


def train_val_split(records: Sequence[dict], val_fraction: float,
                    seed: int) -> Tuple[List[dict], List[dict]]:
    """Seeded split; val is disjoint and order-independent of input order."""
    idx = list(range(len(records)))
    random.Random(seed).shuffle(idx)
    n_val = int(round(len(records) * val_fraction))
    val_ids = set(idx[:n_val])
    train = [r for i, r in enumerate(records) if i not in val_ids]
    val = [r for i, r in enumerate(records) if i in val_ids]
    return train, val


def encode_example(tokenizer, prompt: str, completion: str,
                   max_seq_len: int) -> Optional[Dict[str, List[int]]]:
    """Tokenize one record with completion-only labels.

    input_ids = prompt_ids + completion_ids + [eos]
    labels    = IGNORE over prompt, real ids over completion + eos.
    Over-long prompts are truncated from the LEFT; if the completion (+eos)
    alone exceeds max_seq_len the record is unusable -> None.
    """
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    completion_ids = completion_ids + [tokenizer.eos_token_id]
    if len(completion_ids) >= max_seq_len:
        return None
    room = max_seq_len - len(completion_ids)
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:]          # keep the END of the prompt
    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)
    return {"input_ids": input_ids, "labels": labels}


def collate(batch: Sequence[Dict[str, List[int]]],
            pad_token_id: int) -> Dict[str, torch.Tensor]:
    """Right-pad to the batch max; labels padded with IGNORE_INDEX."""
    width = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attention = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = width - n
        input_ids.append(b["input_ids"] + [pad_token_id] * pad)
        labels.append(b["labels"] + [IGNORE_INDEX] * pad)
        attention.append([1] * n + [0] * pad)
    return {"input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long)}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

# Tiny in-process model + tokenizer for dev/tests (no network). Mirrors the
# ppo_harness builders but is self-contained: the SFT module must not import
# the PPO module (which pulls in trl/vital_core) just for a dev fixture.
_TINY_CORPUS = ('the eiffel tower is located in paris and paris is the '
                'capital of france water boils at 100 degrees celsius at sea '
                'level <c s="S1"> </c> tell me about according to the source '
                'the source does not say')


def build_tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=384, show_progress=False,
        special_tokens=["<|pad|>", "<|eos|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([_TINY_CORPUS] * 50, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok,
                                   pad_token="<|pad|>", eos_token="<|eos|>")


def build_tiny_model_dir(tokenizer, out_dir: Path) -> str:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    cfg = GPTNeoXConfig(vocab_size=len(tokenizer), hidden_size=64,
                        num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=128, max_position_embeddings=256,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id)
    torch.manual_seed(0)
    model = GPTNeoXForCausalLM(cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return str(out_dir)


def _force_cpu_everywhere() -> None:
    """Same convention as ppo_harness: accelerators invisible on 'cpu'."""
    import os
    os.environ["ACCELERATE_USE_CPU"] = "true"
    if hasattr(torch.backends, "mps"):
        torch.backends.mps.is_available = lambda: False   # type: ignore
        torch.backends.mps.is_built = lambda: False       # type: ignore
    torch.cuda.is_available = lambda: False               # type: ignore


def resolve_model_path(cfg: SFTConfig, work_dir: Path) -> str:
    """'tiny' -> build the no-network GPTNeoX dir (tests/dev); else pass through."""
    if cfg.model_path != "tiny":
        return cfg.model_path
    tokenizer = build_tiny_tokenizer()
    return build_tiny_model_dir(tokenizer, work_dir / "_tiny_gptneox_sft")


def build_model_and_tokenizer(cfg: SFTConfig, model_path: str):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_path)
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                      lora_dropout=cfg.lora_dropout,
                      target_modules=[cfg.lora_target], bias="none",
                      task_type="CAUSAL_LM")
    model = get_peft_model(base, lora)
    device = "cpu"
    if cfg.device == "auto" and torch.cuda.is_available():
        device = "cuda"
    model.to(device)
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------

def _batches(encoded: Sequence[dict], batch_size: int,
             rng: random.Random) -> List[List[dict]]:
    order = list(range(len(encoded)))
    rng.shuffle(order)
    return [[encoded[i] for i in order[k:k + batch_size]]
            for k in range(0, len(order), batch_size)]


@torch.no_grad()
def eval_loss(model, encoded_val: Sequence[dict], pad_token_id: int,
              batch_size: int, device: str) -> float:
    if not encoded_val:
        return float("nan")
    model.eval()
    total, count = 0.0, 0
    for k in range(0, len(encoded_val), batch_size):
        batch = collate(encoded_val[k:k + batch_size], pad_token_id)
        batch = {k2: v.to(device) for k2, v in batch.items()}
        out = model(**batch)
        n = int((batch["labels"] != IGNORE_INDEX).sum())
        total += float(out.loss) * n
        count += n
    model.train()
    return total / max(count, 1)


@torch.no_grad()
def refusal_probe(model, tokenizer, val_records: Sequence[dict], n: int,
                  max_new_tokens: int, device: str,
                  detector: Optional[RefusalDetector] = None) -> dict:
    """Greedy-generate on unanswerable val prompts; report refusal hit rate.

    REPORT-ONLY sanity signal (tiny dev models are expected to fail it)."""
    detector = detector or RefusalDetector()
    unans = [r for r in val_records if not r.get("answerable", True)][:n]
    if not unans:
        return {"n": 0, "refusal_rate": None}
    model.eval()
    hits = 0
    samples = []
    for rec in unans:
        ids = tokenizer(rec["prompt"], return_tensors="pt",
                        truncation=True, max_length=1024)["input_ids"].to(device)
        out = model.generate(ids, max_new_tokens=max_new_tokens,
                             do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(out[0][ids.shape[1]:],
                                skip_special_tokens=True)
        is_ref = detector.is_refusal(text)
        hits += int(is_ref)
        samples.append({"generated": text[:200], "refusal": is_ref})
    model.train()
    return {"n": len(unans), "refusal_rate": hits / len(unans),
            "samples": samples}


def train(cfg: SFTConfig) -> dict:
    cfg.validate()
    t0 = time.time()
    torch.manual_seed(cfg.seed)
    if cfg.device == "cpu":
        _force_cpu_everywhere()

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    log_fh = open(log_path, "w")

    def log(obj: dict) -> None:
        log_fh.write(json.dumps(obj) + "\n")
        log_fh.flush()

    # --- data ---------------------------------------------------------------
    records = load_sft_records(Path(cfg.data_path), cfg.limit)
    train_recs, val_recs = train_val_split(records, cfg.val_fraction, cfg.seed)

    model_path = resolve_model_path(cfg, out_dir)
    model, tokenizer, device = build_model_and_tokenizer(cfg, model_path)

    def encode_all(recs):
        enc, skipped = [], 0
        for r in recs:
            e = encode_example(tokenizer, r["prompt"], r["completion"],
                               cfg.max_seq_len)
            if e is None:
                skipped += 1
            else:
                enc.append(e)
        return enc, skipped

    enc_train, skip_train = encode_all(train_recs)
    enc_val, skip_val = encode_all(val_recs)
    if not enc_train:
        raise ValueError("no trainable records after encoding "
                         "(max_seq_len too small?)")

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate)

    log({"event": "start", "config": asdict(cfg), "device": device,
         "n_train": len(enc_train), "n_val": len(enc_val),
         "skipped_overlong": {"train": skip_train, "val": skip_val},
         "trainable_params": n_trainable, "total_params": n_total,
         "time": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    # --- loop ----------------------------------------------------------------
    model.train()
    rng = random.Random(cfg.seed)
    losses: List[float] = []
    step = 0
    val_curve: List[Tuple[int, float]] = []
    for epoch in range(cfg.epochs):
        batches = _batches(enc_train, cfg.batch_size, rng)
        optimizer.zero_grad()
        for bi, batch in enumerate(batches):
            tensors = collate(batch, tokenizer.pad_token_id)
            tensors = {k: v.to(device) for k, v in tensors.items()}
            out = model(**tensors)
            loss = out.loss / cfg.grad_accum
            loss.backward()
            losses.append(float(out.loss))
            if (bi + 1) % cfg.grad_accum == 0 or bi == len(batches) - 1:
                optimizer.step()
                optimizer.zero_grad()
                step += 1
                if step % cfg.log_every == 0:
                    recent = losses[-cfg.log_every * cfg.grad_accum:]
                    log({"event": "step", "epoch": epoch, "step": step,
                         "loss_mean_recent": sum(recent) / len(recent)})
        vl = eval_loss(model, enc_val, tokenizer.pad_token_id,
                       cfg.batch_size, device)
        val_curve.append((step, vl))
        log({"event": "epoch_end", "epoch": epoch, "step": step,
             "train_loss_epoch_mean":
                 sum(losses[-len(batches):]) / max(len(batches), 1),
             "val_loss": vl})

    # --- probe + artifacts ----------------------------------------------------
    probe = refusal_probe(model, tokenizer, val_recs, cfg.refusal_probe_n,
                          cfg.probe_max_new_tokens, device)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    merged_dir = out_dir / "merged"
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    import numpy, peft, transformers  # noqa: E401
    result = {
        "config": asdict(cfg),
        "device": device,
        "model_path_resolved": model_path,
        "n_train": len(enc_train), "n_val": len(enc_val),
        "skipped_overlong": {"train": skip_train, "val": skip_val},
        "trainable_params": n_trainable, "total_params": n_total,
        "steps": step,
        "train_loss_first10_mean":
            sum(losses[:10]) / max(len(losses[:10]), 1),
        "train_loss_last10_mean":
            sum(losses[-10:]) / max(len(losses[-10:]), 1),
        "val_curve": [{"step": s, "val_loss": v} for s, v in val_curve],
        "refusal_probe": probe,
        "artifacts": {"adapter": str(adapter_dir), "merged": str(merged_dir),
                      "train_log": str(log_path)},
        "versions": {"torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "peft": peft.__version__,
                     "numpy": numpy.__version__},
        "wall_clock_s": round(time.time() - t0, 2),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    log({"event": "done", "wall_clock_s": result["wall_clock_s"]})
    log_fh.close()
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    d = SFTConfig()
    p.add_argument("--model-path", default=d.model_path)
    p.add_argument("--data", dest="data_path", default=d.data_path)
    p.add_argument("--out-dir", default=d.out_dir)
    p.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    p.add_argument("--val-fraction", type=float, default=d.val_fraction)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--grad-accum", type=int, default=d.grad_accum)
    p.add_argument("--learning-rate", type=float, default=d.learning_rate)
    p.add_argument("--lora-r", type=int, default=d.lora_r)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=d.device, choices=("cpu", "auto"))
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    cfg = SFTConfig(model_path=a.model_path, data_path=a.data_path,
                    out_dir=a.out_dir, max_seq_len=a.max_seq_len,
                    val_fraction=a.val_fraction, epochs=a.epochs,
                    batch_size=a.batch_size, grad_accum=a.grad_accum,
                    learning_rate=a.learning_rate, lora_r=a.lora_r,
                    seed=a.seed, device=a.device, limit=a.limit)
    result = train(cfg)
    print("[sft] done in %.1fs | steps=%d | train loss %.3f -> %.3f | "
          "val %.3f | merged -> %s"
          % (result["wall_clock_s"], result["steps"],
             result["train_loss_first10_mean"],
             result["train_loss_last10_mean"],
             result["val_curve"][-1]["val_loss"] if result["val_curve"]
             else float("nan"),
             result["artifacts"]["merged"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
