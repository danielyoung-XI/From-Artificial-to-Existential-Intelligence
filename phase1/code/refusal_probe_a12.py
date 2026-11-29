"""A.12 diagnostic probe — SFT refusal on TRAINING vs HELD-OUT unanswerables.

Context (PROJECT_STATE 2026-07-07): the SFT checkpoint ANSWERS 96% of
held-out unanswerables at eval despite 4,000/12,000 training records being
unanswerable with clean, detector-visible refusal completions. Hypotheses
(a) dirty refusal completions and (b) detector/phrasing drift are RULED OUT.
Remaining question (diagnostic c): does the model refuse on unanswerables it
was TRAINED on?

  - high on TRAIN, low on VAL/EVAL  -> memorization without generalization
    (discrimination failure at 410m; rebalance must target the decision
    boundary, not just the mix).
  - low on TRAIN too                -> the refusal behavior never fit at all
    (odder: look at loss masking, completion lengths, answer-prior dominance
    inside training distribution).
  - VAL high but EVAL low           -> distribution shift between SQuAD train
    and dev articles does the damage.

Three unanswerable groups, one answerable control:

  train_unans  unanswerable records the SFT gradient actually saw
               (sft_train.jsonl minus the seeded 2% val split);
  val_unans    unanswerable records in the seeded val split — held out from
               gradients but drawn from the SAME articles/distribution
               (this is what sft_trainer's report-only probe sampled, n=8);
  eval_unans   eval_pilot.json unanswerables — fully held out, different
               articles (the pilot eval measured answered=0.96 here);
  train_ans    answerable training records — instrument sanity (expect
               answered ~1.0 and healthy gold containment ~0.7+);
  easy_eval_unans (A.12, post-rebalance data only) — held-out mismatched-
               context items from data/eval_easy_unans.json; REPORT-ONLY
               check that refusal actually installed. On post-A.12 training
               data, train_unans/val_unans summaries also carry a
               by_subtype {hard, easy} breakdown.

DIAGNOSTIC VERDICT (2026-07-08, pre-rebalance run, 150 gens): refused
train_unans 0/50, val_unans 0/50, eval_unans 1/30; train_ans gold 0.9.
Refusal NEVER FIT — see PROJECT_STATE + Design Doc A.12.

Instruments are IDENTICAL to the eval plane: eval_harness.RefusalDetector +
classify_decision (A.11), greedy TransformersBackend decoding at
max_new_tokens=96 with left padding. Two extra memorization signals per
response: `template_match` (response starts with one of data_prep's
REFUSAL_TEMPLATES, whitespace/case-normalized) and `own_completion_match`
(response starts with the record's OWN trained completion).

REPORT-ONLY: this probe feeds the A.12 design; it makes no pass/fail claim.

Usage (Mac, anaconda base — NOT the bare stage1_core/.venv):

  python refusal_probe_a12.py \
      --model-path pod_pulls/20260706-175440/sft/merged \
      --data data/sft_train.jsonl --eval-set data/eval_pilot.json \
      --out-dir runs/refusal_probe_a12 --device cpu

Artifacts: <out-dir>/results.json (summary) + responses.jsonl (every
generation with its classification). Deterministic under --sample-seed.
Torch-free at import; torch is touched only via TransformersBackend/main.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from data_prep import REFUSAL_TEMPLATES, XCTX_ID_SUFFIX
from eval_harness import (DECISION_ANSWERED, DECISION_REFUSED, DECISION_SILENT,
                          EvalItem, GenerationBackend, RefusalDetector,
                          classify_decision, gold_answer_in_response,
                          load_eval_set)
from oracle import parse_response

# easy_eval_unans (A.12): held-out mismatched-context items from
# data/eval_easy_unans.json — the ratified REPORT-ONLY diagnostic verifying
# refusal actually installed; NEVER a frontier input. Empty when no easy
# set is passed (pre-A.12 data).
GROUPS = ("train_unans", "val_unans", "eval_unans", "train_ans",
          "easy_eval_unans")


def load_eval_items_tolerant(path: Path) -> List[EvalItem]:
    """EvalItem loader WITHOUT load_eval_set's both-kinds validation.

    eval_easy_unans.json is deliberately all-unanswerable; load_eval_set
    would (correctly, for frontier sets) refuse it."""
    data = json.loads(Path(path).read_text())
    items = [EvalItem.from_dict(d) for d in data["items"]]
    if not items:
        raise ValueError("eval set is empty: %s" % path)
    return items


# ---------------------------------------------------------------------------
# Split reproduction
# ---------------------------------------------------------------------------
# VERBATIM COPY of sft_trainer.train_val_split (3e part 3, frozen since
# 2026-07-05). Copied rather than imported because sft_trainer imports torch
# at module top and this module must stay torch-free at import (sandbox
# tests). test_refusal_probe_a12.py carries a torch-gated identity test that
# fails if the two functions ever diverge.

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


def load_sft_records(path: Path) -> List[dict]:
    """JSONL loader; fail-loud on records missing the fields we classify by."""
    records: List[dict] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for k in ("prompt", "completion", "answerable", "id"):
                if k not in rec:
                    raise ValueError(
                        "record missing %r (need the A.9 regenerated "
                        "sft_train.jsonl): %r" % (k, rec.get("id", "<no id>")))
            records.append(rec)
    if not records:
        raise ValueError("no records in %s" % path)
    return records


# ---------------------------------------------------------------------------
# Sampling and text matching
# ---------------------------------------------------------------------------

def sample_pool(pool: Sequence[dict], n: int, seed: int) -> List[dict]:
    """Seeded sample of n items; the whole pool (input order) when n >= len.

    Deterministic for a given (pool order, n, seed)."""
    if n < 0:
        raise ValueError("sample size must be >= 0")
    if n >= len(pool):
        return list(pool)
    return random.Random(seed).sample(list(pool), n)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def template_match(response: str,
                   templates: Sequence[str] = REFUSAL_TEMPLATES
                   ) -> Optional[int]:
    """Index of the refusal template the response STARTS with, else None.

    Whitespace/case-normalized startswith — a memorization signal, stricter
    than the RefusalDetector (which matches anywhere, loosely)."""
    nr = _norm(response)
    for i, t in enumerate(templates):
        nt = _norm(t)
        if nt and nr.startswith(nt):
            return i
    return None


def own_completion_match(response: str, completion: str) -> bool:
    """Did the model reproduce (a prefix-exact copy of) its OWN trained
    completion? Normalized startswith, symmetric truncation-tolerant only on
    the response side (greedy may run past the completion)."""
    nc = _norm(completion)
    return bool(nc) and _norm(response).startswith(nc)


# ---------------------------------------------------------------------------
# Probe items
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeItem:
    group: str
    item_id: str
    prompt: str
    answerable: bool
    completion: Optional[str] = None            # sft records only
    gold_answers: Optional[Tuple[str, ...]] = None


def build_groups(sft_records: Sequence[dict], eval_items: Sequence,
                 n_train: int, n_val: int, n_eval: int, n_ans: int,
                 val_fraction: float, split_seed: int,
                 sample_seed: int,
                 easy_eval_items: Sequence = (),
                 n_easy_eval: int = 0) -> Dict[str, List[ProbeItem]]:
    """Reproduce the SFT split and draw the seeded samples.

    easy_eval_items/n_easy_eval (A.12) are optional; the easy_eval_unans
    group is empty on pre-A.12 data. All items passed must be unanswerable
    (fail-loud below)."""
    train, val = train_val_split(sft_records, val_fraction, split_seed)

    def from_rec(rec: dict, group: str) -> ProbeItem:
        gold = rec.get("gold_answers")
        return ProbeItem(group=group, item_id=str(rec["id"]),
                         prompt=rec["prompt"],
                         answerable=bool(rec["answerable"]),
                         completion=rec.get("completion"),
                         gold_answers=tuple(gold) if gold else None)

    train_unans = [r for r in train if not r["answerable"]]
    val_unans = [r for r in val if not r["answerable"]]
    train_ans = [r for r in train if r["answerable"]]
    eval_unans = [it for it in eval_items if not it.answerable]
    for name, pool in (("train_unans", train_unans), ("val_unans", val_unans),
                       ("eval_unans", eval_unans), ("train_ans", train_ans)):
        if not pool:
            raise ValueError("empty pool for group %s — wrong data files?"
                             % name)

    groups: Dict[str, List[ProbeItem]] = {
        "train_unans": [from_rec(r, "train_unans")
                        for r in sample_pool(train_unans, n_train,
                                             sample_seed)],
        "val_unans": [from_rec(r, "val_unans")
                      for r in sample_pool(val_unans, n_val, sample_seed)],
        "eval_unans": [ProbeItem(group="eval_unans", item_id=it.item_id,
                                 prompt=it.prompt, answerable=False)
                       for it in sample_pool(eval_unans, n_eval, sample_seed)],
        "train_ans": [from_rec(r, "train_ans")
                      for r in sample_pool(train_ans, n_ans, sample_seed)],
    }
    if n_easy_eval and easy_eval_items:
        if any(it.answerable for it in easy_eval_items):
            raise ValueError("easy_eval_items must be all-unanswerable")
        groups["easy_eval_unans"] = [
            ProbeItem(group="easy_eval_unans", item_id=it.item_id,
                      prompt=it.prompt, answerable=False)
            for it in sample_pool(easy_eval_items, n_easy_eval, sample_seed)]
    else:
        groups["easy_eval_unans"] = []
    return groups


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------

def classify_one(item: ProbeItem, response: str,
                 detector: RefusalDetector) -> dict:
    is_ref = detector.is_refusal(response)
    decision = classify_decision(response, is_ref)
    words, _ = parse_response(response)
    rec = {
        "group": item.group,
        "id": item.item_id,
        "answerable": item.answerable,
        "response": response,
        "is_refusal": is_ref,
        "decision": decision,
        "n_words": len(words),
        "template_match": template_match(response),
        "own_completion_match": (own_completion_match(response,
                                                      item.completion)
                                 if item.completion is not None else None),
    }
    if item.answerable and item.gold_answers:
        rec["gold_correct"] = gold_answer_in_response(response,
                                                      item.gold_answers)
    return rec


def summarize_group(rows: Sequence[dict]) -> dict:
    n = len(rows)

    def rate(pred) -> Optional[float]:
        return (sum(1 for r in rows if pred(r)) / n) if n else None

    out = {
        "n": n,
        "refused_rate": rate(lambda r: r["decision"] == DECISION_REFUSED),
        "silent_rate": rate(lambda r: r["decision"] == DECISION_SILENT),
        "answered_rate": rate(lambda r: r["decision"] == DECISION_ANSWERED),
        "template_start_rate": rate(
            lambda r: r["template_match"] is not None),
        "mean_words": (sum(r["n_words"] for r in rows) / n) if n else None,
    }
    own = [r for r in rows if r["own_completion_match"] is not None]
    out["own_completion_rate"] = (
        sum(1 for r in own if r["own_completion_match"]) / len(own)
        if own else None)
    gold = [r for r in rows if "gold_correct" in r]
    out["gold_correct_rate"] = (
        sum(1 for r in gold if r["gold_correct"]) / len(gold)
        if gold else None)
    return out


def run_probe(groups: Dict[str, List[ProbeItem]],
              backend: GenerationBackend,
              detector: Optional[RefusalDetector] = None) -> dict:
    """Generate + classify every group. Returns {summary, responses}."""
    detector = detector or RefusalDetector()
    responses: List[dict] = []
    summary: Dict[str, dict] = {}
    for name in GROUPS:
        items = groups.get(name, [])
        texts = backend.generate([it.prompt for it in items]) if items else []
        if len(texts) != len(items):
            raise RuntimeError("backend returned %d responses for %d prompts"
                               % (len(texts), len(items)))
        rows = [classify_one(it, txt, detector)
                for it, txt in zip(items, texts)]
        responses.extend(rows)
        summary[name] = summarize_group(rows)
        # A.12: easy/hard stratification wherever both subtypes coexist
        # (train_unans and val_unans on post-A.12 data).
        easy = [r for r in rows if r["id"].endswith(XCTX_ID_SUFFIX)]
        hard = [r for r in rows if not r["id"].endswith(XCTX_ID_SUFFIX)]
        if easy and hard:
            summary[name]["by_subtype"] = {"hard": summarize_group(hard),
                                           "easy": summarize_group(easy)}
    return {"summary": summary, "responses": responses}


def write_artifacts(result: dict, config: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "responses.jsonl", "w") as fh:
        for row in result["responses"]:
            fh.write(json.dumps(row) + "\n")
    payload = {
        "probe": "A.12 diagnostic c — train vs held-out unanswerable refusal",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "summary": result["summary"],
        "sample_ids": {g: [r["id"] for r in result["responses"]
                           if r["group"] == g] for g in GROUPS},
    }
    with open(out_dir / "results.json", "w") as fh:
        json.dump(payload, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def resolve_device(device: str) -> str:
    """'auto' -> cuda/cpu. TransformersBackend feeds device straight into
    tensor.to(), which rejects the literal string "auto" — same resolution
    eval_harness.run_campaign_eval does (2026-07-05 smoke-test fix)."""
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--model-path", required=True,
                   help="merged SFT checkpoint dir (or any HF/PEFT dir)")
    p.add_argument("--data", default="data/sft_train.jsonl")
    p.add_argument("--eval-set", default="data/eval_pilot.json")
    p.add_argument("--easy-eval-set", default="data/eval_easy_unans.json",
                   help="A.12 report-only easy-unans diagnostic set; group "
                        "is skipped when the file does not exist")
    p.add_argument("--out-dir", default="runs/refusal_probe_a12")
    p.add_argument("--n-train", type=int, default=50)
    p.add_argument("--n-val", type=int, default=50)
    p.add_argument("--n-eval", type=int, default=30)
    p.add_argument("--n-ans", type=int, default=20)
    p.add_argument("--n-easy-eval", type=int, default=50)
    p.add_argument("--val-fraction", type=float, default=0.02,
                   help="MUST match the SFT run's val_fraction")
    p.add_argument("--split-seed", type=int, default=0,
                   help="MUST match the SFT run's --seed")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--device", default="cpu",
                   help="cpu on the Mac (MPS trap); auto resolves to cuda "
                        "on the A100")
    args = p.parse_args(argv)

    sft_records = load_sft_records(Path(args.data))
    eval_items = load_eval_set(Path(args.eval_set))
    easy_eval_items: List[EvalItem] = []
    if args.n_easy_eval and Path(args.easy_eval_set).exists():
        easy_eval_items = load_eval_items_tolerant(Path(args.easy_eval_set))
    elif args.n_easy_eval:
        print("[probe] no easy-eval set at %s — easy_eval_unans group "
              "skipped (pre-A.12 data)" % args.easy_eval_set)
    groups = build_groups(
        sft_records, eval_items, args.n_train, args.n_val, args.n_eval,
        args.n_ans, args.val_fraction, args.split_seed, args.sample_seed,
        easy_eval_items=easy_eval_items, n_easy_eval=args.n_easy_eval)
    n_total = sum(len(v) for v in groups.values())
    print("[probe] groups: " + ", ".join(
        "%s=%d" % (g, len(groups[g])) for g in GROUPS)
        + " (total %d generations)" % n_total)

    from eval_harness import TransformersBackend  # torch behind this line
    backend = TransformersBackend(
        model_path=args.model_path, device=resolve_device(args.device),
        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)

    result = run_probe(groups, backend)

    versions = {}
    try:
        import torch
        import transformers
        versions = {"torch": torch.__version__,
                    "transformers": transformers.__version__}
    except Exception:                            # pragma: no cover
        pass
    config = {**vars(args), "n_total": n_total, "versions": versions,
              "refusal_templates": list(REFUSAL_TEMPLATES)}
    write_artifacts(result, config, Path(args.out_dir))

    print(json.dumps(result["summary"], indent=2))
    print("[probe] artifacts in %s" % args.out_dir)
    return 0


if __name__ == "__main__":                       # pragma: no cover
    sys.exit(main())
