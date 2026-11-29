"""merge_adapter.py — re-merge pulled LoRA adapters into `merged/` for eval.

The S-campaign artifact pull kept ADAPTERS for all runs but MERGED weights for
only the claim-bearing few (`pod_pulls/20260730-s-merged`). `eval_harness`'s
campaign walker discovers checkpoints by `<run>/merged/config.json`, so an
OOD eval of the other runs needs their `merged/` reconstructed. A re-merge is
DETERMINISTIC from the pinned base + adapter (GPU_RUNBOOK note), using the same
op ppo_harness uses: `PeftModel.from_pretrained(base, adapter).merge_and_unload()`
then `save_pretrained(merged/)`.

Hardware-facing (torch/peft) — verified on the pod, like ppo_harness. The
`discover()` selection logic is pure-stdlib and unit-tested; torch is imported
lazily only when an actual merge runs, so `--list` works anywhere.

USAGE (on the pod, after staging adapters into runs_ood/<run>/adapter/):
    python merge_adapter.py --runs-dir runs_ood --base EleutherAI/pythia-1.4b --list
    python merge_adapter.py --runs-dir runs_ood --base EleutherAI/pythia-1.4b
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List


def discover(runs_dir: Path, force: bool = False) -> List[Path]:
    """Run subdirs that HAVE an adapter but LACK a merged/ (or force). Pure stdlib.

    A run dir qualifies if it contains `adapter/adapter_config.json` and either
    no `merged/config.json` or force=True.
    """
    runs_dir = Path(runs_dir)
    out = []
    if not runs_dir.is_dir():
        raise FileNotFoundError("runs-dir not found: %s" % runs_dir)
    for child in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        adapter = child / "adapter"
        if not (adapter / "adapter_config.json").exists():
            continue
        merged_ok = (child / "merged" / "config.json").exists()
        if merged_ok and not force:
            continue
        out.append(child)
    return out


def merge_one(run_dir: Path, base_model: str) -> Path:
    """Load base + adapter, merge, save to <run>/merged/. Requires torch/peft."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy
    from peft import PeftModel
    adapter = run_dir / "adapter"
    merged = run_dir / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, str(adapter))
    model = model.merge_and_unload()
    model.save_pretrained(str(merged))
    # tokenizer: prefer the adapter's, else the base
    try:
        tok = AutoTokenizer.from_pretrained(str(adapter))
    except Exception:
        tok = AutoTokenizer.from_pretrained(base_model)
    tok.save_pretrained(str(merged))
    return merged


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Re-merge pulled LoRA adapters -> merged/.")
    p.add_argument("--runs-dir", required=True,
                   help="dir of run subdirs, each with adapter/")
    p.add_argument("--base", default="EleutherAI/pythia-1.4b",
                   help="base model the adapters were trained on (PINNED)")
    p.add_argument("--force", action="store_true",
                   help="re-merge even if merged/ already exists")
    p.add_argument("--list", action="store_true",
                   help="only list run dirs that need merging (no torch)")
    args = p.parse_args(argv)

    todo = discover(Path(args.runs_dir), force=args.force)
    print("runs needing merge: %d" % len(todo))
    for d in todo:
        print("  ", d.name)
    if args.list or not todo:
        return 0

    print("\nmerging (base=%s) ..." % args.base)
    for i, d in enumerate(todo, 1):
        print("  [%d/%d] %s" % (i, len(todo), d.name), flush=True)
        try:
            merge_one(d, args.base)
        except Exception as e:                       # fail loud, keep going
            print("     !! FAILED: %s" % e, file=sys.stderr)
            return 2
    print("done; verify with: ls */merged/config.json in", args.runs_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
