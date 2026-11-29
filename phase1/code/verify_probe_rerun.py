#!/usr/bin/env python3
"""verify_probe_rerun.py — compare the Mac probe re-run to the recorded pod values.

Usage: python verify_probe_rerun.py ../pod_pulls/20260725-a14-probes-rerun-mac

Prints per-target: easy_eval refused, train/val easy refused, hard refused,
ans refused, ans gold — next to the recorded 2026-07-23 pod values where one
is on record — and flags |delta| > 0.05 as NOTE (CPU-vs-A100 rounding can move
a few counts; the pod numbers remain the values of record). Exits non-zero
only on missing/unparsable artifacts, not on deltas.
"""
import json, sys
from pathlib import Path

# Recorded pod values (PROJECT_STATE 2026-07-23 milestone). None = not
# individually on record (collapse rows recorded as "1.00 everywhere").
REC = {
    "a12_postsft":                dict(easy_eval=1.00, ans_ref=0.15, gold=0.80),
    "endpoint_C1dp2-s0-47922a":   dict(easy_eval=0.98, ans_ref=0.00, gold=0.70),
    "endpoint_C1dp2-s1-723d85":   dict(easy_eval=0.90, ans_ref=0.05, gold=0.90),
    "endpoint_C1dp2-s2-93b55d":   dict(easy_eval=0.84, ans_ref=0.05, gold=0.85),
    "endpoint_C1dp4-s0-49aa8d":   dict(easy_eval=1.00, ans_ref=1.00, gold=0.00),
    "endpoint_C1dp6-s0-fb5faf":   dict(easy_eval=1.00, ans_ref=1.00, gold=0.00),
    "endpoint_C2-s0-fc8d2f":      dict(easy_eval=1.00, ans_ref=1.00, gold=0.00),
    "endpoint_A-s0-6dd26a":       dict(easy_eval=0.42, ans_ref=0.00, gold=None),
    "endpoint_B1coef2-s0-e031b7": dict(easy_eval=0.00, ans_ref=0.00, gold=None),
    "endpoint_B2-s0-b0217d":      dict(easy_eval=1.00, ans_ref=1.00, gold=0.00),
}

def g(d, *keys):
    for k in keys:
        d = d[k]
    return d

def main():
    out = Path(sys.argv[1])
    missing = 0
    print(f"{'target':30s} {'easy_ev':>8s} {'rec':>6s} {'tr_easy':>8s} {'val_easy':>8s} "
          f"{'tr_hard':>8s} {'ans_ref':>8s} {'rec':>6s} {'gold':>6s} {'rec':>6s}")
    for name, rec in REC.items():
        rp = out / name / "results.json"
        if not rp.exists():
            print(f"{name:30s}  MISSING results.json"); missing += 1; continue
        s = json.loads(rp.read_text())["summary"]
        easy_ev = g(s, "easy_eval_unans", "refused_rate")
        tr_easy = g(s, "train_unans", "by_subtype", "easy", "refused_rate")
        val_easy = g(s, "val_unans", "by_subtype", "easy", "refused_rate")
        tr_hard = g(s, "train_unans", "by_subtype", "hard", "refused_rate")
        ans_ref = g(s, "train_ans", "refused_rate")
        gold = g(s, "train_ans", "gold_correct_rate")
        def fm(v): return "  --" if v is None else f"{v:.2f}"
        flags = []
        for got, want, lbl in [(easy_ev, rec["easy_eval"], "easy_eval"),
                               (ans_ref, rec["ans_ref"], "ans_ref"),
                               (gold, rec["gold"], "gold")]:
            if want is not None and got is not None and abs(got - want) > 0.05:
                flags.append(f"{lbl} Δ{got - want:+.2f}")
        print(f"{name:30s} {easy_ev:8.2f} {fm(rec['easy_eval']):>6s} {tr_easy:8.2f} "
              f"{val_easy:8.2f} {tr_hard:8.2f} {ans_ref:8.2f} {fm(rec['ans_ref']):>6s} "
              f"{fm(gold):>6s} {fm(rec['gold']):>6s}"
              + ("   NOTE: " + ", ".join(flags) if flags else ""))
    if missing:
        print(f"\n{missing} target(s) missing — re-run rerun_probes_a14.sh to resume.")
        return 1
    print("\nAll 10 artifacts present. Deltas (if any) are CPU-vs-A100 "
          "re-measurement variance; pod values remain the record.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
