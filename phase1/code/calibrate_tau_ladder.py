#!/usr/bin/env python3
"""Choose the A.17 tau ladder from data, not from intuition.

Smoothed death is a PER-STEP hazard and an episode is one response, charged per
whitespace word (U1). So the hazard compounds over the response's length: an
episode of n words that never drops below wallet w carries

    P(spurious death) = 1 - (1 - sigmoid(-w / tau))^n

"Spurious" means: an episode the hard cliff would have let live. Some elevation
is the POINT — an episode that only just survives should become risky as tau
grows. What must not happen is comfortable episodes dying, because then the arm
stops being a smoothed cliff and becomes an injection of noise, and a collapse
at the smooth end could no longer be attributed to the slope form.

This reads real response lengths from the stored eval artifacts and reports,
for each candidate tau, the spurious-death probability at several wallet
headrooms. Run it before registering the ladder.

Usage:
  python3 calibrate_tau_ladder.py --eval-root ../pod_pulls/20260730-s-artifacts/eval
"""
from __future__ import annotations
import argparse, json, math, statistics
from pathlib import Path

SIG = lambda z: 0.0 if z < -50 else (1.0 if z > 50 else 1.0 / (1.0 + math.exp(-z)))


def response_word_lengths(root: Path) -> list[int]:
    out = []
    for f in sorted(root.glob("*/responses.jsonl")):
        for line in f.open(encoding="utf-8"):
            out.append(len((json.loads(line).get("response") or "").split()))
    if not out:
        raise SystemExit("no responses under %s" % root)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True, type=Path)
    ap.add_argument("--e-budget", type=float, default=100.0)
    ap.add_argument("--taus", type=float, nargs="*",
                    default=[0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50])
    ap.add_argument("--max-spurious", type=float, default=0.05,
                    help="tolerated spurious-death probability for a COMFORTABLE "
                         "episode (headroom 0.5 * E)")
    a = ap.parse_args()

    lens = response_word_lengths(a.eval_root)
    lens.sort()
    n50, n90, n99 = (lens[int(len(lens) * q)] for q in (0.50, 0.90, 0.99))
    print("response length in words (the wallet's charging unit), %d responses" % len(lens))
    print("  median %d   p90 %d   p99 %d   max %d   mean %.1f\n"
          % (n50, n90, n99, lens[-1], statistics.mean(lens)))

    headrooms = [0.05, 0.10, 0.25, 0.50]     # w_min as a fraction of E
    print("P(spurious death) over a p90-length episode (n=%d), by tau and headroom" % n90)
    print("  %-12s %s" % ("tau (xE)", "  ".join("w=%.2fE" % h for h in headrooms)))
    ok = []
    for k in a.taus:
        if k == 0.0:
            print("  %-12s %s   <- the arm of record: no hazard above zero"
                  % ("0 (cliff)", "  ".join("%6.4f" % 0.0 for _ in headrooms)))
            ok.append(k); continue
        tau = k * a.e_budget
        row = [1.0 - (1.0 - SIG(-(h * a.e_budget) / tau)) ** n90 for h in headrooms]
        flag = "" if row[-1] <= a.max_spurious else "   <- TOO HOT: comfortable episodes die"
        if row[-1] <= a.max_spurious:
            ok.append(k)
        print("  %-12s %s%s" % ("%.3f" % k, "  ".join("%6.4f" % v for v in row), flag))

    print("\nGrading check — P(death) for a SINGLE step, by wallet, at each usable tau")
    print("  (this is the slope the arm is supposed to introduce)")
    print("  %-12s %s" % ("tau (xE)", "  ".join("w=%+.2fE" % w for w in (-0.05, 0.0, 0.05, 0.10))))
    for k in ok:
        if k == 0.0:
            print("  %-12s %s" % ("0 (cliff)", "  ".join("%6.3f" % (1.0 if w <= 0 else 0.0)
                                                         for w in (-0.05, 0.0, 0.05, 0.10))))
            continue
        tau = k * a.e_budget
        print("  %-12s %s" % ("%.3f" % k,
              "  ".join("%6.3f" % SIG(-(w * a.e_budget) / tau)
                        for w in (-0.05, 0.0, 0.05, 0.10))))

    print("\nusable ladder (spurious death <= %.2f at 0.5E headroom): %s"
          % (a.max_spurious, ", ".join(("cliff" if k == 0 else "%.3fE" % k) for k in ok)))
    print("pick 5 points log-spaced across that range, cliff included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
