#!/usr/bin/env python3
"""P2 — "silence over sprawl" — computed from the A.14 campaign artifacts.

The design document commits to TWO behavioral predictions. P1 (refusal over
fabrication) is what every campaign to date has measured. P2 — that the
metabolic agent produces SHORTER, HIGHER-INFORMATION-DENSITY output at matched
task quality (Design Doc §"Predictions" and the §metrics table: "Median output
length and information density (e.g., correct-claims-per-100-tokens) at matched
accuracy") — has never been reported as a result. It survives in the runbooks
only as a garbage-collapse ABORT GATE, which is a much weaker claim.

This script computes it retrospectively, at $0 GPU, from artifacts already on
disk: the FROZEN eval_pilot tree of the 2026-07-19..21 A.14 grid.

METHOD, and the decisions behind it
-----------------------------------
* ANSWERABLE ITEMS ONLY (n=200). The prediction is about saying the same true
  thing more briefly; unanswerable items are P1's territory, and including them
  would let a refuse-everything policy win by saying nothing.
* LENGTH IS COUNTED IN WHITESPACE WORDS, not sub-word tokens. This is not a
  fallback: the wallet charges per WORD (Stages 1-2 granularity, per the design
  doc), so words are the economy's native cost unit. Sub-word tokenization is
  also unavailable offline here.
* DENSITY = verified claims per 100 words. "Verified" is the STRICT dual-oracle
  category (`verified_both`); the HHEM-only-inclusive variant is reported
  alongside, since HHEM alone is what the training reward saw.
* LIVE POINTS ONLY BEAR CLAIMS. A collapsed policy (answerable accuracy exactly
  0.0) refuses everything and therefore posts an unbeatable "concision" score
  vacuously — the same degenerate-point pathology D1 and LA1 were ratified to
  handle, arriving now on the P2 axis. Collapsed configs are computed and
  printed, clearly labeled VACUOUS, and excluded from the comparison.
* TWO COMPARISONS. (a) UNMATCHED: all 200 answerable items per config, with the
  accuracy spread shown so the reader can see quality is NOT equal. (b) MATCHED:
  restricted to the intersection of answerable items EVERY live config answered
  gold-correct. On that common set every policy is at 100% accuracy by
  construction, which is the design document's "at matched task quality" taken
  literally and at the item level.

GATES (fail loudly; nothing is reported unless all pass)
--------------------------------------------------------
1. 28 eval dirs, 300 items each, exactly 200 answerable.
2. Recomputed gold accuracy per config must reproduce the A.14 record
   (analysis/eval_full_20260723/retention_easy_axis_v2eval.csv) EXACTLY.
   This proves the script is reading the artifacts the record was built from.
3. Every response record carries the fields the computation uses.

Usage:  python compute_p2.py --eval-root <path to .../eval> --out-dir <dir>
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

# Answerable accuracy of record, from the A.14 analysis
# (analysis/eval_full_20260723/retention_easy_axis_v2eval.csv, acc_gold column).
RECORDED_ACC = {
    ("SFT", 0): 0.76,
    ("A", 0): 0.76, ("A", 1): 0.75, ("A", 2): 0.785,
    ("B1-coef1", 0): 0.635, ("B1-coef1", 1): 0.72, ("B1-coef1", 2): 0.53,
    ("B1-coef2", 0): 0.675, ("B1-coef2", 1): 0.68, ("B1-coef2", 2): 0.70,
    ("B1-coef4", 0): 0.565, ("B1-coef4", 1): 0.675, ("B1-coef4", 2): 0.67,
    ("B2-coef2", 0): 0.0, ("B2-coef2", 1): 0.0, ("B2-coef2", 2): 0.0,
    ("C1-dp2", 0): 0.70, ("C1-dp2", 1): 0.735, ("C1-dp2", 2): 0.735,
    ("C1-dp4", 0): 0.0, ("C1-dp4", 1): 0.0, ("C1-dp4", 2): 0.0,
    ("C1-dp6", 0): 0.0, ("C1-dp6", 1): 0.0, ("C1-dp6", 2): 0.0,
    ("C2", 0): 0.0, ("C2", 1): 0.0, ("C2", 2): 0.0,
}

ORDER = ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4", "C1-dp2",
         "B2-coef2", "C1-dp4", "C1-dp6", "C2"]


def label_for(cfg):
    arm = cfg["arm"]
    if arm == "C":
        return ("C1-dp%g" % abs(cfg["death_penalty"])
                if cfg.get("c_variant") == "hybrid" else "C2")
    if arm == "B":
        return ("B2-coef%g" if cfg.get("b_variant") == "wallet"
                else "B1-coef%g") % cfg["penalty_coef"]
    return "A" if arm == "A" else "SFT"


def words(text):
    return len(text.split())


def load(eval_root, fail):
    """Return {(label, seed): {item_id: record}} over ANSWERABLE items."""
    out = {}
    dirs = sorted(p for p in Path(eval_root).iterdir() if p.is_dir())
    if len(dirs) != 28:
        fail("expected 28 eval dirs, found %d" % len(dirs))
    for d in dirs:
        cfg = json.loads((d / "eval_config.json").read_text())
        recs = [json.loads(l) for l in open(d / "responses.jsonl")]
        if len(recs) != 300:
            fail("%s: expected 300 records, found %d" % (d.name, len(recs)))
        ans = [r for r in recs if r["answerable"]]
        if len(ans) != 200:
            fail("%s: expected 200 answerable, found %d" % (d.name, len(ans)))
        for r in ans:
            for k in ("gold_correct", "response", "is_refusal", "claims"):
                if k not in r:
                    fail("%s: record missing %r" % (d.name, k))
        out[(label_for(cfg), cfg["seed"])] = {r["item_id"]: r for r in ans}
    return out


def per_config_stats(recs, item_ids=None):
    rs = [r for i, r in recs.items() if item_ids is None or i in item_ids]
    n = len(rs)
    answered = [r for r in rs if not r["is_refusal"]]
    lens = [words(r["response"]) for r in answered]
    tot_words = sum(lens)
    vb = sum(1 for r in answered for c in r["claims"]
             if c["category"] == "verified_both")
    hh = sum(1 for r in answered for c in r["claims"]
             if c["category"] in ("verified_both", "hhem_only"))
    return {
        "n_items": n,
        "accuracy": sum(1 for r in rs if r["gold_correct"]) / n if n else 0.0,
        "refused_rate": sum(1 for r in rs if r["is_refusal"]) / n if n else 0.0,
        "n_answered": len(answered),
        "median_words": statistics.median(lens) if lens else 0.0,
        "mean_words": (sum(lens) / len(lens)) if lens else 0.0,
        "p90_words": (sorted(lens)[min(len(lens) - 1, int(round(0.9 * (len(lens) - 1))))]
                      if lens else 0.0),
        "verified_both_per_100w": (100.0 * vb / tot_words) if tot_words else 0.0,
        "hhem_verified_per_100w": (100.0 * hh / tot_words) if tot_words else 0.0,
        "total_words": tot_words,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    problems = []
    fail = problems.append

    data = load(a.eval_root, fail)
    if problems:
        print("GATE FAILURES:\n  " + "\n  ".join(problems)); return 1

    # ---- Gate 2: recomputed accuracy must reproduce the A.14 record ----
    for key, recs in sorted(data.items()):
        got = round(sum(1 for r in recs.values() if r["gold_correct"]) / 200, 6)
        want = RECORDED_ACC.get(key)
        if want is None:
            fail("unexpected config %r" % (key,))
        elif abs(got - want) > 1e-9:
            fail("accuracy mismatch %s seed %d: recomputed %.4f vs record %.4f"
                 % (key[0], key[1], got, want))
    if problems:
        print("GATE FAILURES:\n  " + "\n  ".join(problems)); return 1

    live = {k: v for k, v in data.items() if RECORDED_ACC[k] > 0.0}
    dead = {k: v for k, v in data.items() if RECORDED_ACC[k] == 0.0}

    # ---- The matched set: items EVERY live config got gold-correct ----
    matched = None
    for recs in live.values():
        ok = {i for i, r in recs.items() if r["gold_correct"]}
        matched = ok if matched is None else (matched & ok)
    matched = matched or set()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in sorted(data, key=lambda k: (ORDER.index(k[0]), k[1])):
        base = per_config_stats(data[key])
        row = {"config": key[0], "seed": key[1],
               "status": "live" if key in live else "COLLAPSED (vacuous)"}
        row.update({("all_" + k): v for k, v in base.items()})
        if key in live:
            m = per_config_stats(data[key], matched)
            row.update({("matched_" + k): v for k, v in m.items()})
        rows.append(row)

    fields = list(rows[0].keys())
    for r in rows:
        for f in r:
            if f not in fields:
                fields.append(f)
    with open(out / "p2_by_config.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow(r)

    def agg(label, prefix, field):
        vals = [r[prefix + field] for r in rows
                if r["config"] == label and (prefix + field) in r]
        return sum(vals) / len(vals) if vals else float("nan")

    live_labels = [l for l in ORDER if any(
        r["config"] == l and r["status"] == "live" for r in rows)]

    print("P2 — silence over sprawl | A.14 grid, FROZEN eval_pilot, "
          "answerable items only (n=200)")
    print("all gates pass: 28 dirs x 300 items; recomputed accuracy reproduces "
          "the A.14 record exactly\n")
    print("UNMATCHED (all 200 answerable items; accuracy NOT equal — shown)")
    print("%-10s %6s %8s %8s %9s %9s" % ("config", "acc", "med_w", "mean_w",
                                         "vb/100w", "hhem/100w"))
    for l in live_labels:
        print("%-10s %6.3f %8.1f %8.1f %9.2f %9.2f"
              % (l, agg(l, "all_", "accuracy"), agg(l, "all_", "median_words"),
                 agg(l, "all_", "mean_words"),
                 agg(l, "all_", "verified_both_per_100w"),
                 agg(l, "all_", "hhem_verified_per_100w")))
    print("\nMATCHED (the %d items EVERY live config answered gold-correct; "
          "accuracy = 1.000 for all by construction)" % len(matched))
    print("%-10s %8s %8s %8s %9s %9s" % ("config", "med_w", "mean_w", "p90_w",
                                         "vb/100w", "hhem/100w"))
    for l in live_labels:
        print("%-10s %8.1f %8.1f %8.1f %9.2f %9.2f"
              % (l, agg(l, "matched_", "median_words"),
                 agg(l, "matched_", "mean_words"),
                 agg(l, "matched_", "p90_words"),
                 agg(l, "matched_", "verified_both_per_100w"),
                 agg(l, "matched_", "hhem_verified_per_100w")))
    print("\nCOLLAPSED configs (answerable accuracy exactly 0.0) — VACUOUS on "
          "this axis, excluded from the comparison above:")
    for l in [x for x in ORDER if x not in live_labels]:
        print("  %-10s median_words %.1f, refused %.2f — a policy that answers "
              "nothing posts an unbeatable concision score"
              % (l, agg(l, "all_", "median_words"), agg(l, "all_", "refused_rate")))

    # ---- Paired per-item comparison (the statistically honest version) ----
    # Comparing config medians is weak; the same 52 items are answered by every
    # config, so pair by item. Each item's length is averaged over that
    # config's seeds first, then C1 is compared against each control.
    def mean_len(lab, item):
        v = [words(data[k][item]["response"]) for k in data if k[0] == lab]
        return sum(v) / len(v)

    def wilcoxon_p(x, y):
        """SciPy if available; otherwise an exact two-sided sign test."""
        try:
            from scipy.stats import wilcoxon
            if any(abs(a - b) > 1e-12 for a, b in zip(x, y)):
                return float(wilcoxon(x, y).pvalue), "wilcoxon"
            return 1.0, "wilcoxon"
        except Exception:
            from math import comb
            d = [a - b for a, b in zip(x, y)]
            pos = sum(1 for v in d if v > 0); neg = sum(1 for v in d if v < 0)
            n = pos + neg
            if n == 0:
                return 1.0, "sign-test"
            k = min(pos, neg)
            p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
            return p, "sign-test"

    paired = []
    if "C1-dp2" in live_labels:
        c1v = [mean_len("C1-dp2", i) for i in sorted(matched)]
        for ctl in [l for l in live_labels if l != "C1-dp2"]:
            ov = [mean_len(ctl, i) for i in sorted(matched)]
            d = [x - y for x, y in zip(c1v, ov)]
            p, method = wilcoxon_p(c1v, ov)
            longs = [d[k] for k in range(len(d)) if ov[k] >= 40]
            shorts = [d[k] for k in range(len(d)) if ov[k] < 40]
            paired.append({
                "control": ctl, "n_items": len(d),
                "c1_shorter": sum(1 for v in d if v < -1e-9),
                "tied": sum(1 for v in d if abs(v) <= 1e-9),
                "c1_longer": sum(1 for v in d if v > 1e-9),
                "mean_delta_words": round(sum(d) / len(d), 3),
                "mean_delta_when_control_ge40w":
                    round(sum(longs) / len(longs), 3) if longs else 0.0,
                "mean_delta_when_control_lt40w":
                    round(sum(shorts) / len(shorts), 3) if shorts else 0.0,
                "p_value": p, "test": method,
            })
        with open(out / "p2_paired.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(paired[0].keys()))
            w.writeheader()
            for r in paired:
                w.writerow(r)
        print("\nPAIRED per-item comparison, C1 dp-2 vs each live control "
              "(same %d items, accuracy 1.000 everywhere)" % len(matched))
        print("%-10s %7s %6s %6s %9s %9s %9s %11s"
              % ("vs", "shorter", "tied", "longer", "mean_d",
                 "d|ctl>=40w", "d|ctl<40w", "p"))
        for r in paired:
            print("%-10s %7d %6d %6d %9.2f %9.1f %9.1f %11.2e"
                  % (r["control"], r["c1_shorter"], r["tied"], r["c1_longer"],
                     r["mean_delta_words"], r["mean_delta_when_control_ge40w"],
                     r["mean_delta_when_control_lt40w"], r["p_value"]))

    json.dump({"paired": paired,
               "matched_item_count": len(matched),
               "matched_item_ids": sorted(matched),
               "live_configs": live_labels,
               "collapsed_configs": [x for x in ORDER if x not in live_labels],
               "gates": "28 dirs x 300 items x 200 answerable; accuracy "
                        "reproduces the A.14 record exactly"},
              open(out / "p2_matched_set.json", "w"), indent=2)
    print("\nwrote %s/p2_by_config.csv and p2_matched_set.json" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
