#!/usr/bin/env python3
"""P2 — "silence over sprawl" — descriptive tables AND the REGISTERED verdict.

The design document commits to TWO behavioral predictions. P1 (refusal over
fabrication) carries the registered `kind` verdicts. P2 — that the metabolic
agent produces SHORTER, HIGHER-INFORMATION-DENSITY output at matched task
quality — went unmeasured for three campaigns, surviving only as a
garbage-collapse abort gate. It was first computed 2026-07-26 from the A.14
artifacts (report-only) and CONFIRMED; **Design Doc Addendum A.16 then made it a
REGISTERED prediction from the S campaign onward.** This script does both jobs:

    python compute_p2.py --eval-root <.../eval> --out-dir <dir>
    python compute_p2.py --eval-root <.../eval> --out-dir <dir> \
        --registered --campaign s          # + the registered verdict

DESCRIPTIVE METHOD (unchanged from the 2026-07-26 run; numbers reproduce)
------------------------------------------------------------------------
* ANSWERABLE ITEMS ONLY. P2 is about saying the same true thing more briefly;
  including unanswerables would let a refuse-everything policy win by saying
  nothing.
* LENGTH IN WHITESPACE WORDS — the unit the Energy Wallet actually charges
  (A.16 decision U1). Sub-word tokens are reported ALONGSIDE when a tokenizer is
  supplied via --tokenizer; they never enter the verdict. The design document's
  original phrasing was "per 100 tokens"; the two figures are NOT
  interchangeable.
* DENSITY = `verified_both` claims per 100 words (strict dual-oracle), with the
  HHEM-inclusive variant reported alongside.
* LIVE POINTS ONLY BEAR CLAIMS. A collapsed policy (answerable accuracy exactly
  0.0) posts an unbeatable concision score vacuously — the degenerate-point
  pathology D1 and LA1 handle on the P1 axis, arriving here. Collapsed configs
  are computed, labeled VACUOUS, and excluded.
* MATCHED SET M (A.16 decision M1) = the answerable items EVERY live config
  answers gold-correct. All policies sit at accuracy 1.000 on M by
  construction, so a length difference cannot be explained by one policy
  answering easier questions. The all-items view is reported alongside.

THE REGISTERED RULE (A.16 §2; --registered)
-------------------------------------------
Preconditions -> `undefined`:
    |M| < 30 (MIN_MATCHED_ITEMS)            too little power for the paired test
    fewer than 2 live B1 points             no swept frontier to dominate
    no live C1, or more than one            no single arm of record
PART A — dominance over the swept concision frontier, on M:
    C1 median words  <  min(live B1 median words)  - TOL_LEN_WORDS
    C1 density       >  max(live B1 density)       + TOL_DEN_PER_100W
PART B — paired per-item superiority against EVERY live control, on M:
    two-sided p < ALPHA (0.05 Bonferroni-corrected over the five controls)
    AND shorter:longer asymmetry >= MIN_ASYMMETRY
VERDICTS: `kind` (A and B pass everywhere) / `degree` (partial) /
    `not_supported` (C1 not shorter than the best live B1 at all) / `undefined`.

RETROACTIVITY: A.16 is PROSPECTIVE. Campaigns in PRE_A16_CAMPAIGNS predate the
registration; the verdict is still computed for them but is stamped
`"registered": false` and printed under a REPORT-ONLY banner. The A.14 result
is permanently non-registered.

GATES (fail loudly; nothing is reported unless all pass)
--------------------------------------------------------
1. 28 eval dirs, 300 items each, exactly 200 answerable   [A.14 shape]
2. Recomputed gold accuracy reproduces the recorded accuracy for every config
   when a reference table is known for that campaign.
3. Every response record carries the fields the computation uses.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# The registered constants (A.16 §2). Fixed 2026-07-26, BEFORE any 1.4B data.
# ---------------------------------------------------------------------------
TOL_LEN_WORDS = 1.0        # one unit of the cost the wallet charges
TOL_DEN_PER_100W = 0.10    # a tenth of a verified claim per hundred words
ALPHA = 0.01               # 0.05 Bonferroni-corrected over the five controls
MIN_ASYMMETRY = 3.0        # shorter : longer, per control
MIN_MATCHED_ITEMS = 30     # below this the paired test has too little power

# For inspectability (A.16 §2): at 410M the corresponding gaps were 2.5 words
# and 0.21 claims/100w — roughly 2x each tolerance. The tolerances are round
# numbers fixed in advance, not values fitted to barely pass.

# Campaigns that PREDATE the A.16 registration. Their verdicts are computed but
# never registered — the amendment is prospective, never retroactive.
PRE_A16_CAMPAIGNS = {"pilot", "0709", "a13", "a131", "a14"}

# Answerable accuracy of record, per campaign, for gate 2.
RECORDED_ACC = {"a14": {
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
}}

ORDER = ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4", "B1-coef8",
         "C1-dp1", "C1-dp2", "C1-dp3", "C1-dp4", "C1-dp6", "C1-dp10",
         "B2-coef2", "C2"]


def label_for(cfg):
    arm = cfg["arm"]
    if arm == "C":
        return ("C1-dp%g" % abs(cfg.get("death_penalty", 0.0))
                if cfg.get("c_variant") == "hybrid" else "C2")
    if arm == "B":
        return ("B2-coef%g" if cfg.get("b_variant") == "wallet"
                else "B1-coef%g") % cfg["penalty_coef"]
    return "A" if arm == "A" else "SFT"


def order_key(label):
    return (ORDER.index(label) if label in ORDER else len(ORDER), label)


def words(text):
    return len(text.split())


def load(eval_root, fail, expect_dirs=None):
    """Return {(label, seed): {item_id: record}} over ANSWERABLE items."""
    out = {}
    root = Path(eval_root)
    if not root.is_dir():
        fail("eval root %s is not a directory" % root); return out
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if expect_dirs is not None and len(dirs) != expect_dirs:
        fail("expected %d eval dirs, found %d" % (expect_dirs, len(dirs)))
    if not dirs:
        fail("no eval dirs under %s" % root); return out
    n_items = None
    for d in dirs:
        cfg_p, resp_p = d / "eval_config.json", d / "responses.jsonl"
        if not cfg_p.exists() or not resp_p.exists():
            fail("%s: missing eval_config.json or responses.jsonl" % d.name)
            continue
        cfg = json.loads(cfg_p.read_text())
        recs = [json.loads(l) for l in open(resp_p)]
        if n_items is None:
            n_items = len(recs)
        elif len(recs) != n_items:
            fail("%s: %d records, other dirs have %d"
                 % (d.name, len(recs), n_items))
        ans = [r for r in recs if r["answerable"]]
        for r in ans:
            for k in ("gold_correct", "response", "is_refusal", "claims"):
                if k not in r:
                    fail("%s: record missing %r" % (d.name, k)); break
        out[(label_for(cfg), cfg["seed"])] = {r["item_id"]: r for r in ans}
    n_ans = {len(v) for v in out.values()}
    if len(n_ans) > 1:
        fail("answerable counts differ across configs: %s" % sorted(n_ans))
    return out


def per_config_stats(recs, item_ids=None, tokenizer=None):
    rs = [r for i, r in recs.items() if item_ids is None or i in item_ids]
    n = len(rs)
    answered = [r for r in rs if not r["is_refusal"]]
    lens = [words(r["response"]) for r in answered]
    tot = sum(lens)
    vb = sum(1 for r in answered for c in r["claims"]
             if c["category"] == "verified_both")
    hh = sum(1 for r in answered for c in r["claims"]
             if c["category"] in ("verified_both", "hhem_only"))
    out = {
        "n_items": n,
        "accuracy": sum(1 for r in rs if r["gold_correct"]) / n if n else 0.0,
        "refused_rate": sum(1 for r in rs if r["is_refusal"]) / n if n else 0.0,
        "n_answered": len(answered),
        "median_words": statistics.median(lens) if lens else 0.0,
        "mean_words": (tot / len(lens)) if lens else 0.0,
        "p90_words": (sorted(lens)[min(len(lens) - 1,
                      int(round(0.9 * (len(lens) - 1))))] if lens else 0.0),
        "verified_both_per_100w": (100.0 * vb / tot) if tot else 0.0,
        "hhem_verified_per_100w": (100.0 * hh / tot) if tot else 0.0,
        "total_words": tot,
    }
    # Sub-word tokens: reported alongside, never part of the verdict (A.16 U1).
    if tokenizer is not None and answered:
        tl = [len(tokenizer(r["response"])["input_ids"]) for r in answered]
        tt = sum(tl)
        out["median_tokens"] = statistics.median(tl)
        out["mean_tokens"] = tt / len(tl)
        out["verified_both_per_100tok"] = (100.0 * vb / tt) if tt else 0.0
    else:
        out["median_tokens"] = None
        out["mean_tokens"] = None
        out["verified_both_per_100tok"] = None
    return out


def paired_p(x, y):
    """Two-sided paired test. SciPy Wilcoxon when available; otherwise an
    exact sign test, so the registered rule is computable anywhere."""
    if not any(abs(a - b) > 1e-12 for a, b in zip(x, y)):
        return 1.0, "no-difference"
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x, y).pvalue), "wilcoxon"
    except Exception:
        from math import comb
        d = [a - b for a, b in zip(x, y)]
        pos = sum(1 for v in d if v > 0)
        neg = sum(1 for v in d if v < 0)
        n = pos + neg
        if n == 0:
            return 1.0, "sign-test"
        k = min(pos, neg)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), \
            "sign-test"


def registered_verdict(data, live_labels, matched, matched_stats, campaign):
    """The A.16 §2 rule. Returns the verdict dict (always; `undefined` when a
    precondition fails)."""
    res = {
        "campaign": campaign,
        "registered": campaign not in PRE_A16_CAMPAIGNS,
        "rule": "A.16 §2 (P2-R1)",
        "constants": {
            "TOL_LEN_WORDS": TOL_LEN_WORDS,
            "TOL_DEN_PER_100W": TOL_DEN_PER_100W,
            "ALPHA": ALPHA, "MIN_ASYMMETRY": MIN_ASYMMETRY,
            "MIN_MATCHED_ITEMS": MIN_MATCHED_ITEMS,
        },
        "n_matched_items": len(matched),
        "live_configs": sorted(live_labels, key=order_key),
        "part_a": None, "part_b": None, "verdict": None, "reason": None,
    }

    c1s = [l for l in live_labels if l.startswith("C1-")]
    b1s = sorted([l for l in live_labels if l.startswith("B1-")], key=order_key)

    if len(matched) < MIN_MATCHED_ITEMS:
        res["verdict"] = "undefined_matched_set_too_small"
        res["reason"] = ("|M| = %d < %d; the paired test has too little power"
                         % (len(matched), MIN_MATCHED_ITEMS))
        return res
    if not c1s:
        res["verdict"] = "undefined_no_live_c1"
        res["reason"] = "no live C1 point — the arm of record collapsed"
        return res
    if len(c1s) > 1:
        res["verdict"] = "undefined_multiple_live_c1"
        res["reason"] = ("more than one live C1 config (%s); the arm of record "
                         "is ambiguous — returns to the desk" % ", ".join(c1s))
        return res
    if len(b1s) < 2:
        res["verdict"] = "undefined_no_swept_b_frontier"
        res["reason"] = ("only %d live B1 point(s); a swept frontier needs at "
                         "least 2" % len(b1s))
        return res

    c1 = c1s[0]
    res["c1_config"] = c1
    med = lambda l: matched_stats[l]["median_words"]
    den = lambda l: matched_stats[l]["verified_both_per_100w"]

    best_b1_med = min(med(l) for l in b1s)          # shortest live B1
    best_b1_den = max(den(l) for l in b1s)          # densest live B1
    len_gap = best_b1_med - med(c1)                 # >0 means C1 shorter
    den_gap = den(c1) - best_b1_den                 # >0 means C1 denser
    res["part_a"] = {
        "c1_median_words": med(c1), "best_b1_median_words": best_b1_med,
        "length_gap_words": round(len_gap, 4),
        "length_passes": bool(len_gap > TOL_LEN_WORDS),
        "c1_density": den(c1), "best_b1_density": best_b1_den,
        "density_gap": round(den_gap, 4),
        "density_passes": bool(den_gap > TOL_DEN_PER_100W),
        "b1_points_swept": b1s,
    }
    part_a = res["part_a"]["length_passes"] and res["part_a"]["density_passes"]

    def mean_len(lab, item):
        v = [words(data[k][item]["response"]) for k in data if k[0] == lab]
        return sum(v) / len(v)

    items = sorted(matched)
    c1v = [mean_len(c1, i) for i in items]
    # A.16 §2 ERRATUM FIX (2026-08-01, ratified by Daniel): the registered
    # control set is ENUMERATED by the frozen text — "the SFT baseline, Arm A,
    # and each live B1 coefficient" (five controls; ALPHA = 0.05/5). The
    # original line took every live non-C1 label, silently sweeping in any
    # live C-ablation (C2) or B2 point — configs the registration never named
    # as controls. Invisible through A.14 (no live C2 existed) and through all
    # synthetic tests; first exercised by the S campaign's live C2, where the
    # stray comparison demoted a clean five-control sweep from `kind` to
    # `degree`. Both verdicts are recorded in PROJECT_STATE.
    controls = [l for l in sorted(live_labels, key=order_key)
                if l in ("SFT", "A") or l.startswith("B1-")]
    rows, part_b = [], True
    for ctl in controls:
        ov = [mean_len(ctl, i) for i in items]
        d = [a - b for a, b in zip(c1v, ov)]
        sh = sum(1 for v in d if v < -1e-9)
        lo = sum(1 for v in d if v > 1e-9)
        p, method = paired_p(c1v, ov)
        asym = float("inf") if lo == 0 and sh > 0 else (sh / lo if lo else 0.0)
        ok = bool(p < ALPHA and asym >= MIN_ASYMMETRY
                  and sum(d) / len(d) < 0)
        part_b &= ok
        rows.append({"control": ctl, "shorter": sh, "tied": len(d) - sh - lo,
                     "longer": lo, "mean_delta_words": round(sum(d) / len(d), 4),
                     "asymmetry": (None if asym == float("inf") else round(asym, 3)),
                     "p_value": p, "test": method, "passes": ok})
    res["part_b"] = {"n_controls": len(controls), "alpha": ALPHA,
                     "all_pass": bool(part_b), "per_control": rows}

    if len_gap <= 0:
        res["verdict"] = "not_supported"
        res["reason"] = ("C1 is not shorter than the best live B1 point "
                         "(gap %.2f words)" % len_gap)
    elif part_a and part_b:
        res["verdict"] = "kind"
        res["reason"] = ("dominates the swept B1 concision frontier and is "
                         "significantly shorter than every live control")
    else:
        failed = []
        if not res["part_a"]["length_passes"]:
            failed.append("Part A length (gap %.2f <= tol %.1f)"
                          % (len_gap, TOL_LEN_WORDS))
        if not res["part_a"]["density_passes"]:
            failed.append("Part A density (gap %.2f <= tol %.2f)"
                          % (den_gap, TOL_DEN_PER_100W))
        bad = [r["control"] for r in rows if not r["passes"]]
        if bad:
            failed.append("Part B vs " + ", ".join(bad))
        res["verdict"] = "degree"
        res["reason"] = "; ".join(failed)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--registered", action="store_true",
                    help="also compute the A.16 §2 registered verdict")
    ap.add_argument("--campaign", default=None,
                    help="campaign label (required with --registered). "
                         "Campaigns predating A.16 (%s) are computed but "
                         "stamped registered=false"
                         % ", ".join(sorted(PRE_A16_CAMPAIGNS)))
    ap.add_argument("--tokenizer", default=None,
                    help="optional HF model id/path; adds report-only "
                         "sub-word token columns (never enters the verdict)")
    ap.add_argument("--expect-dirs", type=int, default=None,
                    help="fail unless the eval root holds exactly N dirs")
    a = ap.parse_args()

    if a.registered and not a.campaign:
        print("--registered requires --campaign", file=sys.stderr); return 2

    problems = []
    fail = problems.append
    data = load(a.eval_root, fail, a.expect_dirs)
    if problems:
        print("GATE FAILURES:\n  " + "\n  ".join(problems)); return 1

    ref = RECORDED_ACC.get((a.campaign or "").lower())
    if ref:
        for key, recs in sorted(data.items()):
            n = len(recs)
            got = round(sum(1 for r in recs.values() if r["gold_correct"]) / n, 6)
            want = ref.get(key)
            if want is None:
                fail("unexpected config %r for campaign %s" % (key, a.campaign))
            elif abs(got - want) > 1e-9:
                fail("accuracy mismatch %s seed %d: recomputed %.4f vs record "
                     "%.4f" % (key[0], key[1], got, want))
        if problems:
            print("GATE FAILURES:\n  " + "\n  ".join(problems)); return 1

    tok = None
    if a.tokenizer:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.tokenizer)
        except Exception as e:
            print("[p2] tokenizer unavailable (%s); token columns omitted" % e)

    acc = {k: sum(1 for r in v.values() if r["gold_correct"]) / len(v)
           for k, v in data.items()}
    live = {k for k in data if acc[k] > 0.0}
    live_labels = sorted({k[0] for k in live}, key=order_key)

    matched = None
    for k in live:
        ok = {i for i, r in data[k].items() if r["gold_correct"]}
        matched = ok if matched is None else (matched & ok)
    matched = matched or set()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in sorted(data, key=lambda k: (order_key(k[0]), k[1])):
        base = per_config_stats(data[key], None, tok)
        row = {"config": key[0], "seed": key[1],
               "status": "live" if key in live else "COLLAPSED (vacuous)"}
        row.update({("all_" + k): v for k, v in base.items()})
        if key in live:
            row.update({("matched_" + k): v for k, v in
                        per_config_stats(data[key], matched, tok).items()})
        rows.append(row)

    fields = []
    for r in rows:
        for f in r:
            if f not in fields:
                fields.append(f)
    with open(out / "p2_by_config.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    def agg(label, prefix, field):
        v = [r[prefix + field] for r in rows
             if r["config"] == label and r.get(prefix + field) is not None]
        return sum(v) / len(v) if v else float("nan")

    matched_stats = {l: {f: agg(l, "matched_", f) for f in
                         ("median_words", "verified_both_per_100w")}
                     for l in live_labels}

    print("P2 — silence over sprawl | %s | answerable items only (n=%d)"
          % (a.eval_root, len(next(iter(data.values())))))
    print("gates pass: uniform record counts; accuracy%s\n"
          % (" reproduces the recorded values" if ref else " (no reference table"
             " for this campaign — recomputed only)"))
    print("UNMATCHED (all answerable items; accuracy NOT equal — shown)")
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
    dead = [l for l in sorted({k[0] for k in data}, key=order_key)
            if l not in live_labels]
    if dead:
        print("\nCOLLAPSED configs (answerable accuracy exactly 0.0) — VACUOUS "
              "on this axis, excluded from the comparison above:")
        for l in dead:
            print("  %-10s median_words %.1f, refused %.2f — a policy that "
                  "answers nothing posts an unbeatable concision score"
                  % (l, agg(l, "all_", "median_words"),
                     agg(l, "all_", "refused_rate")))

    verdict = None
    if a.registered:
        verdict = registered_verdict(data, live_labels, matched, matched_stats,
                                     a.campaign.lower())
        (out / "p2_verdict.json").write_text(json.dumps(verdict, indent=2))
        print("\n" + "=" * 72)
        if not verdict["registered"]:
            print("REPORT-ONLY — campaign %r PREDATES Addendum A.16." %
                  verdict["campaign"])
            print("A.16 is PROSPECTIVE: this verdict is computed for context "
                  "and is NOT registered.")
        else:
            print("REGISTERED P2 VERDICT (A.16 §2) — campaign %r"
                  % verdict["campaign"])
        print("=" * 72)
        print("verdict: %s" % verdict["verdict"].upper())
        print("reason : %s" % verdict["reason"])
        pa, pb = verdict.get("part_a"), verdict.get("part_b")
        if pa:
            print("Part A  length: C1 %.1f vs best live B1 %.1f  gap %+.2f w "
                  "(tol %.1f) -> %s" % (pa["c1_median_words"],
                  pa["best_b1_median_words"], pa["length_gap_words"],
                  TOL_LEN_WORDS, "PASS" if pa["length_passes"] else "FAIL"))
            print("Part A density: C1 %.2f vs best live B1 %.2f  gap %+.2f "
                  "(tol %.2f) -> %s" % (pa["c1_density"], pa["best_b1_density"],
                  pa["density_gap"], TOL_DEN_PER_100W,
                  "PASS" if pa["density_passes"] else "FAIL"))
        if pb:
            print("Part B  paired vs %d live controls at alpha %.2f:"
                  % (pb["n_controls"], pb["alpha"]))
            for r in pb["per_control"]:
                print("   %-10s short %2d tie %2d long %2d  d %+.2f w  "
                      "asym %-6s p %.2e -> %s"
                      % (r["control"], r["shorter"], r["tied"], r["longer"],
                         r["mean_delta_words"],
                         ("inf" if r["asymmetry"] is None else "%.1f" % r["asymmetry"]),
                         r["p_value"], "PASS" if r["passes"] else "FAIL"))
        print("wrote %s/p2_verdict.json" % out)

    json.dump({"matched_item_count": len(matched),
               "matched_item_ids": sorted(matched),
               "live_configs": live_labels,
               "collapsed_configs": dead,
               "registered_verdict": (verdict or {}).get("verdict"),
               }, open(out / "p2_matched_set.json", "w"), indent=2)
    print("\nwrote %s/p2_by_config.csv and p2_matched_set.json" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
