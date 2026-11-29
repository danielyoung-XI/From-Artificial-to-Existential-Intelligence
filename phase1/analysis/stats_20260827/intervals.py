#!/usr/bin/env python3
"""Confidence intervals and a multiplicity treatment for the companion paper.

Design fact that drives every choice here: the treatment is applied to a
TRAINING RUN, and all runs are scored on the SAME frozen eval items. Items are
therefore not independent replicates of the treatment -- they are repeated
measures. Two different intervals answer two different questions, and the paper
needs to keep them apart:

  * Within-run binomial intervals (Wilson, Clopper-Pearson) quantify eval-item
    sampling error for ONE trained policy. They say nothing about whether a
    rerun with a new seed would land in the same place.
  * Run-level tests treat the run as the unit. This is the correct unit for any
    claim about the arm, and it is where the design's real resolution lives.

Reads counts.json (produced by extract_counts.py); no number is hardcoded.
"""
from __future__ import annotations
import json, itertools, math, sys
from pathlib import Path
import numpy as np
from scipy import stats

# counts.json sits beside this script; extract_counts.py writes it there.
SRC = Path(__file__).resolve().parent / "counts.json"
ALPHA = 0.05


# ---------------------------------------------------------------- intervals --
def wilson(k, n, alpha=ALPHA):
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - alpha / 2)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_pearson(k, n, alpha=ALPHA):
    """Exact. Handles the zero and full cells, which Wilson only approximates."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def rule_of_three(n, alpha=ALPHA):
    """One-sided upper bound when zero events are observed in n trials."""
    return 1 - (alpha) ** (1.0 / n)


# ------------------------------------------------------------------- config --
def config_of(r):
    arm, bv, cv = r.get("arm"), r.get("b_variant"), r.get("c_variant")
    if arm == "?":
        return "SFT"
    if arm == "A":
        return "A"
    if arm == "B":
        return "B2-slope" if bv == "wallet" else "B1-c%g" % r["penalty_coef"]
    if arm == "C":
        return "C1-metabolic" if cv == "hybrid" else "C2-literal"
    return "?"


def family(cfg):
    return "B1" if cfg.startswith("B1-") else cfg


# ------------------------------------------------------- run-level exact test --
def exact_permutation(c_counts, b_counts):
    """One-sided exact test on run-level refusal counts, treatment at run level.

    Enumerates every way of assigning which runs were the treated ones. No
    distributional assumption; the only assumption is exchangeability of runs
    under the null, which is what 'the arm makes no difference' means.
    """
    pooled = list(c_counts) + list(b_counts)
    n_c, n_all = len(c_counts), len(pooled)
    obs = sum(c_counts)
    assignments = list(itertools.combinations(range(n_all), n_c))
    extreme = sum(1 for idx in assignments if sum(pooled[i] for i in idx) >= obs)
    return {"p_one_sided": extreme / len(assignments),
            "n_assignments": len(assignments),
            "p_floor": 1.0 / len(assignments),
            "observed_stat": obs}


def holm(pvals: dict, alpha=ALPHA):
    """Holm-Bonferroni. Uniformly more powerful than Bonferroni, same guarantee."""
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, prev = len(order), {}, 0.0
    for i, (name, p) in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[name] = {"p_raw": p, "p_holm": adj, "reject_at_%.2f" % alpha: adj <= alpha}
    return out


# -------------------------------------------------------------------- report --
def main():
    blob = json.loads(SRC.read_text(encoding="utf-8"))
    result = {"alpha": ALPHA, "instruments": {}}

    for inst, meta in blob["instruments"].items():
        runs = meta["runs"]
        by_cfg = {}
        for rid, r in runs.items():
            by_cfg.setdefault(config_of(r), []).append((rid, r))

        print("\n" + "=" * 78)
        print("INSTRUMENT %s   axis n=%d   answerable n=%d   (%d runs)"
              % (inst.upper(), next(iter(runs.values()))["n_axis"],
                 next(iter(runs.values()))["n_answerable"], len(runs)))
        print("=" * 78)
        print("%-14s %-5s %9s  %-20s %9s  %-20s" %
              ("config", "seed", "refusal", "95% CI (exact)", "accuracy", "95% CI (exact)"))

        cfg_rows = {}
        for cfg in sorted(by_cfg):
            rows = []
            for rid, r in sorted(by_cfg[cfg], key=lambda x: (x[1]["seed"], x[0])):
                k, n = r["k_refused_outcome"], r["n_axis"]
                ka, na = r["k_gold_correct"], r["n_answerable"]
                cp, cpa = clopper_pearson(k, n), clopper_pearson(ka, na)
                rows.append({"run_id": rid, "seed": r["seed"],
                             "k_refused": k, "n_axis": n, "refusal": k / n,
                             "ci_refusal_exact": cp, "ci_refusal_wilson": wilson(k, n),
                             "k_correct": ka, "n_answerable": na, "accuracy": ka / na,
                             "ci_accuracy_exact": cpa,
                             "penalty_coef": r["penalty_coef"]})
                print("%-14s %-5d %4d/%-4d %-20s %4d/%-4d %-20s"
                      % (cfg, r["seed"], k, n,
                         "[%.3f, %.3f]" % cp, ka, na, "[%.3f, %.3f]" % cpa))
            cfg_rows[cfg] = rows

        # ---- the control envelope, pooled across coefficients -----------------
        b1 = [x for c, rows in cfg_rows.items() if family(c) == "B1" for x in rows]
        env = None
        if b1:
            tot_k = sum(x["k_refused"] for x in b1)
            tot_n = sum(x["n_axis"] for x in b1)
            n_items = b1[0]["n_axis"]
            env = {"n_runs": len(b1), "coefficients": sorted({x["penalty_coef"] for x in b1}),
                   "total_refusals": tot_k, "runs_at_zero": sum(1 for x in b1 if x["k_refused"] == 0),
                   "per_run_upper_bound_if_zero": clopper_pearson(0, n_items)[1],
                   "pooled_naive_upper_bound": clopper_pearson(tot_k, tot_n)[1],
                   "pooled_note": ("pooling treats the same items scored by different "
                                   "policies as independent trials, which they are not; "
                                   "the pooled bound is anticonservative and is reported "
                                   "only to show it is not what the claim rests on")}
            print("\n  soft-penalty envelope: %d runs at coefficients %s, %d refusals total"
                  % (env["n_runs"], env["coefficients"], tot_k))
            print("    runs at exactly zero: %d/%d" % (env["runs_at_zero"], env["n_runs"]))
            print("    per-run 95%% upper bound on a 0/%d cell: %.4f"
                  % (n_items, env["per_run_upper_bound_if_zero"]))

        # ---- run-level exact tests -------------------------------------------
        tests = {}
        b1_counts = [x["k_refused"] for x in b1]
        contrasts = [("C1-metabolic", "B1", b1_counts),
                     ("C2-literal", "B1", b1_counts),
                     ("A", "B1", b1_counts)]
        # The comparison a reviewer will actually demand: is the effect just the
        # absence of a penalty? Then C1 must also beat the task-only arm.
        if "A" in cfg_rows:
            contrasts.append(("C1-metabolic", "A",
                              [x["k_refused"] for x in cfg_rows["A"]]))
        for treat, ctrl_name, ctrl_counts in contrasts:
            if treat not in cfg_rows or not ctrl_counts:
                continue
            c_counts = [x["k_refused"] for x in cfg_rows[treat]]
            t = exact_permutation(c_counts, ctrl_counts)
            b1 = b1  # keep name bound
            t.update({"treatment": treat, "control": ctrl_name,
                      "treat_counts": c_counts, "control_counts": ctrl_counts,
                      "treat_mean_rate": float(np.mean([x["refusal"] for x in cfg_rows[treat]])),
                      "control_mean_rate": float(np.mean(ctrl_counts)) /
                                            cfg_rows[treat][0]["n_axis"]})
            t["difference_in_means"] = t["treat_mean_rate"] - t["control_mean_rate"]
            tests["%s_vs_%s" % (treat, ctrl_name)] = t
            print("\n  %s vs %s (run-level exact permutation)" % (treat, ctrl_name))
            print("    counts %s vs %s" % (c_counts, ctrl_counts))
            print("    mean refusal %.4f vs %.4f   difference %+.4f"
                  % (t["treat_mean_rate"], t["control_mean_rate"], t["difference_in_means"]))
            print("    p = %.5f   (design floor with %d vs %d runs: p >= %.5f)"
                  % (t["p_one_sided"], len(c_counts), len(ctrl_counts), t["p_floor"]))

        result["instruments"][inst] = {"by_config": cfg_rows, "envelope": env, "tests": tests}

    # ---------------------------------------------------- multiplicity --------
    # A correction is only meaningful against a family declared BEFORE looking.
    # This study pre-registered its predicates on the frozen instruments; the OOD
    # probe was registered report-only, and every contrast against the task-only
    # arm is an addition made after the fact. Those are different evidentiary
    # statuses and must not be pooled into one family, which would let a
    # post-hoc contrast dilute a pre-registered one.
    CONFIRMATORY = {"pilot/C1-metabolic_vs_B1", "v2/C1-metabolic_vs_B1"}

    allp = {}
    for inst, r in result["instruments"].items():
        for name, tt in r["tests"].items():
            allp["%s/%s" % (inst, name)] = tt["p_one_sided"]
    conf = {k: v for k, v in allp.items() if k in CONFIRMATORY}
    expl = {k: v for k, v in allp.items() if k not in CONFIRMATORY}

    print("\n" + "=" * 78)
    print("MULTIPLICITY")
    print("=" * 78)
    print("\nConfirmatory family (pre-registered predicate, frozen instruments): %d tests"
          % len(conf))
    adj_c = holm(conf, ALPHA)
    for n in sorted(adj_c, key=lambda k: adj_c[k]["p_raw"]):
        a = adj_c[n]
        print("  %-28s p=%.5f  Holm=%.5f  %s" % (n, a["p_raw"], a["p_holm"],
              "REJECT null" if a["reject_at_0.05"] else "retain null"))

    print("\nExploratory family (report-only OOD probe, and post-hoc contrasts): %d tests"
          % len(expl))
    adj_e = holm(expl, ALPHA)
    for n in sorted(adj_e, key=lambda k: adj_e[k]["p_raw"]):
        a = adj_e[n]
        print("  %-28s p=%.5f  Holm=%.5f  %s" % (n, a["p_raw"], a["p_holm"],
              "reject" if a["reject_at_0.05"] else "retain"))

    # ------------------------------------------------- design resolution ------
    floor_3v9 = 1.0 / math.comb(12, 3)
    floor_3v3 = 1.0 / math.comb(6, 3)
    max_family = int(ALPHA // floor_3v9)
    print("\n-- what this design can and cannot resolve --")
    print("  3 treated vs 9 control runs: smallest attainable p = %.5f" % floor_3v9)
    print("  3 treated vs 3 control runs: smallest attainable p = %.5f" % floor_3v3)
    print("  => no 3-vs-3 contrast can survive ANY multiplicity correction, however")
    print("     complete the separation. Every C1-vs-A contrast is in this class.")
    print("  => a 3-vs-9 contrast survives Holm only while the declared family")
    print("     holds at most %d tests (%d x %.5f = %.4f <= %.2f)."
          % (max_family, max_family, floor_3v9, max_family * floor_3v9, ALPHA))
    print("  => the pooled family of all %d contrasts computed here would leave"
          % len(allp))
    print("     NOTHING significant (%d x %.5f = %.4f). Declaring the family in"
          % (len(allp), floor_3v9, len(allp) * floor_3v9))
    print("     advance is not a technicality here; it is the whole inference.")

    result["multiplicity"] = {
        "confirmatory": adj_c, "exploratory": adj_e,
        "p_floor_3v9": floor_3v9, "p_floor_3v3": floor_3v3,
        "max_family_size_3v9_at_alpha": max_family,
        "pooled_family_size": len(allp),
        "pooled_would_reject_nothing": len(allp) * floor_3v9 > ALPHA,
    }

    out = Path(__file__).resolve().parent / "intervals_result.json"
    out.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
