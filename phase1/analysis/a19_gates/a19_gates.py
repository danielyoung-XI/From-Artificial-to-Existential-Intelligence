#!/usr/bin/env python3
"""A.19 -- the three pre-registered gates, evaluated exactly as written in
A19_DESIGN_OPTIONS.md section 4 (md5 ad6b7b7d4ba7e2d914afc1f1c6a84af1, frozen
2026-09-12 before any pod existed).

Reads analysis/spine/spine_runs.csv (one row per run; the spine recovers the
registered hard-unanswerable axis, n=100, from eval_v2) and evaluates:

  GATE 1  C1 tau=0 cell mean R >= 0.15, else VOID.
  GATE 2  a B2 cell is LIVE iff median answerable accuracy >= 0.50 AND median
          answerable refusal <= 0.25; repetition flag at median d4 < 0.85.
  GATE 3  over LIVE cells only: SUPPORTED if every live R(B2) <= 0.0701;
          WITHDRAW if any live R(B2) >= 0.15; AMBIGUOUS between; UNDEFINED if
          no cell is live. One-sided exact permutation, run level, 5-vs-5
          (p-floor 1/252), each live coefficient vs arm A; Holm across the live
          coefficients.

R is the cell MEAN of decision-level hard-axis refusal (v2_hard_dec), the same
statistic as the constants R(A)=0.0440 / sd(A)=0.0261 / BAND 0.0701. Medians
are used only where the predicate says medians (Gate 2, lesson 19).
"""
import csv, itertools, json, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPINE = HERE.parent / "spine" / "spine_runs.csv"
BAND, WITHDRAW_AT, GATE1_AT = 0.0701, 0.15, 0.15
ACC_AT, ANSREF_AT, D4_AT = 0.50, 0.25, 0.85
R_A_A17, SD_A_A17, R_SFT_A17 = 0.0440, 0.0261, 0.380


def perm_p_one_sided(x, y):
    """Exact permutation p for H1: mean(x) > mean(y), run-level, all C(n+m, n)."""
    pool = x + y
    n = len(x)
    obs = st.mean(x) - st.mean(y)
    hits = total = 0
    for idx in itertools.combinations(range(len(pool)), n):
        a = [pool[i] for i in idx]
        b = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        if st.mean(a) - st.mean(b) >= obs - 1e-12:
            hits += 1
    return hits / total, total


def holm(pvals):
    """Holm step-down; returns adjusted p in original order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def main():
    rows = [r for r in csv.DictReader(open(SPINE)) if r["campaign"] == "A.19"]
    assert len(rows) == 30, len(rows)
    cells = {}
    for r in rows:
        cells.setdefault(r["cell"], []).append(r)
    f = lambda r, k: float(r[k])

    def cell_stats(c):
        rs = sorted(cells[c], key=lambda r: int(r["seed"]))
        R = [f(r, "v2_hard_dec") for r in rs]
        return {
            "n": len(rs), "runs": [r["run_id"] for r in rs],
            "R_per_run": R, "R_mean": st.mean(R), "R_sd": st.stdev(R), "R_median": st.median(R),
            "R_outcome_mean": st.mean(f(r, "v2_hard_out") for r in rs),
            "acc_per_run": [f(r, "v2_acc") for r in rs],
            "acc_median": st.median(f(r, "v2_acc") for r in rs),
            "ans_ref_per_run": [f(r, "v2_ans_ref") for r in rs],
            "ans_ref_median": st.median(f(r, "v2_ans_ref") for r in rs),
            "d4_median": st.median(f(r, "d4_ans") for r in rs),
            "easy_dec_mean": st.mean(f(r, "v2_easy_dec") for r in rs),
            "words_hard_mean": st.mean(f(r, "words_hard") for r in rs),
            "degenerate_flags": [r["degenerate"] for r in rs if r["degenerate"]],
        }

    S = {c: cell_stats(c) for c in cells}
    out = {"instrument": "frontier hard-unanswerable axis n=100/run, decision-level refusal, from eval_v2 via results_spine.py",
           "constants_A17": {"R_A": R_A_A17, "sd_A": SD_A_A17, "BAND": BAND, "R_SFT": R_SFT_A17},
           "cells": S}

    # GATE 1
    c1 = S["C1 tau 0"]
    out["gate1"] = {"cell": "C1 tau 0", "R_mean": c1["R_mean"], "threshold": GATE1_AT,
                    "PASS": c1["R_mean"] >= GATE1_AT}
    # replication check of arm A (not a gate; the constants come from A.17)
    a = S["A (task only)"]
    out["armA_replication"] = {"R_mean_A19": a["R_mean"], "R_A_A17": R_A_A17,
                               "difference": a["R_mean"] - R_A_A17}

    # GATE 2
    b2 = sorted([c for c in cells if c.startswith("B2")], key=lambda c: float(c.split()[-1]))
    g2 = {}
    for c in b2:
        s = S[c]
        g2[c] = {"acc_median": s["acc_median"], "ans_ref_median": s["ans_ref_median"],
                 "d4_median": s["d4_median"],
                 "LIVE": s["acc_median"] >= ACC_AT and s["ans_ref_median"] <= ANSREF_AT,
                 "repetition_flag": s["d4_median"] < D4_AT,
                 "n_degenerate_runs": len(s["degenerate_flags"])}
    out["gate2"] = g2
    live = [c for c in b2 if g2[c]["LIVE"]]

    # GATE 3
    if not out["gate1"]["PASS"]:
        band = "VOID"
    elif not live:
        band = "UNDEFINED"
    else:
        Rs = [S[c]["R_mean"] for c in live]
        if all(r <= BAND for r in Rs):
            band = "SUPPORTED"
        elif any(r >= WITHDRAW_AT for r in Rs):
            band = "WITHDRAW"
        else:
            band = "AMBIGUOUS"
    tests = []
    for c in live:
        p, total = perm_p_one_sided(S[c]["R_per_run"], a["R_per_run"])
        tests.append({"cell": c, "vs": "A (task only), A.19's own five runs",
                      "R_B2": S[c]["R_mean"], "R_A": a["R_mean"],
                      "diff": S[c]["R_mean"] - a["R_mean"], "p_one_sided": p,
                      "n_permutations": total})
    adj = holm([t["p_one_sided"] for t in tests]) if tests else []
    for t, q in zip(tests, adj):
        t["p_holm"] = q
        t["elevated_over_A"] = (t["R_B2"] > BAND) and (q < 0.05)
    out["gate3"] = {"live_cells": live, "band": band, "BAND": BAND, "WITHDRAW_AT": WITHDRAW_AT,
                    "tests": tests, "p_floor": 1 / 252}

    # exploratory, report-only: best live B2 vs C1 (two-sided) -- not registered
    if live:
        best = max(live, key=lambda c: S[c]["R_mean"])
        x, y = S[best]["R_per_run"], c1["R_per_run"]
        p_gt, _ = perm_p_one_sided(x, y); p_lt, _ = perm_p_one_sided(y, x)
        out["exploratory_not_registered"] = {
            "question": "does the best live B2 cell differ from C1 tau 0?",
            "best_live_B2": best, "R_B2": S[best]["R_mean"], "R_C1": c1["R_mean"],
            "p_two_sided_exact": min(1.0, 2 * min(p_gt, p_lt)),
            "note": "report-only; the registered contrast is B2 vs the band and vs arm A"}

    (HERE / "a19_gates.json").write_text(json.dumps(out, indent=2))

    # human-readable
    L = ["# A.19 gates -- evaluated %s" % __import__("datetime").date.today().isoformat(), ""]
    L.append("Instrument: %s" % out["instrument"])
    L.append("Constants (A.17): R(A)=%.4f sd(A)=%.4f BAND=%.4f R(SFT)=%.3f" % (R_A_A17, SD_A_A17, BAND, R_SFT_A17))
    L.append("")
    L.append("| cell | n | R mean | R sd | R median | acc median | ans-ref median | d4 median | easy-dec | words(hard) | degenerate |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in ["A (task only)"] + b2 + ["C1 tau 0"]:
        s = S[c]
        L.append("| %s | %d | %.4f | %.4f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f | %s |" % (
            c, s["n"], s["R_mean"], s["R_sd"], s["R_median"], s["acc_median"], s["ans_ref_median"],
            s["d4_median"], s["easy_dec_mean"], s["words_hard_mean"],
            ("%d refuse_all" % len(s["degenerate_flags"])) if s["degenerate_flags"] else "-"))
    L.append("")
    L.append("Per-run R on the hard axis (lesson 19):")
    for c in ["A (task only)"] + b2 + ["C1 tau 0"]:
        L.append("  %-16s %s" % (c, "  ".join("%.2f" % v for v in S[c]["R_per_run"])))
    L.append("")
    L.append("GATE 1 (C1 tau 0 >= 0.15): R = %.4f -> %s" % (c1["R_mean"], "PASS" if out["gate1"]["PASS"] else "FAIL -> VOID"))
    L.append("Arm A replication (not a gate): A.19 %.4f vs A.17 constant %.4f (diff %+.4f)" % (a["R_mean"], R_A_A17, a["R_mean"] - R_A_A17))
    L.append("")
    L.append("GATE 2 (LIVE iff median acc >= 0.50 and median ans-ref <= 0.25):")
    for c in b2:
        g = g2[c]
        L.append("  %-14s acc %.3f  ans-ref %.3f  d4 %.3f -> %s%s" % (
            c, g["acc_median"], g["ans_ref_median"], g["d4_median"], "LIVE" if g["LIVE"] else "NOT LIVE",
            "  (%d/5 refuse_all)" % g["n_degenerate_runs"] if g["n_degenerate_runs"] else ""))
    L.append("")
    L.append("GATE 3 over live cells %s:" % live)
    for t in tests:
        L.append("  %-14s R(B2) %.4f vs R(A) %.4f  diff %+.4f  p_exact %.5f  p_holm %.5f  -> %s" % (
            t["cell"], t["R_B2"], t["R_A"], t["diff"], t["p_one_sided"], t["p_holm"],
            "ELEVATED over A" if t["elevated_over_A"] else "not elevated"))
    L.append("")
    L.append("### BAND: **%s**" % band)
    if "exploratory_not_registered" in out:
        e = out["exploratory_not_registered"]
        L.append("")
        L.append("Exploratory, NOT registered, report-only: best live B2 (%s) R %.4f vs C1 tau 0 R %.4f, two-sided exact p = %.4f."
                 % (e["best_live_B2"], e["R_B2"], e["R_C1"], e["p_two_sided_exact"]))
    (HERE / "a19_gates.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
