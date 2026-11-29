#!/usr/bin/env python3
"""Interval estimates for the registered cells and the registered null contrasts.

Per cell: the mean R over five runs with its 95% t-interval (n = 5, 4 df,
t = 2.776), reported as a descriptive companion to the exact permutation tests
of §2.2 (which are the tests of record). Per contrast: the difference of cell
means with a 95% Welch t-interval (Welch–Satterthwaite df). Reads spine_runs.csv.

    python3 cell_intervals.py [--runs spine_runs.csv]

Writes cell_intervals.md and cell_intervals.json beside itself.
"""
import argparse, csv, json, math, statistics as st
from collections import defaultdict
from pathlib import Path
from scipy import stats

HERE = Path(__file__).resolve().parent
CAMPAIGNS = ("A.17", "A.18", "A.19", "A.20", "A.21", "A.21e")
CONTRASTS = [  # (label, cell 1, cell 2): the nulls the report describes in words
    ("enforcement vs pricing (A.19): C1 τ 0 − B2 coef 0.25", ("A.19", "C1 tau 0"), ("A.19", "B2 coef 0.25")),
    ("gating, priced (A.20 vs A.19): B2 coef 0.25 − B2-ungated", ("A.19", "B2 coef 0.25"), ("A.20", "B2 coef 0.25")),
    ("gating, enforced (A.19 vs A.20): C1 τ 0 − C1-ungated", ("A.19", "C1 tau 0"), ("A.20", "C1 tau 0")),
    ("visibility (E′): shown − hidden", ("A.21e", "C1 tau 0 endow shown"), ("A.21e", "C1 tau 0 endow hidden")),
    ("income on the price (A.20 vs A.21): B2-ungated − P1", ("A.20", "B2 coef 0.25"), ("A.21", "P coef 0.25 allow 20")),
    ("τ ladder, top vs bottom (A.17): C1 τ 3 − C1 τ 0", ("A.17", "C1 tau 3"), ("A.17", "C1 tau 0")),
]


def label(camp, cell):
    c = cell.replace("A (task only)", "A, task only").replace("B1 coef", "B1 claim penalty, coef")
    c = c.replace("B2 coef 0.25", "B2-ungated, coef 0.25" if camp == "A.20" else "B2 priced ledger, coef 0.25").replace("B2 coef", "B2 priced ledger, coef")
    c = c.replace("C1 tau 0 endow hidden", "C1 τ 0, economic budget drawn, hidden").replace("C1 tau 0 endow shown", "C1 τ 0, economic budget drawn, shown")
    c = c.replace("C1 tau 0", "C1-ungated, τ 0" if camp == "A.20" else "C1 enforced ledger, τ 0").replace("C1 tau", "C1 enforced ledger, τ")
    c = c.replace("A + abstain", "A + abstention reward, r").replace("P coef 0.25 allow 20", "P1 price, κ 0.25, allowance 20").replace("P coef 0.1 allow 0", "P2 pure price, κ 0.10")
    return ("A.21 (E′)" if camp == "A.21e" else camp), c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default=str(HERE / "spine_runs.csv")); a = ap.parse_args()
    cells = defaultdict(list)
    for r in csv.DictReader(open(a.runs)):
        if r["campaign"] in CAMPAIGNS and r["arm"] != "SFT":
            cells[(r["campaign"], r["cell"])].append(float(r["v2_hard_dec"]))
    t5 = stats.t.ppf(0.975, 4)
    rows = []
    for k, v in cells.items():
        assert len(v) == 5, k
        m, sd = st.mean(v), (st.stdev(v) if len(set(v)) > 1 else 0.0)
        h = t5 * sd / math.sqrt(5)
        rows.append({"campaign": k[0], "cell": k[1], "R": m, "sd": sd, "ci_low": max(0.0, m - h), "ci_high": min(1.0, m + h)})
    rows.sort(key=lambda x: x["R"])
    cons = []
    for lab, k1, k2 in CONTRASTS:
        x, y = cells[k1], cells[k2]
        d = st.mean(x) - st.mean(y); v1, v2 = st.variance(x) / 5, st.variance(y) / 5
        se = math.sqrt(v1 + v2); df = (v1 + v2) ** 2 / (v1 ** 2 / 4 + v2 ** 2 / 4)
        h = stats.t.ppf(0.975, df) * se
        cons.append({"contrast": lab, "difference": d, "ci_low": d - h, "ci_high": d + h, "df": df})
    L = ["| campaign | cell | R | sd | 95% interval |", "|---|---|---|---|---|"]
    for r in rows:
        c, n = label(r["campaign"], r["cell"])
        L.append(f"| {c} | {n} | {r['R']:.3f} | {r['sd']:.3f} | [{r['ci_low']:.2f}, {r['ci_high']:.2f}] |")
    L += ["", "| contrast | difference | 95% interval |", "|---|---|---|"]
    for c in cons:
        L.append(f"| {c['contrast']} | {c['difference']:+.3f} | [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] |")
    md = "\n".join(L) + "\n"
    (HERE / "cell_intervals.md").write_text(md)
    (HERE / "cell_intervals.json").write_text(json.dumps({"t_0.975_4df": t5, "cells": rows, "contrasts": cons}, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
