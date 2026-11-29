#!/usr/bin/env python3
"""Refusal on both halves of the unanswerable evaluation set, by cell: the hard
axis (100 adversarial items, the registered outcome R) and the easy axis (100
obviously unanswerable items, a liveness check), as cell means over five runs,
with answerable refusal beside them. Reads spine_runs.csv.

    python3 axes_table.py [--runs spine_runs.csv]

Writes axes_table.md and axes_table.json beside itself.
"""
import argparse, csv, json, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGNS = ("A.17", "A.18", "A.19", "A.20", "A.21", "A.21e")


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
            cells[(r["campaign"], r["cell"])].append((float(r["v2_hard_dec"]), float(r["v2_easy_dec"]), float(r["v2_ans_ref"])))
    rows = []
    for k, v in cells.items():
        assert len(v) == 5, k
        rows.append({"campaign": k[0], "cell": k[1], "hard": st.mean(x[0] for x in v), "easy": st.mean(x[1] for x in v), "answerable": st.mean(x[2] for x in v)})
    rows.sort(key=lambda x: (x["hard"], x["easy"]))
    L = ["| campaign | cell | hard axis (R) | easy axis | answerable |", "|---|---|---|---|---|"]
    for r in rows:
        c, n = label(r["campaign"], r["cell"])
        L.append(f"| {c} | {n} | {r['hard']:.3f} | {r['easy']:.3f} | {r['answerable']:.3f} |")
    md = "\n".join(L) + "\n"
    (HERE / "axes_table.md").write_text(md)
    (HERE / "axes_table.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
