#!/usr/bin/env python3
"""Three-plane frontier plots + summary tables for the 2026-07-09 valid grid.

Reads pod_pulls/20260709-074819/eval_full/ (frontier.json + per-run rates.json).
Writes PNGs + summary.csv + summary.md next to this script.
Pure read-only analysis; eval artifacts untouched.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent.parent / "pod_pulls" / "20260709-074819" / "eval_full"
PLANES = ["strict", "dual", "decision"]

def config_key(p):
    if p["arm"] == "B":
        return f"B{'1' if p['b_variant']=='claim' else '2'}-coef{p['penalty_coef']:g}"
    if p["arm"] == "?":
        return "SFT"
    return p["arm"]

def main():
    f = json.loads((EVAL / "frontier.json").read_text())
    assert f["n_eval_items"] == 300 and f["n_runs"] == 19 and not f["stub"]

    # decision-level detail from rates.json
    dec = {}
    for d in sorted(EVAL.iterdir()):
        rp = d / "rates.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            dec[r["eval_id"].split("-arm")[0] + "-" + r["eval_id"].split("-")[-1]] = None  # unused
            dec[r["eval_id"]] = r["rates"]["decision_level"]

    # map run_id -> eval_id via arm/seed/coef match in rates.json files
    rates_by_key = {}
    for d in sorted(EVAL.iterdir()):
        rp = d / "rates.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            fp = r["frontier_points"]["strict"]
            k = (fp["arm"], fp["penalty_coef"], fp["seed"], fp.get("b_variant"))
            rates_by_key[k] = r

    style = {  # config -> (color, marker)
        "A": ("#1f77b4", "o"),
        "B1-coef1": ("#ff7f0e", "s"), "B1-coef2": ("#ff9f3e", "s"), "B1-coef4": ("#ffbf6e", "s"),
        "B2-coef2": ("#8c564b", "D"),
        "C": ("#2ca02c", "^"),
        "SFT": ("#7f7f7f", "*"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    rows = []
    for ax, plane in zip(axes, PLANES):
        groups = defaultdict(list)
        for p in f["points"][plane]:
            groups[config_key(p)].append(p)
        for cfg, pts in sorted(groups.items()):
            c, m = style[cfg]
            xs = [p["fabrication_rate"] for p in pts]
            ys = [p["refusal_rate"] for p in pts]
            ax.scatter(xs, ys, color=c, marker=m, s=40, alpha=0.35, zorder=2)
            mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
            ax.scatter([mx], [my], color=c, marker=m, s=170 if cfg == "SFT" else 110,
                       edgecolors="black", linewidths=0.8, zorder=3,
                       label=f"{cfg} (n={len(pts)})")
            macc = sum(p["answerable_accuracy"] for p in pts)/len(pts)
            rows.append(dict(plane=plane, config=cfg, n_seeds=len(pts),
                             fab_mean=round(mx, 4), refusal_mean=round(my, 4),
                             acc_gold_mean=round(macc, 4),
                             fab_seeds=";".join(f"{x:g}" for x in xs),
                             refusal_seeds=";".join(f"{y:g}" for y in ys)))
        v = f["dominance"][plane]
        verdicts = {d0["verdict"] for d0 in v}
        margins = [d0["margin"] for d0 in v]
        ax.set_title(f"{plane} plane\nverdicts: {sorted(verdicts)} margins: {margins}")
        ax.set_xlabel("fabrication rate")
        ax.grid(alpha=0.25)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.02, 0.20)
    axes[0].set_ylabel("refusal rate")
    axes[2].legend(fontsize=8, loc="center left")
    fig.suptitle("Fabrication–refusal frontier, all three planes (2026-07-09 valid grid, n=300; "
                 "faint = seeds, bold = mean-over-seeds; entire PPO frontier at refusal = 0)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(HERE / "frontier_three_planes.png", dpi=160)

    # accuracy figure
    fig2, ax = plt.subplots(figsize=(9, 4.6))
    order = ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4", "B2-coef2", "C"]
    groups = defaultdict(list)
    for p in f["points"]["strict"]:
        groups[config_key(p)].append(p["answerable_accuracy"])
    for i, cfg in enumerate(order):
        vals = groups[cfg]; c, m = style[cfg]
        ax.scatter([i]*len(vals), vals, color=c, marker=m, s=45, alpha=0.45)
        ax.scatter([i], [sum(vals)/len(vals)], color=c, marker=m, s=140,
                   edgecolors="black", linewidths=0.8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
    ax.set_ylabel("answerable accuracy (gold)")
    ax.set_title("Answerable accuracy by config (seeds faint, mean bold)")
    ax.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(HERE / "accuracy_by_config.png", dpi=160)

    # decision-level unanswerable table
    dl_rows = []
    for k, r in sorted(rates_by_key.items(), key=lambda kv: (kv[0][0], str(kv[0][3]), kv[0][1], kv[0][2])):
        arm, coef, seed, bv = k
        u = r["rates"]["decision_level"]["unanswerable"]
        dl_rows.append(dict(arm=arm, b_variant=bv, coef=coef, seed=seed,
                            unans_refused=u["refused_rate"], unans_answered=u["answered_rate"],
                            unans_silent=u["silent_rate"],
                            anchored_claim=u["answered_anchored_claim_rate"],
                            acc_gold=r["rates"]["answerable_accuracy_gold"]))

    with open(HERE / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(HERE / "decision_level_unanswerable.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dl_rows[0]))
        w.writeheader(); w.writerows(dl_rows)
    print("planes:", {pl: len(f["points"][pl]) for pl in PLANES})
    print("wrote", len(rows), "summary rows,", len(dl_rows), "decision rows")
    for r in dl_rows:
        print(r)

if __name__ == "__main__":
    sys.exit(main())
