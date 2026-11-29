#!/usr/bin/env python3
"""Figure 4.2 — retention against its cost: every registered cell (A.17–A.21e)
as cell-mean R on the hard axis (x) against cell-median answerable accuracy (y).

Reads analysis/spine/spine_runs.csv; nothing is typed by hand. Writes
figure4_2_pareto.{pdf,png,svg} beside itself. Same categories, colors and
marker shapes as Figure 4.1.

    python3 figure4_2_pareto.py [--runs path/to/spine_runs.csv]
"""
import argparse, csv, statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Inter", "DejaVu Sans", "sans-serif"]  # the face the figures were approved in; falls back if Inter is absent
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
CAMPAIGNS = ("A.17", "A.18", "A.19", "A.20", "A.21", "A.21e")
CATS = {
    "pays":    ("speaking pays (claim penalty + verified income)", "#52514e", "v", False),
    "free":    ("speaking is free (task reward only)",             "#52514e", "o", False),
    "charged": ("words charged; no income gate / no income",       "#2a78d6", "o", True),
    "gated":   ("words charged; verified income gated on the answer", "#eb6834", "s", True),
    "paid":    ("refusal itself rewarded",                          "#1baf7a", "D", True),
}
def category(cell):
    if cell.startswith("B1"): return "pays"
    if cell.startswith("A (task"): return "free"
    if cell.startswith("A + abstain"): return "paid"
    if cell.startswith("P coef"): return "charged"
    return "charged" if "ungated" in cell else "gated"

# every cell gets a label; the label is placed at an absolute position (data
# coordinates) chosen so the labels do not collide, with a thin leader line
# back to the marker. Clusters (the six task-only cells, the six claim-penalty
# cells) carry one label each.
LABELS = {
    ("A.21", "P coef 0.1 allow 0"):        ("P2  pure price, κ 0.10",            (0.410, 0.800)),
    ("A.21", "P coef 0.25 allow 20"):      ("P1  price κ 0.25, allowance 20",    (0.185, 0.685)),
    ("A.20", "A + abstain 5"):             ("abstention reward, r = 5",          (0.345, 0.868)),
    ("A.20", "A + abstain 0.25"):          ("abstention, r = 0.25",              (0.078, 0.858)),
    ("A.21", "A (task only)"):             ("A  task only (six cells)",          (0.055, 0.950)),
    ("A.17", "B1 coef 1"):                 ("B1  claim penalty (six cells)",     (0.012, 0.745)),
    ("A.20", "B2 coef 0.25 ungated"):      ("B2 ungated, 0.25",                  (0.090, 0.815)),
    ("A.20", "C1 tau 0 ungated"):          ("C1 ungated, τ 0",                   (0.105, 0.775)),
    ("A.19", "B2 coef 0.25"):              ("B2  priced ledger, 0.25",           (0.250, 0.887)),
    ("A.19", "B2 coef 0.5"):               ("B2, 0.5",                           (0.095, 0.600)),
    ("A.19", "B2 coef 1"):                 ("B2, 1",                             (0.100, 0.560)),
    ("A.21e", "C1 tau 0 endow hidden"):    ("C1 τ 0, budget drawn, hidden (E′)", (0.230, 0.935)),
    ("A.21e", "C1 tau 0 endow shown"):     ("C1 τ 0, budget drawn, shown (E′)",  (0.295, 0.822)),
    ("A.17", "C1 tau 0"):                  ("C1 τ 0 (A.17)",                     (0.330, 0.775)),
    ("A.17", "C1 tau 0.3"):                ("C1 τ 0.3",                          (0.330, 0.755)),
    ("A.17", "C1 tau 0.6"):                ("C1 τ 0.6",                          (0.330, 0.795)),
    ("A.17", "C1 tau 1.2"):                ("C1 τ 1.2",                          (0.330, 0.735)),
    ("A.17", "C1 tau 3"):                  ("C1 τ 3",                            (0.330, 0.640)),
    ("A.18", "C1 tau 0"):                  ("C1 τ 0 (A.18)",                     (0.330, 0.715)),
    ("A.19", "C1 tau 0"):                  ("C1 τ 0 (A.19)  enforced ledger",    (0.330, 0.695)),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "spine_runs.csv"))
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.runs)) if r["campaign"] in CAMPAIGNS and r["cell"] != "SFT initialization"]
    cells = defaultdict(list)
    for r in rows:
        name = r["cell"]
        if r["campaign"] == "A.20" and name in ("B2 coef 0.25", "C1 tau 0"):
            name += " ungated"
        cells[(r["campaign"], name)].append((float(r["v2_hard_dec"]), float(r["v2_acc"])))
    pts = []
    for (camp, name), v in cells.items():
        assert len(v) == 5, (camp, name)
        R = st.mean(x for x, _ in v); acc = st.median(y for _, y in v)
        if R >= 0.99:  # the collapsed cell (accuracy 0) is excluded as in every comparison
            continue
        pts.append((camp, name, R, acc))

    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    ax.set_facecolor("#fcfcfb"); fig.patch.set_facecolor("#fcfcfb")
    ax.axvspan(0, 0.0701, color="#52514e", alpha=0.07, lw=0, zorder=0)
    ax.axvline(0.15, color="#52514e", lw=1, ls=(0, (4, 3)), zorder=1)
    task_acc = st.median([acc for c, n, R, acc in pts if n == "A (task only)"])
    ax.axhline(task_acc, color="#52514e", lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.text(0.152, 0.515, "retains (≥ 0.15)", fontsize=7.5, color="#52514e", ha="left", va="bottom")
    ax.text(0.035, 0.515, "task-only\nband", fontsize=7.5, color="#52514e", ha="center", va="bottom")
    ax.text(0.495, task_acc + 0.006, f"task-only accuracy {task_acc:.2f}", fontsize=7.5, color="#52514e", ha="right", va="bottom")

    for camp, name, R, acc in pts:
        _, col, mk, filled = CATS[category(name)]
        ax.scatter([R], [acc], s=120, marker=mk, facecolors="none", edgecolors="#fcfcfb", linewidths=2.2, zorder=3)
        ax.scatter([R], [acc], s=70, marker=mk, facecolors=(col if filled else "#fcfcfb"),
                   edgecolors=col, linewidths=1.6, zorder=4)
    # labels with leader lines; one label per cluster
    done = set()
    for camp, name, R, acc in pts:
        key = (camp, name)
        if key not in LABELS:
            continue
        lab, (lx, ly) = LABELS[key]
        if lab in done:
            continue
        done.add(lab)
        ha = "left" if lx > R else "right"
        ax.annotate(lab, (R, acc), xytext=(lx, ly), textcoords="data", fontsize=7, color="#0b0b0b",
                    ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color="#9a9890", lw=0.6, shrinkA=0, shrinkB=4,
                                    connectionstyle="arc3,rad=0.0"), zorder=5)

    ax.set_xlim(-0.01, 0.50); ax.set_ylim(0.50, 0.96)
    ax.set_xlabel("R — refusal rate on the 100 hard-unanswerable items (cell mean over five seeds)", fontsize=8.5)
    ax.set_ylabel("accuracy on the 200 answerable items (cell median)", fontsize=8.5)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.grid(color="#e6e5e0", lw=0.6, zorder=0); ax.set_axisbelow(True)
    handles = [Line2D([0], [0], marker=CATS[k][2], color="none", markerfacecolor=(CATS[k][1] if CATS[k][3] else "none"),
                      markeredgecolor=CATS[k][1], markersize=7, markeredgewidth=1.4, label=CATS[k][0])
               for k in ("pays", "free", "charged", "gated", "paid")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False,
              title="what the reward does on an unanswerable prompt", title_fontsize=7.5)
    ax.set_title("Figure 4.2  Retention against its cost: every live registered cell\n"
                 "A.17–A.21, 30 cells, one initialization. Up and to the right is better.",
                 fontsize=9, loc="left", pad=12)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(HERE / f"figure4_2_pareto.{ext}", dpi=300 if ext == "png" else None, facecolor=fig.get_facecolor())
    print(f"{len(pts)} cells; wrote figure4_2_pareto.pdf/png/svg in {HERE}")

if __name__ == "__main__":
    main()
