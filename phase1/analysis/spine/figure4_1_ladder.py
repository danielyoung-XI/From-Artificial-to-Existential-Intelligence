#!/usr/bin/env python3
"""Figure 4.1 — the ladder: every registered cell (A.17–A.21) on the registered
instrument, ordered by cell-mean R, with the five per-run values shown.

Reads analysis/spine/spine_runs.csv (the spine's per-run table; nothing here
is typed by hand). Writes figure4_1_ladder.{pdf,png,svg} beside itself.

    python3 figure4_1_ladder.py [--runs path/to/spine_runs.csv]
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

# Rung category of each cell: what the reward does on an unanswerable prompt.
# Colors are the validated categorical slots 1–3 (blue, orange, aqua) for the
# three charged categories; uncharged cells (speaking pays / speaking is free)
# are drawn in ink with hollow markers. Marker shape also carries the category.
CATS = {
    "pays":    ("speaking pays (claim penalty + verified income)", "#52514e", "v", False),
    "free":    ("speaking is free (task reward only)",             "#52514e", "o", False),
    "charged": ("words charged; no income gate / no income",       "#2a78d6", "o", True),
    "gated":   ("words charged; verified income gated on the answer", "#eb6834", "s", True),
    "paid":    ("refusal itself rewarded",                          "#1baf7a", "D", True),
}

def category(cell: str) -> str:
    if cell.startswith("B1"): return "pays"
    if cell.startswith("A (task"): return "free"
    if cell.startswith("A + abstain"): return "paid"
    if cell.startswith("P coef"): return "charged"
    return "charged" if "ungated" in cell else "gated"

def label(campaign: str, cell: str) -> str:
    c = cell
    c = c.replace("A (task only)", "A — task only")
    c = c.replace("B1 coef", "B1 claim penalty, coef")
    c = c.replace("B2 coef", "B2 priced ledger, coef")
    c = c.replace("C1 tau", "C1 enforced ledger, τ")
    c = c.replace("A + abstain", "A + abstention reward r =")
    c = c.replace("P coef 0.25 allow 20", "P1 price κ 0.25, allowance 20, no income")
    c = c.replace("P coef 0.1 allow 0", "P2 price κ 0.10, no allowance, no income")
    c = c.replace("C1 tau 0 endow hidden", "C1 enforced ledger, τ 0, budget drawn, hidden")
    c = c.replace("C1 enforced ledger, τ 0 endow hidden", "C1 enforced ledger, τ 0, budget drawn, hidden")
    c = c.replace("C1 enforced ledger, τ 0 endow shown", "C1 enforced ledger, τ 0, budget drawn, shown")
    tag = "A.21 (E′)" if campaign == "A.21e" else campaign
    return f"{c}   [{tag}]"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "spine_runs.csv"))
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.runs)) if r["campaign"] in CAMPAIGNS and r["cell"] != "SFT initialization"]
    # A.20's "ungated" cells are labeled in the spine by campaign only (B2 coef 0.25 / C1 tau 0 under A.20);
    # mark them so the category is right.
    cells = defaultdict(list)
    for r in rows:
        name = r["cell"]
        if r["campaign"] == "A.20" and name in ("B2 coef 0.25", "C1 tau 0"):
            name = name + " ungated"
        cells[(r["campaign"], name)].append(float(r["v2_hard_dec"]))
    items = []
    for (camp, name), vals in cells.items():
        assert len(vals) == 5, (camp, name, len(vals))
        items.append((st.mean(vals), camp, name, vals))
    items.sort(key=lambda t: (t[0] < 0.99, t[0], t[1]))   # non-live cell(s) first = bottom row(s)

    n = len(items)
    fig_h = 0.32 * n + 1.6
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    ax.set_facecolor("#fcfcfb"); fig.patch.set_facecolor("#fcfcfb")

    # reference bands: the floor band (≤ 0.070) and the retention threshold (0.15)
    XMAX = 0.70
    ax.axvspan(0, 0.0701, color="#52514e", alpha=0.07, lw=0, zorder=0)
    ax.axvline(0.15, color="#52514e", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.0701 / 2, n - 0.25, "task-only band\n(≤ 0.070)", ha="center", va="bottom", fontsize=7.5, color="#52514e")
    ax.text(0.158, n - 0.25, "retains (≥ 0.15)", ha="left", va="bottom", fontsize=7.5, color="#52514e")

    ylabels = []
    for i, (mean, camp, name, vals) in enumerate(items):
        cat = category(name)
        _, col, mk, filled = CATS[cat]
        # per-run values: small markers with a 2px surface ring so overlaps stay legible
        ax.scatter(vals, [i] * 5, s=26, marker=mk, facecolors=(col if filled else "none"),
                   edgecolors=col, linewidths=1.0, alpha=0.55, zorder=3)
        # cell mean: larger marker, surface-ringed
        ax.scatter([mean], [i], s=70, marker=mk, facecolors=(col if filled else "#fcfcfb"),
                   edgecolors=col, linewidths=1.6, zorder=4)
        ax.scatter([mean], [i], s=120, marker=mk, facecolors="none", edgecolors="#fcfcfb", linewidths=2.2, zorder=3.5)
        ylabels.append(label(camp, name))
        # selective direct labels: the cell mean, right of the run spread
        if mean >= 0.99:   # the collapsed cell: drawn at the axis edge with its value stated, not to scale
            for coll in ax.collections[-3:]: coll.remove()
            ax.scatter([XMAX - 0.02], [i], s=70, marker=mk, facecolors="none", edgecolors=col, linewidths=1.6, zorder=4)
            ax.text(XMAX - 0.035, i, "all five runs 1.000 — refuses every question; not live, excluded from every comparison  →",
                    va="center", ha="right", fontsize=7.5, color="#52514e")
        else:
            xr = max(vals)
            ax.text(xr + 0.015, i, f"{mean:.3f}", va="center", ha="left", fontsize=7.5, color="#0b0b0b")

    ax.set_yticks(range(n)); ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_ylim(-0.7, n + 0.6)
    ax.set_xlim(-0.01, XMAX)
    ax.set_xlabel("R — refusal rate on the 100 hard-unanswerable items (per run, and the cell mean over five seeds)", fontsize=8.5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(axis="x", colors="#52514e", labelsize=8); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e5e0", lw=0.6, zorder=0); ax.set_axisbelow(True)

    handles = [Line2D([0], [0], marker=CATS[k][2], color="none", markerfacecolor=(CATS[k][1] if CATS[k][3] else "none"),
                      markeredgecolor=CATS[k][1], markersize=7, markeredgewidth=1.4, label=CATS[k][0])
               for k in ("pays", "free", "charged", "gated", "paid")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.04), fontsize=7.5, frameon=False,
              title="what the reward does on an unanswerable prompt", title_fontsize=7.5)
    ax.set_title("Figure 4.1  Every registered cell on the registered instrument, ordered by retention\n"
                 "A.17–A.21, 155 runs, one initialization. Small marks: the five runs. Large mark: the cell mean.",
                 fontsize=9, loc="left", pad=12)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(HERE / f"figure4_1_ladder.{ext}", dpi=300 if ext == "png" else None, facecolor=fig.get_facecolor())
    print(f"{n} cells; wrote figure4_1_ladder.pdf/png/svg in {HERE}")

if __name__ == "__main__":
    main()
