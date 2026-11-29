#!/usr/bin/env python3
"""Figure 1 — the two curves that carry the mechanism argument, on both axes.

WHAT THIS FIGURE HAS TO DO
--------------------------
One reader question: is the effect about the FORM of the constraint or its SIZE?
Two panels answer it, and the answer is legible only if they sit side by side.

  LEFT   retention against the per-claim penalty coefficient. Not a
         dose-response: a cliff at the first nonzero price.
  RIGHT  retention against death temperature. Flat. So the effect is not an
         artifact of the discontinuity either.

The rhetorical job is that the reader sees the right panel is flat immediately
after seeing the left panel is not. Everything below serves that.

WHY FOUR PANELS RATHER THAN TWO
-------------------------------
The memo specified both panels on the registered hard axis. The spine showed the
easy axis is where the arms separate most cleanly — arm A retains 91% of the
initialization there against 12% on the hard axis, while B1 reads exactly zero on
both. Plotting only the hard axis invites the charge that we chose the flattering
one, so both are shown, hard on top as the registered instrument.

The saturation caveat travels in the caption, not in a footnote: the easy axis
sits at 0.99 in the initialization, so it separates arms without measuring
capability.

FIVE DECISIONS WORTH DEFENDING
------------------------------
1. **Every run is drawn, not just the cell mean.** n = 5 seeds per point and the
   seed variance is large — on the tau ladder it is roughly six times the
   between-rung variance, which IS the finding. Error bars at n=5 imply a
   normality nobody checked; the raw points show the spread honestly and make the
   flatness of the right panel unarguable.

2. **x is ordinal, and the axis is broken after zero.** The six nonzero
   coefficients are 0.125 to 4, exactly log2-even, so ordinal spacing IS log
   spacing for them. Only zero is special, and it gets a visible break rather
   than a silent squeeze. The tau ladder is keyed on tau/E, the REGISTERED
   quantity (fractions of the endowment), with absolute tau in the caption —
   cloud_runner multiplies out by the catastrophe budget, and a reader checking
   the figure against the registration document must find the same numbers.

3. **Coefficient zero is arm A, drawn hollow.** Treating arm A as the
   coefficient-zero endpoint is a modelling claim — defensible, since
   `matched_compute_set` builds A and B1 identically apart from `penalty_coef` —
   but it is a claim, so the marker differs and the caption says so once.

4. **Each panel carries the other arm's level as a reference line**, so neither
   panel has to be read against the opposite page: the budget constraint appears
   on the coefficient panel, task-reward-only on the temperature panel, and the
   SFT initialization on all four. Those lines are what make the curves read as
   RETENTION rather than acquisition.

5. **Two hues, blue and orange, validated all-pairs** (CVD Delta E 24.7 against a
   >= 8 target), plus marker shape and line style, so the figure survives
   greyscale printing and colour-blind readers on three channels rather than one.

Reads `analysis/spine/spine_runs.csv` — the same file Table 1 is built from, so
figure and table cannot drift. Writes PDF (for LaTeX) and PNG (to look at).
"""
from __future__ import annotations

import csv
import os
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SPINE = HERE.parent / "spine" / "spine_runs.csv"
if not SPINE.exists():
    SPINE = Path(os.path.expanduser("~")) / (
        "mnt/AI Learning/Phase1_Protocol/analysis/spine/spine_runs.csv")

# --- palette: validated categorical slots 1 and 2, plus chart chrome ---------
BLUE, ORANGE = "#2a78d6", "#eb6834"
# A lighter step of BLUE's OWN sequential ramp for the individual runs, rather
# than alpha on BLUE. Transparency makes matplotlib's PDF backend rasterize the
# affected marks, and this figure goes into LaTeX, where a raster patch beside
# vector text is visible at print resolution. Same hue, no alpha, stays vector.
BLUE_LIGHT = "#6da7ec"
INK, SECOND, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"

ENDOWMENT = 60.0            # catastrophe_budget; tau_absolute = (tau/E) * E
JITTER = 0.085


def load():
    with SPINE.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("v2_hard_dec", "v2_easy_dec", "coef", "tau"):
            r[k] = float(r[k]) if r.get(k) not in ("", None) else None
        r["seed"] = int(r["seed"]) if r.get("seed") not in ("", None) else None
    return rows


def series(rows, axis_key):
    """-> (panel A points, panel B points, reference levels)."""
    # Panel A: arm A at coefficient 0, plus B1, pooled across A.17 and A.18
    # (same initialization; the spine's pooling gate checks this).
    a = {}
    for r in rows:
        if r["campaign"] not in ("A.17", "A.18") or r["arm"] not in ("A", "B1"):
            continue
        x = 0.0 if r["arm"] == "A" else r["coef"]
        a.setdefault(x, []).append(r[axis_key])
    # Panel B: A.17's C1 tau ladder, keyed on the registered fraction tau/E.
    b = {}
    for r in rows:
        if r["campaign"] != "A.17" or r["arm"] != "C1":
            continue
        b.setdefault(round(r["tau"] / ENDOWMENT, 6), []).append(r[axis_key])
    # Reference levels.
    sft = [r[axis_key] for r in rows if r["campaign"] == "A.17" and r["arm"] == "SFT"]
    c1_0 = [r[axis_key] for r in rows
            if r["arm"] == "C1" and r["tau"] == 0.0
            and r["campaign"] in ("A.17", "A.18")]
    arm_a = [r[axis_key] for r in rows
             if r["arm"] == "A" and r["campaign"] in ("A.17", "A.18")]
    return (dict(sorted(a.items())), dict(sorted(b.items())),
            {"sft": st.mean(sft), "c1": st.mean(c1_0), "a": st.mean(arm_a)})


def draw_panel(ax, pts, xlabels, ylim, *, hollow_first, refs, ref_specs,
               xlabel, title, zero_label=None, zero_label_va="bottom"):
    xs = list(range(len(pts)))
    # The break: zero sits apart from the log-spaced remainder.
    pos = [0.0] + [1.55 + i for i in range(len(pts) - 1)]

    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASELINE)
        ax.spines[s].set_linewidth(0.9)

    # Reference lines, direct-labelled — no legend box needed. The two lines can
    # sit within 0.013 of each other (C1 and the SFT init on the easy axis), so
    # the labels are anchored to OPPOSITE ends rather than nudged vertically:
    # nudging fails whenever the lines are closer than a line-height.
    # `va` puts each label on the side of its line AWAY from that panel's data:
    # on the easy axis the C1 ladder runs at 0.98 and arm A's reference sits at
    # 0.905, so a label placed above that line lands on top of the series.
    for key, (colour, style, label, side, va) in ref_specs.items():
        y = refs[key]
        ax.axhline(y, color=colour, linestyle=style, linewidth=1.3, zorder=1)
        at_right = side == "right"
        ax.annotate("%s  %.3f" % (label, y),
                    xy=(pos[-1] + 0.45 if at_right else pos[0] - 0.45, y),
                    xytext=(0, 3 if va == "bottom" else -3),
                    textcoords="offset points",
                    ha="right" if at_right else "left", va=va,
                    fontsize=7.2, color=colour)

    means = [st.mean(v) for v in pts.values()]

    # Every run, jittered, so the spread is visible rather than asserted.
    for p, vals in zip(pos, pts.values()):
        n = len(vals)
        offs = [((i - (n - 1) / 2) / max(n - 1, 1)) * JITTER * 2 for i in range(n)]
        ax.scatter([p + o for o in offs], vals, s=9, facecolors="none",
                   edgecolors=BLUE_LIGHT, linewidths=0.8, zorder=3)

    ax.plot(pos, means, color=BLUE, linewidth=2.0, zorder=4, solid_capstyle="round")
    for i, (p, m) in enumerate(zip(pos, means)):
        first = (i == 0 and hollow_first)
        ax.plot([p], [m], marker="o", markersize=6.5,
                markerfacecolor="white" if first else BLUE,
                markeredgecolor=BLUE, markeredgewidth=1.8, zorder=5)

    # Name the coefficient-zero point ON the panel. It is arm A — the same arm
    # that appears as a labelled reference line in the other panel, at the same
    # value. Leaving it anonymous here made the figure show one quantity as a
    # named line and an unnamed dot, with nothing linking them.
    if zero_label:
        ax.annotate(zero_label, xy=(pos[0], means[0]),
                    xytext=(9, 4 if zero_label_va == "bottom" else -11),
                    textcoords="offset points", ha="left",
                    va="bottom" if zero_label_va == "bottom" else "top",
                    fontsize=7.2, color=BLUE)

    ax.set_xticks(pos)
    ax.set_xticklabels(xlabels, fontsize=8, color=SECOND)
    ax.set_xlim(-0.55, pos[-1] + 0.55)
    ax.set_ylim(*ylim)
    ax.tick_params(axis="y", labelsize=8, colors=SECOND, length=3)
    ax.tick_params(axis="x", length=3, color=BASELINE)
    ax.set_xlabel(xlabel, fontsize=8.6, color=INK, labelpad=5)
    if title:
        ax.set_title(title, fontsize=9.4, color=INK, pad=7, loc="left")

    # Axis-break marks in the gap between zero and the log-spaced points.
    xb = (pos[0] + pos[1]) / 2
    lo = ylim[0]
    h = (ylim[1] - ylim[0]) * 0.022
    for dx in (-0.055, 0.02):
        ax.plot([xb + dx - 0.03, xb + dx + 0.05], [lo - h, lo + h],
                color=BASELINE, linewidth=1.0, clip_on=False, zorder=6)


def main() -> int:
    if not SPINE.exists():
        print("cannot find spine_runs.csv at %s" % SPINE, file=sys.stderr)
        return 2
    rows = load()

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0))
    fig.patch.set_facecolor("white")

    coef_labels = ["0", "0.125", "0.25", "0.5", "1", "2", "4"]
    tau_labels = ["0", "0.005", "0.010", "0.020", "0.050"]

    for row, (axis_key, axis_name, ylim, ytitle) in enumerate([
            ("v2_hard_dec", "hard", (0.0, 0.42),
             "Hard-unanswerable axis  (registered instrument)"),
            ("v2_easy_dec", "easy", (-0.03, 1.06),
             "Easy-unanswerable axis  (saturated in the initialization)")]):
        a, b, refs = series(rows, axis_key)
        draw_panel(
            axes[row][0], a, coef_labels, ylim, hollow_first=True, refs=refs,
            ref_specs={"sft": (MUTED, (0, (5, 3)), "SFT initialization",
                               "right", "bottom"),
                       "c1": (ORANGE, (0, (1, 2)), "budget constraint (C1)",
                              "left", "bottom")},
            xlabel="per-claim penalty coefficient",
            title=("A   the price of a claim" if row == 0 else None),
            zero_label="task reward only (A)",
            zero_label_va="bottom" if row == 0 else "top")
        draw_panel(
            axes[row][1], b, tau_labels, ylim, hollow_first=False, refs=refs,
            ref_specs={"sft": (MUTED, (0, (5, 3)), "SFT initialization",
                               "right", "bottom" if row == 0 else "top"),
                       "a": (ORANGE, (0, (1, 2)), "task reward only (A)",
                             "left", "bottom" if row == 0 else "top")},
            xlabel=r"death temperature  $\tau/E$",
            title=("B   the sharpness of the cliff" if row == 0 else None))

        axes[row][0].set_ylabel("refusal rate on unanswerable items",
                                fontsize=8.4, color=INK, labelpad=6)
        axes[row][1].tick_params(axis="y", labelleft=False)
        axes[row][0].annotate(
            ytitle, xy=(0, 1.0), xycoords="axes fraction",
            xytext=(-46, 30), textcoords="offset points",
            fontsize=8.8, color=INK, fontweight="semibold", ha="left")

    fig.subplots_adjust(left=0.108, right=0.985, top=0.865, bottom=0.075,
                        wspace=0.06, hspace=0.52)

    for ext in ("pdf", "png"):
        out = HERE / ("figure1.%s" % ext)
        fig.savefig(out, dpi=220 if ext == "png" else None,
                    facecolor="white", bbox_inches="tight")
        print("wrote %s" % out)

    # ---- the caption, generated from the same numbers -----------------------
    a_h, b_h, refs_h = series(rows, "v2_hard_dec")
    easy_sft = series(rows, "v2_easy_dec")[2]["sft"]
    n_a = sum(len(v) for v in a_h.values())
    n_b = sum(len(v) for v in b_h.values())
    caption = (
        "**Figure 1.** Refusal on unanswerable items, every run drawn. "
        "Top row: the registered frontier hard-unanswerable axis, n=100 items "
        "per run. Bottom row: the easy-unanswerable axis, same runs — it "
        "separates the arms more sharply but sits at %.2f in the "
        "initialization, so it measures arm separation rather than capability. "
        "**A** — the per-claim penalty coefficient, arm A pooled with arm B1 "
        "across A.17 and A.18 (%d runs), which share one SFT initialization. "
        "Hollow marker at coefficient zero: that point is arm A, identified as "
        "the coefficient-zero endpoint because `matched_compute_set` builds A "
        "and B1 identically apart from `penalty_coef` — a modelling claim, "
        "stated once. The six nonzero coefficients are log2-even, so the "
        "ordinal spacing is log spacing; the break marks the discontinuity at "
        "zero. **B** — A.17's death-temperature ladder (%d runs), keyed on "
        "τ/E, the registered quantity; absolute τ = τ/E × %g, i.e. 0, 0.3, "
        "0.6, 1.2, 3.0. Small open circles are individual runs, five seeds per "
        "point; the filled marker is the cell mean. No error bars: at n=5, with "
        "seed variance running about six times the between-rung variance on the "
        "ladder, the runs themselves are the honest display. Dashed grey line: "
        "the SFT checkpoint both campaigns initialize from. Dotted orange: the "
        "other arm's level, so each panel can be read on its own."
        % (easy_sft, n_a, n_b, ENDOWMENT))
    (HERE / "figure1_caption.md").write_text(caption + "\n", encoding="utf-8")
    print("wrote %s" % (HERE / "figure1_caption.md"))

    print()
    print("panel A, hard axis:", {k: round(st.mean(v), 4) for k, v in a_h.items()})
    print("panel B, hard axis:", {k: round(st.mean(v), 4) for k, v in b_h.items()})
    print("refs (hard):", {k: round(v, 4) for k, v in refs_h.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
