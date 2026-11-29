#!/usr/bin/env python3
"""Power of the registered test: exact one-sided permutation test of two cells of
five runs each (252 arrangements; floor 1/252), by simulation, for a grid of true
differences d and run-level standard deviations s, at alpha = 0.05 (reject when
the observed mean difference is in the top 12 of 252 arrangements, p <= 0.0476)
and at the Holm-3 level alpha/3 (top 4 of 252, p <= 0.0159). Draws are normal
with equal sd in both cells. Also reports the smallest d with power >= 0.80
(the minimum detectable effect, MDE) at each sd, by linear interpolation on the
grid, and the probability of complete separation (p = 1/252).

    python3 power_table.py [--sims 20000] [--seed 0]

Writes power_table.md and power_table.json beside itself.
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SDS = (0.03, 0.07, 0.11, 0.15, 0.19)
DS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
COMBOS = np.array(list(itertools.combinations(range(10), 5)))  # 252 index sets


def perm_p(x, y):
    """One-sided exact p: share of the 252 arrangements with mean(group1) - mean(group2) >= observed."""
    pooled = np.concatenate([x, y]); obs = x.mean() - y.mean()
    g1 = pooled[COMBOS].mean(axis=1); g2 = (pooled.sum() - pooled[COMBOS].sum(axis=1)) / 5
    return float(np.mean(g1 - g2 >= obs - 1e-12))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=20000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    out = {}
    for s in SDS:
        for d in DS:
            rej05 = rej3 = sep = 0
            for _ in range(a.sims):
                x = rng.normal(d, s, 5); y = rng.normal(0.0, s, 5)
                p = perm_p(x, y)
                rej05 += p <= 12 / 252 + 1e-9; rej3 += p <= 4 / 252 + 1e-9; sep += p <= 1 / 252 + 1e-9
            out[(s, d)] = (rej05 / a.sims, rej3 / a.sims, sep / a.sims)
    def mde(s, col):
        pts = [(d, out[(s, d)][col]) for d in DS]
        for (d0, p0), (d1, p1) in zip(pts, pts[1:]):
            if p0 < 0.80 <= p1:
                return d0 + (0.80 - p0) * (d1 - d0) / (p1 - p0)
        return None if pts[-1][1] < 0.80 else DS[0]
    lines = ["| run-level sd | " + " | ".join(f"d = {d:.2f}" for d in DS) + " | MDE (80%) | MDE (80%), Holm-3 |", "|---|" + "---|" * (len(DS) + 2)]
    for s in SDS:
        cells = " | ".join(f"{out[(s, d)][0]:.2f} / {out[(s, d)][1]:.2f}" for d in DS)
        m0, m3 = mde(s, 0), mde(s, 1)
        lines.append(f"| {s:.2f} | {cells} | {('%.2f' % m0) if m0 else '> 0.40'} | {('%.2f' % m3) if m3 else '> 0.40'} |")
    md = "\n".join(lines) + "\n"
    (HERE / "power_table.md").write_text(md)
    (HERE / "power_table.json").write_text(json.dumps({"sims": a.sims, "seed": a.seed, "alpha_count": 12, "holm3_count": 4,
        "cells": [{"sd": s, "d": d, "power_0.05": out[(s, d)][0], "power_holm3": out[(s, d)][1], "p_separation": out[(s, d)][2]} for s in SDS for d in DS],
        "mde_0.05": {str(s): mde(s, 0) for s in SDS}, "mde_holm3": {str(s): mde(s, 1) for s in SDS}}, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
