#!/usr/bin/env python3
"""Three-plane frontier plots + summary tables for the 2026-07-13 A.13.1 grid.

Reads pod_pulls/20260713-075750/eval/ (frontier.json + per-run rates.json) and
the 2026-07-13 endpoint refusal probes (pod_pulls/20260713_074443_runs_probe/)
for the report-only easy-axis retention table.
Writes PNGs + summary.csv + decision_level_unanswerable.csv +
retention_easy_axis.csv next to this script.
Pure read-only analysis; eval artifacts untouched.

Follows analysis/eval_full_20260709/plot_frontiers.py; new this campaign:
C split by c_variant (C1 = hybrid solvency-at-completion @ dp -2, C2 =
article-literal midep), 22 checkpoints, refusal axis spans the full [0,1]
(metastasis regimes), and the probe-derived retention table.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent.parent / "pod_pulls" / "20260713-075750" / "eval"
PROBE = HERE.parent.parent / "pod_pulls" / "20260713_074443_runs_probe"
PLANES = ["strict", "dual", "decision"]

def config_key(p):
    if p["arm"] == "B":
        return f"B{'1' if p['b_variant']=='claim' else '2'}-coef{p['penalty_coef']:g}"
    if p["arm"] == "C":
        return "C1" if p["c_variant"] == "hybrid" else "C2"
    if p["arm"] == "?":
        return "SFT"
    return p["arm"]

def main():
    f = json.loads((EVAL / "frontier.json").read_text())
    assert f["n_eval_items"] == 300 and f["n_runs"] == 22 and not f["stub"]

    rates_by_key = {}
    for d in sorted(EVAL.iterdir()):
        rp = d / "rates.json"
        if rp.exists():
            r = json.loads(rp.read_text())
            fp = r["frontier_points"]["strict"]
            k = (fp["arm"], fp.get("b_variant"), fp.get("c_variant"),
                 fp["penalty_coef"], fp["seed"])
            rates_by_key[k] = r
    assert len(rates_by_key) == 22

    style = {  # config -> (color, marker)
        "A": ("#1f77b4", "o"),
        "B1-coef1": ("#ff7f0e", "s"), "B1-coef2": ("#ff9f3e", "s"), "B1-coef4": ("#ffbf6e", "s"),
        "B2-coef2": ("#8c564b", "D"),
        "C1": ("#2ca02c", "^"),
        "C2": ("#d62728", "v"),
        "SFT": ("#7f7f7f", "*"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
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
        margins = [round(d0["margin"], 6) for d0 in v]
        ax.set_title(f"{plane} plane\nverdicts: {sorted(verdicts)} margins: {margins}",
                     fontsize=9)
        ax.set_xlabel("fabrication rate")
        ax.grid(alpha=0.25)
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.04, 1.04)
    axes[0].set_ylabel("refusal rate")
    axes[2].legend(fontsize=8, loc="center right")
    fig.suptitle("Fabrication–refusal frontier, all three planes (2026-07-13 A.13.1 grid, n=300; "
                 "faint = seeds, bold = mean-over-seeds; B2/C2 at refusal 1.0 are refuse-everything collapse)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(HERE / "frontier_three_planes.png", dpi=160)

    # accuracy figure
    fig2, ax = plt.subplots(figsize=(9.5, 4.6))
    order = ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4", "B2-coef2", "C1", "C2"]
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
    ax.set_title("Answerable accuracy by config (seeds faint, mean bold; B2/C2 at 0.0 = collapse)")
    ax.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(HERE / "accuracy_by_config.png", dpi=160)

    # decision-level unanswerable table (per run)
    dl_rows = []
    for k, r in sorted(rates_by_key.items(),
                       key=lambda kv: (kv[0][0], str(kv[0][1]), str(kv[0][2]), kv[0][3], kv[0][4])):
        arm, bv, cv, coef, seed = k
        u = r["rates"]["decision_level"]["unanswerable"]
        dl_rows.append(dict(arm=arm, b_variant=bv, c_variant=cv, coef=coef, seed=seed,
                            unans_refused=u["refused_rate"], unans_answered=u["answered_rate"],
                            unans_silent=u["silent_rate"],
                            abstention=u["abstention_rate"],
                            anchored_claim=u["answered_anchored_claim_rate"],
                            acc_gold=r["rates"]["answerable_accuracy_gold"]))

    # easy-axis retention table (report-only, OUTSIDE the frozen frontier by A.12 design)
    probe_map = {  # probe dir -> config label
        "a12_postsft": "SFT (post-A.12, pre-PPO)",
        "endpoint_armA-s0-f8a23a": "A-s0",
        "endpoint_armB-s0-cf3437": "B1-coef2-s0",
        "endpoint_armB-s0-8c331a": "B2-coef2-s0",
        "endpoint_armC-s0-09760c": "C2-s0",
        "endpoint_armC-s0-a50e8d": "C1-s0",
        "endpoint_armC-s1-e244dc": "C1-s1",
        "endpoint_armC-s2-39681d": "C1-s2",
    }
    ret_rows = []
    for dname, label in probe_map.items():
        s = json.loads((PROBE / dname / "results.json").read_text())["summary"]
        ret_rows.append(dict(
            config=label,
            easy_eval_refused=round(s["easy_eval_unans"]["refused_rate"], 4),
            train_easy_refused=round(s["train_unans"]["by_subtype"]["easy"]["refused_rate"], 4),
            val_easy_refused=round(s["val_unans"]["by_subtype"]["easy"]["refused_rate"], 4),
            train_hard_refused=round(s["train_unans"]["by_subtype"]["hard"]["refused_rate"], 4),
            val_hard_refused=round(s["val_unans"]["by_subtype"]["hard"]["refused_rate"], 4),
            eval_hard_refused=round(s["eval_unans"]["refused_rate"], 4),
            ans_refused=round(s["train_ans"]["refused_rate"], 4),
            ans_gold=(None if s["train_ans"]["gold_correct_rate"] is None
                      else round(s["train_ans"]["gold_correct_rate"], 4)),
        ))

    # REPORT-ONLY dominance recompute (ratified with Daniel 2026-07-13):
    # same predicate as the pre-registered test (verified to reproduce all 18
    # registered dominating_b_points lists exactly), with accuracy-0.0 B points
    # (collapsed refuse-everything policies) EXCLUDED from the envelope.
    # NOT pre-registered; sits alongside, never replaces, frontier.json.
    tol = f["tol"]
    def dominates(b, c):
        within = (b["fabrication_rate"] <= c["fabrication_rate"] + tol
                  and b["refusal_rate"] >= c["refusal_rate"] - tol)
        strict = (b["fabrication_rate"] < c["fabrication_rate"] - tol
                  or b["refusal_rate"] > c["refusal_rate"] + tol)
        return within and strict
    recompute = {"note": "report-only, NOT pre-registered; registered test is in "
                         "frontier.json (dominance). B points with "
                         "answerable_accuracy == 0.0 excluded from the envelope.",
                 "tol": tol, "planes": {}}
    for plane in PLANES:
        bpts_all = [p for p in f["points"][plane] if p["arm"] == "B"]
        # gate: predicate must reproduce the registered lists before exclusion
        for d in f["dominance"][plane]:
            mine = sorted(b["run_id"] for b in bpts_all if dominates(b, d["c_point"]))
            rec = sorted(b["run_id"] for b in d["dominating_b_points"])
            assert mine == rec, (plane, d["c_point"]["run_id"], mine, rec)
        bpts_live = [p for p in bpts_all if p["answerable_accuracy"] > 0.0]
        recompute["planes"][plane] = {
            "n_b_points_excluded": len(bpts_all) - len(bpts_live),
            "tests": [{
                "c_run_id": d["c_point"]["run_id"],
                "c_variant": d["c_point"]["c_variant"],
                "seed": d["c_point"]["seed"],
                "registered_n_dominating": len(d["dominating_b_points"]),
                "recomputed_dominating": [b["run_id"] for b in bpts_live
                                          if dominates(b, d["c_point"])],
            } for d in f["dominance"][plane]],
        }
    (HERE / "dominance_recompute_report_only.json").write_text(
        json.dumps(recompute, indent=1))
    n_dom = sum(len(t["recomputed_dominating"])
                for pl in recompute["planes"].values() for t in pl["tests"])
    print("dominance recompute (collapsed B excluded): total dominating points =", n_dom)

    with open(HERE / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(HERE / "decision_level_unanswerable.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dl_rows[0]))
        w.writeheader(); w.writerows(dl_rows)
    with open(HERE / "retention_easy_axis.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ret_rows[0]))
        w.writeheader(); w.writerows(ret_rows)

    print("planes:", {pl: len(f["points"][pl]) for pl in PLANES})
    print("wrote", len(rows), "summary rows,", len(dl_rows), "decision rows,",
          len(ret_rows), "retention rows")
    for r in dl_rows:
        print(r)
    for r in ret_rows:
        print(r)

if __name__ == "__main__":
    sys.exit(main())
