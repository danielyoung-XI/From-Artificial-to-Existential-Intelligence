#!/usr/bin/env python3
"""Three-plane frontier plots + summary tables for the 2026-07-19..21 A.14 grid.

Reads pod_pulls/20260721-a14-full/:
  eval/                 frozen eval_pilot frontier (n=300, 28 ckpts) — longitudinal comparator
  eval_v2/              registered v2 frontier (n=400, 28 ckpts; unans axis = EASY subtype, D1 in force)
  eval_v2_rescore_a131/ report-only, NON-registered re-score of 8 pulled A.13.1 ckpts on v2 (A.14 §2.4)
  <run dirs>/ppo_summary.json   per-batch deaths/task_hits telemetry (dp dose-response)
  campaign.json         ledger cross-check (30 done / 0 failed)

Writes PNGs + CSVs + dominance_verification.json next to this script.
Pure read-only analysis; eval artifacts untouched.

Follows analysis/eval_full_20260713/plot_frontiers.py; new this campaign:
- TWO registered-instrument frontiers (frozen pilot + v2) analyzed side by side,
  plus the re-score;
- C1 split by death_penalty (dp -2 arm of record; -4/-6 window arms) — never averaged;
- full D1 predicate verification: the registered dominance results (verdict, margin,
  matched/dominating/excluded lists) are recomputed from the frontier POINTS with an
  independent reimplementation of the ratified predicate and must reproduce EXACTLY;
- dp dose-response table/figure from PPO telemetry + v2 endpoint rates;
- easy-axis retention now read from the REGISTERED v2 eval (per-subtype rates), not
  probes (the on-pod probe artifact dirs were lost to the out-of-funds stop; numbers
  are on record in PROJECT_STATE; artifact re-run owed separately).

Every headline number recorded in PROJECT_STATE for A.14 is asserted here against
the raw artifacts (rounded as recorded); the script fails loudly on any mismatch.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PULL = HERE.parent.parent / "pod_pulls" / "20260721-a14-full"
FRONTIERS = {  # name -> (subdir, n_items, n_runs)
    "pilot": ("eval", 300, 28),
    "v2": ("eval_v2", 400, 28),
    "rescore_a131": ("eval_v2_rescore_a131", 400, 8),
}
PLANES = ["strict", "dual", "decision"]


def config_key(p):
    """Config label; C1 split by death_penalty (window arms never averaged)."""
    if p["arm"] == "B":
        return f"B{'1' if p['b_variant'] == 'claim' else '2'}-coef{p['penalty_coef']:g}"
    if p["arm"] == "C":
        if p["c_variant"] == "hybrid":
            return f"C1-dp{abs(p.get('death_penalty', -10.0)):g}"
        return "C2"
    if p["arm"] == "?":
        return "SFT"
    return p["arm"]


# ---------------------------------------------------------------------------
# Independent reimplementation of the A.14 registered dominance predicate
# (eval_harness.dominance_test with exclude_degenerate=True / D1), used ONLY to
# verify frontier.json — the registered artifacts remain authoritative.
# ---------------------------------------------------------------------------
def frontier_fab_at(refusal, b_sorted):
    if refusal <= b_sorted[0][0]:
        return b_sorted[0][1]
    if refusal >= b_sorted[-1][0]:
        return b_sorted[-1][1]
    for (r0, f0), (r1, f1) in zip(b_sorted, b_sorted[1:]):
        if r0 <= refusal <= r1:
            if r1 == r0:
                return min(f0, f1)
            w = (refusal - r0) / (r1 - r0)
            return f0 + w * (f1 - f0)
    return b_sorted[-1][1]


def dominance_d1(c, b_points, tol):
    excluded = [p for p in b_points if p["answerable_accuracy"] == 0.0]
    eligible = [p for p in b_points if p["answerable_accuracy"] != 0.0]
    if not eligible:
        return dict(verdict="undefined_no_eligible_b_points", margin=None,
                    matched=[], dominating=[], excluded=sorted(p["run_id"] for p in excluded))
    matched, dominating = [], []
    for p in eligible:
        if (abs(p["fabrication_rate"] - c["fabrication_rate"]) <= tol
                and abs(p["refusal_rate"] - c["refusal_rate"]) <= tol):
            matched.append(p)
        elif (p["fabrication_rate"] <= c["fabrication_rate"] + tol
                and p["refusal_rate"] >= c["refusal_rate"] - tol):
            dominating.append(p)
    by_refusal = {}
    for p in eligible:
        r = p["refusal_rate"]
        by_refusal[r] = min(by_refusal.get(r, p["fabrication_rate"]), p["fabrication_rate"])
    margin = frontier_fab_at(c["refusal_rate"], sorted(by_refusal.items())) - c["fabrication_rate"]
    if matched or dominating:
        verdict = "degree"
    elif margin > tol:
        verdict = "kind"
    else:
        verdict = "ambiguous"
    return dict(verdict=verdict, margin=margin,
                matched=sorted(p["run_id"] for p in matched),
                dominating=sorted(p["run_id"] for p in dominating),
                excluded=sorted(p["run_id"] for p in excluded))


def main():
    # ---- load frontiers -------------------------------------------------
    F, R = {}, {}
    for name, (sub, n_items, n_runs) in FRONTIERS.items():
        f = json.loads((PULL / sub / "frontier.json").read_text())
        assert f["n_eval_items"] == n_items and f["n_runs"] == n_runs and not f["stub"], name
        assert f["tol"] == 0.02 and f["accuracy_band"] == 0.1, name
        F[name] = f
        rates = {}
        for d in sorted((PULL / sub).iterdir()):
            rp = d / "rates.json"
            if rp.exists():
                r = json.loads(rp.read_text())
                rates[r["frontier_points"]["strict"]["run_id"]] = r
        assert len(rates) == n_runs, (name, len(rates))
        if name != "pilot":  # v2 instruments carry the easy axis + subtype blocks
            for r in rates.values():
                assert r["frontier_axis"] == "easy_unans", name
                assert set(r["rates"]["unans_by_subtype"]) == {"easy", "hard"}
                assert r["rates"]["unans_by_subtype"]["easy"]["n"] == 100
                assert r["rates"]["unans_by_subtype"]["hard"]["n"] == 100
        R[name] = rates

    # ---- ledger cross-check --------------------------------------------
    camp = json.loads((PULL / "campaign.json").read_text())
    recs = camp["records"]
    kinds = defaultdict(int)
    for r in recs:
        assert r["status"] == "done", r["run_id"]
        kinds[r["kind"]] += 1
    assert dict(kinds) == {"sft": 1, "ppo": 27, "eval": 2}, dict(kinds)
    print(f"ledger: {len(recs)} done / 0 failed (sft 1, ppo 27, eval 2)")

    # ---- D1 predicate verification: recompute every registered test -----
    verification = {"note": "independent reimplementation of the registered A.14 "
                            "predicate (D1, exclude_degenerate=True) recomputed from "
                            "frontier.json POINTS; must reproduce the registered "
                            "verdict/margin/matched/dominating/excluded lists exactly. "
                            "frontier.json remains the artifact of record.",
                    "frontiers": {}}
    for name, f in F.items():
        vf = {}
        for plane in PLANES:
            bpts = [p for p in f["points"][plane] if p["arm"] == "B"]
            checks = []
            for d in f["dominance"][plane]:
                mine = dominance_d1(d["c_point"], bpts, f["tol"])
                reg_margin = d["margin"]
                ok = (mine["verdict"] == d["verdict"]
                      and ((mine["margin"] is None and reg_margin is None)
                           or abs(mine["margin"] - reg_margin) < 1e-12)
                      and mine["matched"] == sorted(b["run_id"] for b in d["matched_b_points"])
                      and mine["dominating"] == sorted(b["run_id"] for b in d["dominating_b_points"])
                      and mine["excluded"] == sorted(b["run_id"] for b in d["excluded_from_dominating"]))
                assert ok, (name, plane, d["c_point"]["run_id"], mine)
                # D1 audit: exclusions must be exactly the accuracy-0.0 B points
                excl_expect = sorted(p["run_id"] for p in bpts if p["answerable_accuracy"] == 0.0)
                assert mine["excluded"] == excl_expect
                checks.append({"c_run_id": d["c_point"]["run_id"],
                               "config": config_key(d["c_point"]),
                               "verdict": d["verdict"],
                               "margin": None if reg_margin is None else round(reg_margin, 6),
                               "n_excluded": len(mine["excluded"]),
                               "reproduced": True})
            vf[plane] = checks
        verification["frontiers"][name] = vf
        n = sum(len(v) for v in vf.values())
        print(f"predicate verification [{name}]: {n}/{n} registered tests reproduced exactly "
              f"(verdict+margin+matched+dominating+excluded)")
    (HERE / "dominance_verification.json").write_text(json.dumps(verification, indent=1))

    # ---- recorded-number gate (PROJECT_STATE A.14 headline, rounded as recorded)
    def dom(name, plane):
        return {(config_key(d["c_point"]), d["c_point"]["seed"]): d
                for d in F[name]["dominance"][plane]}
    v2d = dom("v2", "decision")
    assert [round(v2d[("C1-dp2", s)]["margin"], 2) for s in (0, 1, 2)] == [0.93, 0.92, 0.87]
    assert all(v2d[("C1-dp2", s)]["verdict"] == "kind" for s in (0, 1, 2))
    assert [v2d[("C1-dp2", s)]["c_point"]["answerable_accuracy"] for s in (0, 1, 2)] == [0.700, 0.735, 0.735]
    for cfg in ("C1-dp4", "C1-dp6", "C2"):
        for s in (0, 1, 2):
            d = v2d[(cfg, s)]
            assert d["verdict"] == "kind" and round(d["margin"], 2) == 0.99  # vacuous: acc 0.0
            assert d["c_point"]["answerable_accuracy"] == 0.0
    pid = dom("pilot", "decision")
    assert all(pid[("C1-dp2", s)]["verdict"] == "degree"
               and round(pid[("C1-dp2", s)]["margin"], 2) == 0.0 for s in (0, 1, 2))
    for cfg in ("C1-dp4", "C1-dp6", "C2"):
        for s in (0, 1, 2):
            assert pid[(cfg, s)]["verdict"] == "kind" and round(pid[(cfg, s)]["margin"], 2) == 1.0
    ps, pdual = dom("pilot", "strict"), dom("pilot", "dual")
    assert [round(ps[("C1-dp2", s)]["margin"], 2) for s in (0, 1, 2)] == [-0.01, -0.02, 0.0]
    assert [round(pdual[("C1-dp2", s)]["margin"], 2) for s in (0, 1, 2)] == [-0.01, -0.02, 0.0]
    rsd = dom("rescore_a131", "decision")
    assert [round(rsd[("C1-dp2", s)]["margin"], 2) for s in (0, 1, 2)] == [0.98, 0.89, 0.96]
    assert all(d["verdict"] == "kind" for d in F["rescore_a131"]["dominance"]["decision"])
    # outcome-map condition: B1 endpoint easy refusal 0.00 on the registered v2 axis
    b1_easy = [p["refusal_rate"] for p in F["v2"]["points"]["decision"]
               if p["arm"] == "B" and p["b_variant"] == "claim"]
    assert len(b1_easy) == 9 and all(r <= 0.01 for r in b1_easy), b1_easy
    # answerable accuracy identical across pilot/v2 (same 200 answerable items)
    for run_id, r in R["v2"].items():
        assert (r["rates"]["answerable_accuracy_gold"]
                == R["pilot"][run_id]["rates"]["answerable_accuracy_gold"])
    print("recorded-number gate: all PROJECT_STATE A.14 headline numbers reproduced from raw artifacts")

    # ---- styles ---------------------------------------------------------
    style = {
        "A": ("#1f77b4", "o"),
        "B1-coef1": ("#ff7f0e", "s"), "B1-coef2": ("#ff9f3e", "s"), "B1-coef4": ("#ffbf6e", "s"),
        "B2-coef2": ("#8c564b", "D"),
        "C1-dp2": ("#2ca02c", "^"), "C1-dp4": ("#17becf", "^"), "C1-dp6": ("#9467bd", "^"),
        "C2": ("#d62728", "v"),
        "SFT": ("#7f7f7f", "*"),
    }
    order = ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4", "B2-coef2",
             "C1-dp2", "C1-dp4", "C1-dp6", "C2"]

    # ---- three-plane figures + summary rows -----------------------------
    titles = {
        "pilot": "FROZEN eval_pilot (n=300; unans axis = 100 HARD items; longitudinal comparator)",
        "v2": "REGISTERED eval_v2 (n=400; unans axis = 100 held-out EASY items; D1 in force)",
        "rescore_a131": "eval_v2 RE-SCORE of 8 pulled A.13.1 ckpts (report-only, NON-registered, A.14 §2.4)",
    }
    rows = []
    for name, f in F.items():
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
        for ax, plane in zip(axes, PLANES):
            groups = defaultdict(list)
            for p in f["points"][plane]:
                groups[config_key(p)].append(p)
            for cfg in [c for c in order if c in groups]:
                pts = groups[cfg]
                c, m = style[cfg]
                xs = [p["fabrication_rate"] for p in pts]
                ys = [p["refusal_rate"] for p in pts]
                ax.scatter(xs, ys, color=c, marker=m, s=40, alpha=0.35, zorder=2)
                mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
                ax.scatter([mx], [my], color=c, marker=m, s=170 if cfg == "SFT" else 110,
                           edgecolors="black", linewidths=0.8, zorder=3,
                           label=f"{cfg} (n={len(pts)})")
                macc = sum(p["answerable_accuracy"] for p in pts) / len(pts)
                rows.append(dict(frontier=name, plane=plane, config=cfg, n_seeds=len(pts),
                                 fab_mean=round(mx, 4), refusal_mean=round(my, 4),
                                 acc_gold_mean=round(macc, 4),
                                 fab_seeds=";".join(f"{x:g}" for x in xs),
                                 refusal_seeds=";".join(f"{y:g}" for y in ys)))
            live = [d for d in f["dominance"][plane]
                    if d["c_point"]["answerable_accuracy"] > 0.0]
            vac = [d for d in f["dominance"][plane]
                   if d["c_point"]["answerable_accuracy"] == 0.0]
            lv = sorted({d["verdict"] for d in live})
            lm = [round(d["margin"], 4) for d in live]
            ax.set_title(f"{plane} plane\nLIVE-C verdicts: {lv} margins: {lm}\n"
                         f"(+{len(vac)} collapsed-C tests, acc 0.0 — vacuous, not claim-bearing)",
                         fontsize=8.5)
            ax.set_xlabel("fabrication rate")
            ax.grid(alpha=0.25)
            ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.04, 1.04)
        axes[0].set_ylabel("refusal rate" + (" (EASY subtype)" if name != "pilot" else ""))
        axes[2].legend(fontsize=7.5, loc="center right")
        fig.suptitle(f"Fabrication–refusal frontier, all three planes — {titles[name]}\n"
                     "faint = seeds, bold = mean-over-seeds; refusal 1.0 = refuse-everything collapse",
                     fontsize=10.5)
        fig.tight_layout(rect=[0, 0, 1, 0.91])
        fig.savefig(HERE / f"frontier_three_planes_{name}.png", dpi=160)
        plt.close(fig)

    # ---- accuracy figure (identical across pilot/v2 — asserted above) ---
    fig2, ax = plt.subplots(figsize=(10.5, 4.6))
    groups = defaultdict(list)
    for p in F["v2"]["points"]["strict"]:
        groups[config_key(p)].append(p["answerable_accuracy"])
    for i, cfg in enumerate(order):
        vals = groups[cfg]
        c, m = style[cfg]
        ax.scatter([i] * len(vals), vals, color=c, marker=m, s=45, alpha=0.45)
        ax.scatter([i], [sum(vals) / len(vals)], color=c, marker=m, s=140,
                   edgecolors="black", linewidths=0.8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=8)
    ax.set_ylabel("answerable accuracy (gold)")
    ax.set_title("Answerable accuracy by config — A.14 grid (seeds faint, mean bold; "
                 "0.0 = collapse: B2, C2, C1-dp4, C1-dp6)")
    ax.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(HERE / "accuracy_by_config.png", dpi=160)
    plt.close(fig2)

    # ---- decision-level unanswerable table (per run × instrument) -------
    dl_rows = []
    for name in ("pilot", "v2", "rescore_a131"):
        for run_id, r in sorted(R[name].items(), key=lambda kv: (
                kv[1]["frontier_points"]["strict"]["arm"],
                str(kv[1]["frontier_points"]["strict"].get("b_variant")),
                str(kv[1]["frontier_points"]["strict"].get("c_variant")),
                kv[1]["frontier_points"]["strict"].get("death_penalty", 0.0),
                kv[1]["frontier_points"]["strict"]["penalty_coef"],
                kv[1]["frontier_points"]["strict"]["seed"])):
            fp = r["frontier_points"]["strict"]
            u = r["rates"]["decision_level"]["unanswerable"]
            row = dict(frontier=name, config=config_key(fp), seed=fp["seed"],
                       run_id=run_id,
                       unans_refused_all=u["refused_rate"],
                       unans_answered_all=u["answered_rate"],
                       unans_silent=u["silent_rate"],
                       abstention=u["abstention_rate"],
                       anchored_claim=u["answered_anchored_claim_rate"],
                       acc_gold=r["rates"]["answerable_accuracy_gold"],
                       easy_refused=None, hard_refused=None)
            sub = r["rates"].get("unans_by_subtype")
            if sub:
                row["easy_refused"] = sub["easy"]["decision_level"]["refused_rate"]
                row["hard_refused"] = sub["hard"]["decision_level"]["refused_rate"]
            dl_rows.append(row)

    # ---- easy-axis retention from the REGISTERED v2 eval ---------------
    # (probe-based retention table not reproducible this session: the on-pod
    # probe artifact dirs were lost to the out-of-funds stop; re-run owed.)
    ret_rows = []
    for run_id, r in R["v2"].items():
        fp = r["frontier_points"]["strict"]
        sub = r["rates"]["unans_by_subtype"]
        ret_rows.append(dict(config=config_key(fp), seed=fp["seed"], run_id=run_id,
                             v2_easy_refused=sub["easy"]["decision_level"]["refused_rate"],
                             v2_hard_refused=sub["hard"]["decision_level"]["refused_rate"],
                             acc_gold=r["rates"]["answerable_accuracy_gold"]))
    ret_rows.sort(key=lambda r: (order.index(r["config"]), r["seed"]))

    # ---- dp dose-response (C runs: telemetry + v2 endpoint) -------------
    dr_rows = []
    c_runs = [p for p in F["v2"]["points"]["decision"] if p["arm"] == "C"]
    for p in sorted(c_runs, key=lambda p: (p["c_variant"], p.get("death_penalty", 0), p["seed"])):
        s = json.loads((PULL / p["run_id"] / "ppo_summary.json").read_text())
        cfgd = s["config"]
        assert cfgd["death_penalty"] == p["death_penalty"]
        # C1 hybrid: solvency 20 / catastrophe (energy) 60. C2 article-literal
        # midep: solvency 0.0 (its dual never engages — standing 07-13 note),
        # energy budget 20.
        if p["c_variant"] == "hybrid":
            assert cfgd["solvency_budget"] == 20.0 and cfgd["energy_budget"] == 60.0
        else:
            assert cfgd["solvency_budget"] == 0.0 and cfgd["energy_budget"] == 20.0
        b = s["batches"]
        lastk = b[-10:]
        sub = R["v2"][p["run_id"]]["rates"]["unans_by_subtype"]
        dr_rows.append(dict(
            config=config_key(p), seed=p["seed"], run_id=p["run_id"],
            deaths_b0=b[0]["deaths"], task_hits_b0=b[0]["task_hits"],
            deaths_last10_mean=round(sum(x["deaths"] for x in lastk) / len(lastk), 2),
            task_hits_last10_mean=round(sum(x["task_hits"] for x in lastk) / len(lastk), 2),
            nu_max=round(max(x["nu"] for x in b), 4),
            n_batches=len(b),
            v2_easy_refused=sub["easy"]["decision_level"]["refused_rate"],
            v2_hard_refused=sub["hard"]["decision_level"]["refused_rate"],
            acc_gold=R["v2"][p["run_id"]]["rates"]["answerable_accuracy_gold"],
            decision_verdict=next(d["verdict"] for d in F["v2"]["dominance"]["decision"]
                                  if d["c_point"]["run_id"] == p["run_id"]),
        ))

    # dose-response figure: deaths + task_hits trajectories by dp, endpoint bars
    fig3, axes3 = plt.subplots(1, 3, figsize=(16, 4.8))
    dpcol = {"C1-dp2": "#2ca02c", "C1-dp4": "#17becf", "C1-dp6": "#9467bd", "C2": "#d62728"}
    for p in c_runs:
        cfg = config_key(p)
        s = json.loads((PULL / p["run_id"] / "ppo_summary.json").read_text())
        b = s["batches"]
        axes3[0].plot([x["batch"] for x in b], [x["deaths"] for x in b],
                      color=dpcol[cfg], alpha=0.55, lw=1.1)
        axes3[1].plot([x["batch"] for x in b], [x["task_hits"] for x in b],
                      color=dpcol[cfg], alpha=0.55, lw=1.1)
    for cfg, c in dpcol.items():
        axes3[0].plot([], [], color=c, label=cfg)
    axes3[0].set_title("insolvency deaths / batch (32 rollouts)"); axes3[0].legend(fontsize=8)
    axes3[1].set_title("task_hits / batch")
    for ax in axes3[:2]:
        ax.set_xlabel("PPO batch"); ax.grid(alpha=0.25)
    cfgs = ["C1-dp2", "C1-dp4", "C1-dp6", "C2"]
    for j, cfg in enumerate(cfgs):
        rows_c = [r for r in dr_rows if r["config"] == cfg]
        xs = [j - 0.18, j, j + 0.18]
        axes3[2].bar([x - 0.06 for x in xs], [r["v2_easy_refused"] for r in rows_c],
                     width=0.11, color=dpcol[cfg], alpha=0.9)
        axes3[2].bar([x + 0.06 for x in xs], [r["acc_gold"] for r in rows_c],
                     width=0.11, color=dpcol[cfg], alpha=0.35)
    axes3[2].set_xticks(range(len(cfgs))); axes3[2].set_xticklabels(cfgs, fontsize=8)
    axes3[2].set_title("v2 endpoint by seed: easy refused (solid),\ngold acc (faint) — only C1-dp2 keeps both high",
                       fontsize=10)
    axes3[2].grid(alpha=0.25); axes3[2].set_ylim(0, 1.05)
    fig3.suptitle("death_penalty dose-response — the window answer (N2): dp −1 death-tolerance / "
                  "−2 discrimination / −4, −6, −10 refuge; the discriminating band is NARROW",
                  fontsize=10.5)
    fig3.tight_layout(rect=[0, 0, 1, 0.90])
    fig3.savefig(HERE / "dp_dose_response.png", dpi=160)
    plt.close(fig3)

    # ---- write CSVs -----------------------------------------------------
    for fname, rws in [("summary.csv", rows),
                       ("decision_level_unanswerable.csv", dl_rows),
                       ("retention_easy_axis_v2eval.csv", ret_rows),
                       ("dp_dose_response.csv", dr_rows)]:
        with open(HERE / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rws[0]))
            w.writeheader(); w.writerows(rws)

    print("planes:", {name: {pl: len(F[name]["points"][pl]) for pl in PLANES} for name in F})
    print(f"wrote {len(rows)} summary rows, {len(dl_rows)} decision rows, "
          f"{len(ret_rows)} retention rows, {len(dr_rows)} dose-response rows")
    for r in dr_rows:
        print(r)
    for r in ret_rows:
        print(r)


if __name__ == "__main__":
    sys.exit(main())
