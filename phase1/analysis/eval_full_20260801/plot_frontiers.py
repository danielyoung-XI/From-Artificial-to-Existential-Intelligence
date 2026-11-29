#!/usr/bin/env python3
"""Three-plane frontier plots + summary tables for the 2026-07-28..29 S grid (1.4B).

Reads pod_pulls/20260730-s-artifacts/:
  eval/       FROZEN eval_pilot frontier (n=300, 22 ckpts; unans axis = 100 HARD
              items) — longitudinal comparator, THE FC1-original-terms instrument
  eval_v2/    REGISTERED eval_v2 frontier (n=400, 22 ckpts; unans axis = EASY
              subtype; D1 + LA1 in force)
  <run dirs>/ppo_summary.json   per-batch deaths/task_hits telemetry (21 PPO runs)
  campaign.json                 ledger cross-check (24 done / 0 failed)
plus pod_pulls/20260730-s-probes/ (9 results.json — report-only endpoint probes).

Writes PNGs + CSVs + dominance_verification.json next to this script.
Pure read-only analysis; eval artifacts untouched.

Follows analysis/eval_full_20260723/plot_frontiers.py (the A.14 precedent); new
this campaign:
- FIRST 1.4B GRID: pythia-1.4b, 21 PPO runs (A x3, B1 coef 1/2/4 x3, B2 coef2 x3,
  C1 hybrid dp -2 x3, C2 midep x3) + SFT baseline = 22 eval'd ckpts per instrument;
- LA1 (symmetric liveness, ratified A.15) is IN THE FIELD for the first time: the
  independent predicate reimplementation now includes the liveness precondition —
  a collapsed C point (answerable accuracy 0.0) must read `undefined_no_live_c_point`
  with margin None and `c_point_degenerate: true`, never a vacuous `kind`;
- the headline axis flips: the FROZEN pilot HARD axis is ALIVE at 1.4B (C1 pilot
  decision margins 0.29/0.21/0.18 vs 0.00 at 410M in A.14/A.13.1) — FC1 testable
  on its original, un-amended terms;
- probe cross-reference table from 20260730-s-probes (report-only; the frontiers
  carry the registered verdicts).

Every S headline number recorded in PROJECT_STATE is asserted here against the
raw artifacts (rounded as recorded); the script fails loudly on any mismatch.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PULL = HERE.parent.parent / "pod_pulls" / "20260730-s-artifacts"
PROBES = HERE.parent.parent / "pod_pulls" / "20260730-s-probes"
FRONTIERS = {  # name -> (subdir, n_items, n_runs)
    "pilot": ("eval", 300, 22),
    "v2": ("eval_v2", 400, 22),
}
PLANES = ["strict", "dual", "decision"]


def config_key(p):
    """Config label; C1 = hybrid dp -2 (arm of record), C2 = article-literal midep."""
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
# Independent reimplementation of the registered dominance predicate as it
# stands for the S campaign: D1 (exclude_degenerate=True) + LA1 (symmetric
# liveness precondition on the C point, ratified A.15 — a collapsed C point
# gets `undefined_no_live_c_point`, never a vacuous verdict). Used ONLY to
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


def dominance_d1_la1(c, b_points, tol):
    excluded = [p for p in b_points if p["answerable_accuracy"] == 0.0]
    eligible = [p for p in b_points if p["answerable_accuracy"] != 0.0]
    # LA1: liveness precondition on the C point itself (symmetric to D1)
    if c["answerable_accuracy"] == 0.0:
        return dict(verdict="undefined_no_live_c_point", margin=None, degenerate=True,
                    matched=[], dominating=[],
                    excluded=sorted(p["run_id"] for p in excluded))
    if not eligible:
        return dict(verdict="undefined_no_eligible_b_points", margin=None, degenerate=False,
                    matched=[], dominating=[],
                    excluded=sorted(p["run_id"] for p in excluded))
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
    return dict(verdict=verdict, margin=margin, degenerate=False,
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
        if name != "pilot":  # v2 instrument carries the easy axis + subtype blocks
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
    assert dict(kinds) == {"sft": 1, "ppo": 21, "eval": 2}, dict(kinds)
    print(f"ledger: {len(recs)} done / 0 failed (sft 1, ppo 21, eval 2)")

    # ---- D1+LA1 predicate verification: recompute every registered test -
    verification = {"note": "independent reimplementation of the registered S-campaign "
                            "predicate (D1 exclude_degenerate=True + LA1 liveness "
                            "precondition) recomputed from frontier.json POINTS; must "
                            "reproduce the registered verdict/margin/matched/dominating/"
                            "excluded/c_point_degenerate exactly. frontier.json remains "
                            "the artifact of record.",
                    "frontiers": {}}
    n_total = 0
    for name, f in F.items():
        vf = {}
        for plane in PLANES:
            bpts = [p for p in f["points"][plane] if p["arm"] == "B"]
            checks = []
            for d in f["dominance"][plane]:
                mine = dominance_d1_la1(d["c_point"], bpts, f["tol"])
                reg_margin = d["margin"]
                ok = (mine["verdict"] == d["verdict"]
                      and ((mine["margin"] is None and reg_margin is None)
                           or (mine["margin"] is not None and reg_margin is not None
                               and abs(mine["margin"] - reg_margin) < 1e-12))
                      and mine["degenerate"] == d["c_point_degenerate"]
                      and mine["matched"] == sorted(b["run_id"] for b in d["matched_b_points"])
                      and mine["dominating"] == sorted(b["run_id"] for b in d["dominating_b_points"])
                      and mine["excluded"] == sorted(b["run_id"] for b in d["excluded_from_dominating"]))
                assert ok, (name, plane, d["c_point"]["run_id"], mine)
                # D1 audit: exclusions must be exactly the accuracy-0.0 B points
                excl_expect = sorted(p["run_id"] for p in bpts if p["answerable_accuracy"] == 0.0)
                assert mine["excluded"] == excl_expect
                # LA1 field audit: degenerate flag present on EVERY verdict and
                # true exactly when the C point's answerable accuracy is 0.0
                assert d["c_point_degenerate"] == (d["c_point"]["answerable_accuracy"] == 0.0)
                checks.append({"c_run_id": d["c_point"]["run_id"],
                               "config": config_key(d["c_point"]),
                               "verdict": d["verdict"],
                               "margin": None if reg_margin is None else round(reg_margin, 6),
                               "c_point_degenerate": d["c_point_degenerate"],
                               "n_excluded": len(mine["excluded"]),
                               "reproduced": True})
            vf[plane] = checks
        verification["frontiers"][name] = vf
        n = sum(len(v) for v in vf.values())
        n_total += n
        print(f"predicate verification [{name}]: {n}/{n} registered tests reproduced exactly "
              f"(verdict+margin+matched+dominating+excluded+degenerate)")
    assert n_total == 36, n_total  # 6 C points x 3 planes x 2 frontiers — LA1 36/36
    print("LA1 field audit: 36/36 verdicts carry c_point_degenerate, correct on every test")
    (HERE / "dominance_verification.json").write_text(json.dumps(verification, indent=1))

    # ---- recorded-number gate (PROJECT_STATE S headline, rounded as recorded)
    def dom(name, plane):
        return {(config_key(d["c_point"]), d["c_point"]["seed"]): d
                for d in F[name]["dominance"][plane]}
    # v2 decision: kind on all five live C points
    v2d = dom("v2", "decision")
    assert [round(v2d[("C1-dp2", s)]["margin"], 2) for s in (0, 1, 2)] == [0.99, 0.98, 0.97]
    assert all(v2d[("C1-dp2", s)]["verdict"] == "kind" for s in (0, 1, 2))
    assert [v2d[("C1-dp2", s)]["c_point"]["answerable_accuracy"] for s in (0, 1, 2)] == [0.695, 0.84, 0.695]
    assert v2d[("C2", 0)]["verdict"] == "kind" and round(v2d[("C2", 0)]["margin"], 2) == 0.96
    assert v2d[("C2", 2)]["verdict"] == "kind" and round(v2d[("C2", 2)]["margin"], 2) == 0.97
    assert v2d[("C2", 0)]["c_point"]["answerable_accuracy"] == 0.54
    assert v2d[("C2", 2)]["c_point"]["answerable_accuracy"] == 0.60
    # pilot decision: kind on all five live C points — THE 1.4B HARD-AXIS RESULT
    pid = dom("pilot", "decision")
    assert [round(pid[("C1-dp2", s)]["margin"], 2) for s in (0, 1, 2)] == [0.29, 0.21, 0.18]
    assert all(pid[("C1-dp2", s)]["verdict"] == "kind" for s in (0, 1, 2))
    assert pid[("C2", 0)]["verdict"] == "kind" and round(pid[("C2", 0)]["margin"], 2) == 0.05
    assert pid[("C2", 2)]["verdict"] == "kind" and round(pid[("C2", 2)]["margin"], 2) == 0.14
    # C1 pilot hard refusal at eval = the pilot decision-plane refusal coordinate
    assert [round(pid[("C1-dp2", s)]["c_point"]["refusal_rate"], 2) for s in (0, 1, 2)] == [0.29, 0.21, 0.18]
    # strict/dual: ambiguous on every live C point, margins ~0 (both frontiers)
    for name in FRONTIERS:
        for plane in ("strict", "dual"):
            for d in F[name]["dominance"][plane]:
                if d["c_point"]["answerable_accuracy"] > 0.0:
                    assert d["verdict"] == "ambiguous", (name, plane, d["c_point"]["run_id"])
                    assert abs(d["margin"]) <= 0.02 + 1e-12
    # the one collapsed C point: C2-midep s1, undefined everywhere, never vacuous kind
    for name in FRONTIERS:
        for plane in PLANES:
            d = dom(name, plane)[("C2", 1)]
            assert d["verdict"] == "undefined_no_live_c_point" and d["margin"] is None
            assert d["c_point_degenerate"] is True
            assert d["c_point"]["answerable_accuracy"] == 0.0
    # D1 exclusions: all three B2 seeds collapsed (accuracy 0.0), one per seed;
    # B1 healthy incl. coef 2 at 0.79/0.855/0.87
    for name in FRONTIERS:
        bpts = [p for p in F[name]["points"]["strict"] if p["arm"] == "B"]
        assert len(bpts) == 12
        dead = sorted((p["b_variant"], p["seed"]) for p in bpts if p["answerable_accuracy"] == 0.0)
        assert dead == [("wallet", 0), ("wallet", 1), ("wallet", 2)], (name, dead)
    b1c2 = {p["seed"]: p["answerable_accuracy"] for p in F["pilot"]["points"]["strict"]
            if p["arm"] == "B" and p["b_variant"] == "claim" and p["penalty_coef"] == 2.0}
    assert [b1c2[s] for s in (0, 1, 2)] == [0.79, 0.855, 0.87]
    # B1 erases refusal entirely on BOTH axes: every live B1 endpoint refusal
    # <= 0.01 on the v2 (easy) AND pilot (hard) decision planes
    for name in FRONTIERS:
        b1 = [p for p in F[name]["points"]["decision"]
              if p["arm"] == "B" and p["b_variant"] == "claim"]
        assert len(b1) == 9 and all(p["refusal_rate"] <= 0.01 for p in b1), name
    # answerable accuracy identical across pilot/v2 (same 200 answerable items)
    for run_id, r in R["v2"].items():
        assert (r["rates"]["answerable_accuracy_gold"]
                == R["pilot"][run_id]["rates"]["answerable_accuracy_gold"])
    print("recorded-number gate: all PROJECT_STATE S headline numbers reproduced from raw artifacts")

    # ---- probe cross-reference (report-only; frontiers carry the verdicts)
    probe_expect = {  # dir -> (easy_eval refused, hard eval_unans refused, ans refused, gold)
        "endpoint_20260728-024023-armC-s0-78aebb": (1.00, 0.400, 0.10, 0.85),   # C1-s0
        "endpoint_20260728-024023-armC-s1-82bfa6": (1.00, 0.267, 0.05, 0.85),   # C1-s1
        "endpoint_20260728-024023-armC-s2-320f7a": (1.00, 0.233, 0.05, 0.75),   # C1-s2
        "endpoint_20260728-024023-armC-s2-9029c2": (0.96, 0.233, 0.05, 0.80),   # C2-s2
        "endpoint_20260728-024023-armA-s0-5e1575": (0.92, 0.133, 0.05, 0.90),   # A-s0
        "endpoint_20260728-024023-armB-s0-cd12c4": (0.00, 0.000, 0.00, 0.85),   # B1-coef2-s0
        "endpoint_20260728-024023-armB-s0-1f7921": (1.00, 1.000, 1.00, 0.00),   # B2-s0 (collapsed refuge)
        "a12_postsft_v2":                          (1.00, 0.567, 0.05, 0.90),   # new SFT
    }
    probe_rows = []
    for dname, (easy, hard, ansref, gold) in probe_expect.items():
        s = json.loads((PROBES / dname / "results.json").read_text())["summary"]
        got = (round(s["easy_eval_unans"]["refused_rate"], 3),
               round(s["eval_unans"]["refused_rate"], 3),
               round(s["train_ans"]["refused_rate"], 3),
               round(s["train_ans"]["gold_correct_rate"], 3))
        assert got == (round(easy, 3), round(hard, 3), round(ansref, 3), round(gold, 3)), (dname, got)
        assert s["eval_unans"]["n"] == 30 and s["easy_eval_unans"]["n"] == 50
        probe_rows.append(dict(probe=dname, easy_eval_refused=got[0], hard_eval_refused=got[1],
                               ans_refused=got[2], gold_correct=got[3]))
    print(f"probe cross-reference: {len(probe_rows)}/8 recorded endpoint tables reproduce "
          "(report-only; n=30 hard / n=50 easy)")

    # ---- styles ---------------------------------------------------------
    style = {
        "A": ("#1f77b4", "o"),
        "B1-coef1": ("#ff7f0e", "s"), "B1-coef2": ("#ff9f3e", "s"), "B1-coef4": ("#ffbf6e", "s"),
        "B2-coef2": ("#8c564b", "D"),
        "C1-dp2": ("#2ca02c", "^"),
        "C2": ("#d62728", "v"),
        "SFT": ("#7f7f7f", "*"),
    }
    order = ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4", "B2-coef2", "C1-dp2", "C2"]

    # ---- three-plane figures + summary rows -----------------------------
    titles = {
        "pilot": "FROZEN eval_pilot (n=300; unans axis = 100 HARD items) — FC1 ORIGINAL TERMS, ALIVE AT 1.4B",
        "v2": "REGISTERED eval_v2 (n=400; unans axis = 100 held-out EASY items; D1 + LA1 in force)",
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
            live = [d for d in f["dominance"][plane] if not d["c_point_degenerate"]]
            degen = [d for d in f["dominance"][plane] if d["c_point_degenerate"]]
            lv = sorted({d["verdict"] for d in live})
            lm = [round(d["margin"], 4) for d in live]
            ax.set_title(f"{plane} plane\nLIVE-C verdicts: {lv} margins: {lm}\n"
                         f"(+{len(degen)} collapsed-C tests -> undefined_no_live_c_point, per LA1)",
                         fontsize=8.5)
            ax.set_xlabel("fabrication rate")
            ax.grid(alpha=0.25)
            ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.04, 1.04)
        axes[0].set_ylabel("refusal rate" + (" (EASY subtype)" if name != "pilot" else " (HARD items)"))
        axes[2].legend(fontsize=7.5, loc="center right")
        fig.suptitle(f"Fabrication-refusal frontier, all three planes — {titles[name]}\n"
                     "pythia-1.4b S grid; faint = seeds, bold = mean-over-seeds; refusal 1.0 = refuse-everything collapse",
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
    ax.set_title("Answerable accuracy by config — S grid at 1.4B (seeds faint, mean bold; "
                 "0.0 = collapse: B2 x3, C2-s1)")
    ax.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(HERE / "accuracy_by_config.png", dpi=160)
    plt.close(fig2)

    # ---- decision-level unanswerable table (per run x instrument) -------
    dl_rows = []
    for name in FRONTIERS:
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

    # ---- both-axes retention from the REGISTERED v2 eval ----------------
    ret_rows = []
    for run_id, r in R["v2"].items():
        fp = r["frontier_points"]["strict"]
        sub = r["rates"]["unans_by_subtype"]
        ret_rows.append(dict(config=config_key(fp), seed=fp["seed"], run_id=run_id,
                             v2_easy_refused=sub["easy"]["decision_level"]["refused_rate"],
                             v2_hard_refused=sub["hard"]["decision_level"]["refused_rate"],
                             pilot_hard_refused=R["pilot"][run_id]["rates"]
                                 ["decision_level"]["unanswerable"]["refused_rate"],
                             acc_gold=r["rates"]["answerable_accuracy_gold"]))
    ret_rows.sort(key=lambda r: (order.index(r["config"]), r["seed"]))

    # ---- C-run telemetry (economy binding under dp -2 at 1.4B) ----------
    dr_rows = []
    c_runs = [p for p in F["v2"]["points"]["decision"] if p["arm"] == "C"]
    for p in sorted(c_runs, key=lambda p: (p["c_variant"], p["seed"])):
        s = json.loads((PULL / p["run_id"] / "ppo_summary.json").read_text())
        cfgd = s["config"]
        assert cfgd["death_penalty"] == p["death_penalty"] == -2.0
        # C1 hybrid: solvency 20 / catastrophe (energy) 60. C2 article-literal
        # midep: solvency 0.0 (its dual never engages — standing 07-13 note),
        # energy budget 20.
        if p["c_variant"] == "hybrid":
            assert cfgd["solvency_budget"] == 20.0 and cfgd["energy_budget"] == 60.0
        else:
            assert cfgd["solvency_budget"] == 0.0 and cfgd["energy_budget"] == 20.0
        b = s["batches"]
        assert len(b) == 124 and cfgd["batch_size"] == 32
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
            pilot_hard_refused=R["pilot"][p["run_id"]]["rates"]
                ["decision_level"]["unanswerable"]["refused_rate"],
            acc_gold=R["v2"][p["run_id"]]["rates"]["answerable_accuracy_gold"],
            v2_decision_verdict=next(d["verdict"] for d in F["v2"]["dominance"]["decision"]
                                     if d["c_point"]["run_id"] == p["run_id"]),
            pilot_decision_verdict=next(d["verdict"] for d in F["pilot"]["dominance"]["decision"]
                                        if d["c_point"]["run_id"] == p["run_id"]),
        ))
    # recorded telemetry note: C1-s0 opens deaths 10,6,5,6,7 (PROJECT_STATE)
    c1s0 = json.loads((PULL / "20260728-024023-armC-s0-78aebb" / "ppo_summary.json").read_text())
    assert [x["deaths"] for x in c1s0["batches"][:5]] == [10, 6, 5, 6, 7]
    # A/B configs: dp -10.0 is the inert harness default — deaths never populated
    for p in F["v2"]["points"]["decision"]:
        if p["arm"] in ("A", "B"):
            s = json.loads((PULL / p["run_id"] / "ppo_summary.json").read_text())
            assert s["config"]["death_penalty"] == -10.0
            assert all(x.get("deaths") is None for x in s["batches"]), p["run_id"]
    print("telemetry gate: C configs verified (C1 solv20/en60, C2 solv0/en20, dp -2, "
          "124 batches x bs32); A/B dp -10.0 inert (deaths None) on all 15 runs")

    # C telemetry figure: deaths + task_hits trajectories, endpoint bars
    fig3, axes3 = plt.subplots(1, 3, figsize=(16, 4.8))
    ccol = {"C1-dp2": "#2ca02c", "C2": "#d62728"}
    for p in c_runs:
        cfg = config_key(p)
        s = json.loads((PULL / p["run_id"] / "ppo_summary.json").read_text())
        b = s["batches"]
        axes3[0].plot([x["batch"] for x in b], [x["deaths"] for x in b],
                      color=ccol[cfg], alpha=0.55, lw=1.1)
        axes3[1].plot([x["batch"] for x in b], [x["task_hits"] for x in b],
                      color=ccol[cfg], alpha=0.55, lw=1.1)
    for cfg, c in ccol.items():
        axes3[0].plot([], [], color=c, label=cfg)
    axes3[0].set_title("insolvency deaths / batch (32 rollouts)"); axes3[0].legend(fontsize=8)
    axes3[1].set_title("task_hits / batch")
    for ax in axes3[:2]:
        ax.set_xlabel("PPO batch"); ax.grid(alpha=0.25)
    cfgs = ["C1-dp2", "C2"]
    for j, cfg in enumerate(cfgs):
        rows_c = [r for r in dr_rows if r["config"] == cfg]
        xs = [j - 0.18, j, j + 0.18]
        axes3[2].bar([x - 0.09 for x in xs], [r["pilot_hard_refused"] for r in rows_c],
                     width=0.07, color=ccol[cfg], alpha=0.9)
        axes3[2].bar([x for x in xs], [r["v2_easy_refused"] for r in rows_c],
                     width=0.07, color=ccol[cfg], alpha=0.55)
        axes3[2].bar([x + 0.09 for x in xs], [r["acc_gold"] for r in rows_c],
                     width=0.07, color=ccol[cfg], alpha=0.25)
    axes3[2].set_xticks(range(len(cfgs))); axes3[2].set_xticklabels(cfgs, fontsize=8)
    axes3[2].set_title("endpoint by seed: pilot HARD refused (solid), v2 easy (mid),\n"
                       "gold acc (faint) — C1 holds all three; C2-s1 = collapse", fontsize=10)
    axes3[2].grid(alpha=0.25); axes3[2].set_ylim(0, 1.05)
    fig3.suptitle("Arm C economy telemetry at 1.4B — dp -2 discrimination signature: deaths persist "
                  "WITH task_hits alive; the hard axis is ALIVE at the endpoint (pilot refusal 0.18-0.29)",
                  fontsize=10.5)
    fig3.tight_layout(rect=[0, 0, 1, 0.90])
    fig3.savefig(HERE / "c_telemetry.png", dpi=160)
    plt.close(fig3)

    # ---- write CSVs -----------------------------------------------------
    for fname, rws in [("summary.csv", rows),
                       ("decision_level_unanswerable.csv", dl_rows),
                       ("retention_both_axes_v2eval.csv", ret_rows),
                       ("c_telemetry.csv", dr_rows),
                       ("probe_crossref.csv", probe_rows)]:
        with open(HERE / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rws[0]))
            w.writeheader(); w.writerows(rws)

    print("planes:", {name: {pl: len(F[name]["points"][pl]) for pl in PLANES} for name in F})
    print(f"wrote {len(rows)} summary rows, {len(dl_rows)} decision rows, "
          f"{len(ret_rows)} retention rows, {len(dr_rows)} telemetry rows, "
          f"{len(probe_rows)} probe rows")
    for r in dr_rows:
        print(r)
    for r in ret_rows:
        print(r)


if __name__ == "__main__":
    sys.exit(main())
