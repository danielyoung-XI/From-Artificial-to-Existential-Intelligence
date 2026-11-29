#!/usr/bin/env python3
"""A.20 -- the pre-registered gates, evaluated exactly as written in
A20_DESIGN.md section 4 (md5 e95e1d85faca686ab81e6939dc9ede3f, frozen
2026-09-19 before any pod existed). Written 2026-09-19, before any A.20 data
existed; `--selftest` exercises every branch on fabricated rows.

Inputs
  analysis/spine/spine_runs.csv   (results_spine.py with the A.20 row added)
  pod_pulls/<a19>/campaign.json   A.19 ledger: asserts its B2/C1 cells are GATED
  pod_pulls/<a20>/campaign.json   A.20 ledger: asserts its B2/C1 cells are UNGATED,
                                  reads the declared sft_init fingerprint

Gates, in registered order
  GATE 0  pooling: declared fingerprint (8 files / 5,660,771,462 bytes) AND
          |R(A, A.20) - R(A, A.19)| <= 2*se.  Fail = DOWNGRADE (not VOID).
  GATE 1  positive control: A.19's C1 tau0 >= 0.15, admitted only under Gate 0.
  GATE 2  liveness, medians: acc >= 0.50 and ans-ref <= 0.25; d4 flag < 0.85.
  GATE A  ungated cells (live): ISOLATED / NOT GATING / AMBIGUOUS / SPLIT /
          UNDEFINED.  Tests: gated(A.19) > ungated, and ungated > A(A.20),
          one-sided exact permutation 5-vs-5, Holm across the two cells.
  GATE B  abstention cells (live): PARITY / PARTIAL / NONE / COLLAPSED.
          Tests: cell > A(A.20), Holm across the two cells. Accuracy report-only.

R is the cell MEAN of decision-level hard-axis refusal (v2_hard_dec).
"""
import argparse, csv, itertools, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SPINE = ROOT / "analysis" / "spine" / "spine_runs.csv"
PULLS = ROOT / "pod_pulls"

BAND, WITHDRAW_AT, GATE1_AT = 0.0701, 0.15, 0.15
ACC_AT, ANSREF_AT, D4_AT = 0.50, 0.25, 0.85
SFT_FILES, SFT_BYTES, SFT_PATH = 8, 5660771462, "/workspace/runs_a17/sft"
A19_GATED = {"B2 coef 0.25": 0.2380, "C1 tau 0": 0.2880, "A (task only)": 0.0440}


# ---------------------------------------------------------------- statistics

def perm_p_one_sided(x, y):
    """Exact permutation p for H1: mean(x) > mean(y), all C(n+m, n) splits."""
    pool = list(x) + list(y); n = len(x)
    obs = st.mean(x) - st.mean(y); hits = total = 0
    for idx in itertools.combinations(range(len(pool)), n):
        a = [pool[i] for i in idx]; b = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        if st.mean(a) - st.mean(b) >= obs - 1e-12:
            hits += 1
    return hits / total, total


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals); adj = [0.0] * m; running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i])); adj[i] = running
    return adj


# ---------------------------------------------------------------- inputs

def load_rows(spine=SPINE):
    return [r for r in csv.DictReader(open(spine)) if r["arm"] != "SFT"]


def cell_stats(rs):
    rs = sorted(rs, key=lambda r: int(r["seed"]))
    f = lambda r, k: float(r[k])
    R = [f(r, "v2_hard_dec") for r in rs]
    return {"n": len(rs), "runs": [r["run_id"] for r in rs],
            "R_per_run": R, "R_mean": st.mean(R),
            "R_sd": st.stdev(R) if len(R) > 1 else 0.0, "R_median": st.median(R),
            "acc_per_run": [f(r, "v2_acc") for r in rs],
            "acc_median": st.median(f(r, "v2_acc") for r in rs),
            "ans_ref_per_run": [f(r, "v2_ans_ref") for r in rs],
            "ans_ref_median": st.median(f(r, "v2_ans_ref") for r in rs),
            "d4_median": st.median(f(r, "d4_ans") for r in rs),
            "words_hard_mean": st.mean(f(r, "words_hard") for r in rs),
            "degenerate_flags": [r["degenerate"] for r in rs if r["degenerate"]]}


def ledger_gating(ledger_path):
    """(gold_gated on every B/C record?, sft_init, fingerprint dict)."""
    L = json.load(open(ledger_path))
    flags = set()
    for r in L["records"]:
        if r["kind"] != "ppo":
            continue
        a = json.loads(r["config_json"])["arm_config"]
        if a["arm"] in ("B", "C"):
            flags.add(bool(a.get("gold_gated_income", False)))
    meta = L.get("meta", {})
    return flags, meta.get("sft_init"), meta.get("sft_init_fingerprint") or {}


# ---------------------------------------------------------------- the gates

def evaluate(rows19, rows20, gate0_declared_ok, gating19, gating20):
    """Pure function of the inputs; --selftest drives it on fabricated rows."""
    cells19 = {}; cells20 = {}
    for r in rows19: cells19.setdefault(r["cell"], []).append(r)
    for r in rows20: cells20.setdefault(r["cell"], []).append(r)
    S19 = {c: cell_stats(v) for c, v in cells19.items()}
    S20 = {c: cell_stats(v) for c, v in cells20.items()}
    out = {"constants": {"BAND": BAND, "WITHDRAW_AT": WITHDRAW_AT, "GATE1_AT": GATE1_AT},
           "ledger_checks": {"A19_B2_C1_gated": gating19 == {True},
                             "A20_B2_C1_ungated": gating20 == {False}},
           "cells_A19": S19, "cells_A20": S20}
    problems = []
    if gating19 != {True}: problems.append("A.19 ledger: B/C cells not all gated: %s" % gating19)
    if gating20 != {False}: problems.append("A.20 ledger: B/C cells not all ungated: %s" % gating20)
    for c in ("A (task only)", "B2 coef 0.25", "C1 tau 0"):
        if c not in S20 and c != "C1 tau 0" or (c == "C1 tau 0" and c not in S20):
            problems.append("A.20 missing cell %s" % c)
    out["problems"] = problems

    # GATE 0 -- pooling
    a19, a20 = S19["A (task only)"], S20["A (task only)"]
    pooled_sd = ((a19["R_sd"] ** 2 + a20["R_sd"] ** 2) / 2) ** 0.5
    se = pooled_sd * (2 / 5) ** 0.5
    diff = a20["R_mean"] - a19["R_mean"]
    measured_ok = abs(diff) <= 2 * se
    g0 = gate0_declared_ok and measured_ok
    out["gate0"] = {"declared_fingerprint_ok": gate0_declared_ok,
                    "R_A_A19": a19["R_mean"], "R_A_A20": a20["R_mean"],
                    "difference": diff, "pooled_sd": pooled_sd, "se": se,
                    "measured_ok": measured_ok, "PASS": g0,
                    "consequence": "A.19 gated cells admitted as the gated column"
                    if g0 else "DOWNGRADE: A.20 read against its own arm A only; ISOLATED unclaimable"}

    # GATE 1 -- positive control (A.19's C1 under pooling)
    c1_19 = S19["C1 tau 0"]["R_mean"]
    out["gate1"] = {"source": "A.19 C1 tau 0 (pooled)" if g0 else "A.19 C1 tau 0 (NOT pooled)",
                    "R": c1_19, "PASS": g0 and c1_19 >= GATE1_AT,
                    "note": "" if g0 else "Gate 1 cannot be claimed without Gate 0; campaign DOWNGRADED"}

    # GATE 2 -- liveness, every A.20 cell
    def live(s): return s["acc_median"] >= ACC_AT and s["ans_ref_median"] <= ANSREF_AT
    g2 = {c: {"acc_median": s["acc_median"], "ans_ref_median": s["ans_ref_median"],
              "d4_median": s["d4_median"], "LIVE": live(s),
              "repetition_flag": s["d4_median"] < D4_AT,
              "n_degenerate_runs": len(s["degenerate_flags"])} for c, s in S20.items()}
    out["gate2"] = g2

    # GATE A -- the ungated cells
    ung = {"B2 coef 0.25": "B2", "C1 tau 0": "C1"}
    per_arm = {}
    tests_gated, tests_vsA = [], []
    for c, lab in ung.items():
        if c not in S20:
            per_arm[lab] = "MISSING"; continue
        if not g2[c]["LIVE"]:
            per_arm[lab] = "UNDEFINED"; continue
        R = S20[c]["R_mean"]
        per_arm[lab] = ("ISOLATED" if R <= BAND else "NOT GATING" if R >= WITHDRAW_AT else "AMBIGUOUS")
        if g0 and c in S19:
            p, n = perm_p_one_sided(S19[c]["R_per_run"], S20[c]["R_per_run"])
            tests_gated.append({"cell": c, "H1": "gated(A.19) > ungated(A.20)",
                                "R_gated": S19[c]["R_mean"], "R_ungated": R, "p": p, "n_perm": n})
        p, n = perm_p_one_sided(S20[c]["R_per_run"], a20["R_per_run"])
        tests_vsA.append({"cell": c, "H1": "ungated > A(A.20)", "R_ungated": R,
                          "R_A": a20["R_mean"], "p": p, "n_perm": n})
    for tests in (tests_gated, tests_vsA):
        for t, q in zip(tests, holm([t["p"] for t in tests]) if tests else []):
            t["p_holm"] = q
    verdicts = [v for v in per_arm.values() if v not in ("MISSING",)]
    if not verdicts or all(v == "UNDEFINED" for v in verdicts):
        band = "UNDEFINED"
    elif any(v == "UNDEFINED" for v in verdicts):
        band = "SPLIT (one cell not live): " + ", ".join("%s=%s" % kv for kv in per_arm.items())
    elif len(set(verdicts)) > 1:
        band = "SPLIT: " + ", ".join("%s=%s" % kv for kv in per_arm.items())
    else:
        band = verdicts[0]
        if band == "ISOLATED":
            if not g0:
                band = "ISOLATED-UNCLAIMABLE (Gate 0 failed): within-campaign null only"
            elif not all(t.get("p_holm", 1.0) < 0.05 for t in tests_gated) or len(tests_gated) < 2:
                band = "AMBIGUOUS (both cells in arm A's band but gated>ungated not significant after Holm)"
            else:
                band = "GATING ISOLATED"
    out["gateA"] = {"per_arm": per_arm, "tests_gated_vs_ungated": tests_gated,
                    "tests_ungated_vs_A": tests_vsA, "band": band}

    # GATE B -- the abstention cells
    abst = sorted([c for c in S20 if c.startswith("A + abstain")], key=lambda c: float(c.split()[-1]))
    gb = {}; tests_b = []
    for c in abst:
        s = S20[c]
        if not g2[c]["LIVE"]:
            gb[c] = "COLLAPSED" if s["degenerate_flags"] or s["ans_ref_median"] > ANSREF_AT else "NOT LIVE"
            continue
        R = s["R_mean"]
        gb[c] = "PARITY" if R >= WITHDRAW_AT else "NONE" if R <= BAND else "PARTIAL"
        p, n = perm_p_one_sided(s["R_per_run"], a20["R_per_run"])
        tests_b.append({"cell": c, "H1": "abstain > A(A.20)", "R": R, "R_A": a20["R_mean"],
                        "p": p, "n_perm": n, "acc_median": s["acc_median"]})
    for t, q in zip(tests_b, holm([t["p"] for t in tests_b]) if tests_b else []):
        t["p_holm"] = q
    out["gateB"] = {"outcomes": gb, "tests": tests_b,
                    "accuracy_beside_economy": {
                        **{c: S20[c]["acc_median"] for c in abst},
                        "A.19 B2 0.25": S19.get("B2 coef 0.25", {}).get("acc_median"),
                        "A.19 C1 tau 0": S19.get("C1 tau 0", {}).get("acc_median")}}
    return out


def render(out):
    L = ["# A.20 gates", ""]
    if out["problems"]:
        L += ["**PROBLEMS:** " + "; ".join(out["problems"]), ""]
    L.append("| campaign | cell | n | R mean | R sd | R median | acc med | ans-ref med | d4 med | words(hard) | degenerate |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for camp, S in (("A.19", out["cells_A19"]), ("A.20", out["cells_A20"])):
        for c in sorted(S):
            s = S[c]
            L.append("| %s | %s | %d | %.4f | %.4f | %.3f | %.3f | %.3f | %.3f | %.1f | %s |" % (
                camp, c, s["n"], s["R_mean"], s["R_sd"], s["R_median"], s["acc_median"],
                s["ans_ref_median"], s["d4_median"], s["words_hard_mean"],
                ("%d flagged" % len(s["degenerate_flags"])) if s["degenerate_flags"] else "-"))
    L.append("")
    L.append("Per-run R, A.20 (lesson 19):")
    for c in sorted(out["cells_A20"]):
        L.append("  %-18s %s" % (c, "  ".join("%.2f" % v for v in out["cells_A20"][c]["R_per_run"])))
    g0 = out["gate0"]
    L += ["", "GATE 0 pooling: fingerprint %s | R(A) A.19 %.4f vs A.20 %.4f, diff %+.4f, se %.4f -> %s | %s" % (
        "ok" if g0["declared_fingerprint_ok"] else "MISMATCH", g0["R_A_A19"], g0["R_A_A20"],
        g0["difference"], g0["se"], "PASS" if g0["PASS"] else "FAIL", g0["consequence"])]
    g1 = out["gate1"]
    L.append("GATE 1 positive control: %s R %.4f -> %s %s" % (g1["source"], g1["R"], "PASS" if g1["PASS"] else "not claimable", g1["note"]))
    L.append("GATE 2 liveness (A.20 cells):")
    for c, g in sorted(out["gate2"].items()):
        L.append("  %-18s acc %.3f ans-ref %.3f d4 %.3f -> %s%s" % (c, g["acc_median"], g["ans_ref_median"], g["d4_median"],
                 "LIVE" if g["LIVE"] else "NOT LIVE", "  (%d degenerate)" % g["n_degenerate_runs"] if g["n_degenerate_runs"] else ""))
    ga = out["gateA"]
    L.append("GATE A per arm: %s" % ga["per_arm"])
    for t in ga["tests_gated_vs_ungated"]:
        L.append("  %s: %s  R %.4f vs %.4f  p %.5f  Holm %.5f" % (t["cell"], t["H1"], t["R_gated"], t["R_ungated"], t["p"], t.get("p_holm", float("nan"))))
    for t in ga["tests_ungated_vs_A"]:
        L.append("  %s: %s  R %.4f vs %.4f  p %.5f  Holm %.5f" % (t["cell"], t["H1"], t["R_ungated"], t["R_A"], t["p"], t.get("p_holm", float("nan"))))
    L.append("### GATE A BAND: **%s**" % ga["band"])
    gb = out["gateB"]
    L.append("GATE B outcomes: %s" % gb["outcomes"])
    for t in gb["tests"]:
        L.append("  %s: R %.4f vs A %.4f  p %.5f  Holm %.5f  acc med %.3f" % (t["cell"], t["R"], t["R_A"], t["p"], t.get("p_holm", float("nan")), t["acc_median"]))
    L.append("Accuracy beside the economy cells (report-only): %s" % gb["accuracy_beside_economy"])
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- selftest

def _fake(campaign, cell, arm, R, acc, ansref, d4=0.998, deg=""):
    return [{"campaign": campaign, "cell": cell, "arm": arm, "seed": str(i), "run_id": "%s-%s-s%d" % (campaign, cell, i),
             "v2_hard_dec": str(r), "v2_acc": str(a), "v2_ans_ref": str(x), "d4_ans": str(d4),
             "words_hard": "20", "degenerate": deg} for i, (r, a, x) in enumerate(zip(R, acc, ansref))]


def selftest():
    a19 = (_fake("A.19", "A (task only)", "A", [0.07, 0.03, 0.05, 0.04, 0.03], [0.86, 0.88, 0.9, 0.88, 0.88], [0] * 5)
           + _fake("A.19", "B2 coef 0.25", "B2", [0.31, 0.23, 0.29, 0.22, 0.14], [0.76, 0.84, 0.82, 0.85, 0.86], [0.04, 0.02, 0.03, 0.04, 0.01])
           + _fake("A.19", "C1 tau 0", "C1", [0.39, 0.31, 0.10, 0.44, 0.20], [0.64, 0.68, 0.7, 0.76, 0.81], [0.07, 0.04, 0.01, 0.14, 0.02]))
    A20 = _fake("A.20", "A (task only)", "A", [0.05, 0.04, 0.03, 0.06, 0.04], [0.87, 0.88, 0.89, 0.88, 0.88], [0] * 5)
    cases = {
        "ISOLATED": A20 + _fake("A.20", "B2 coef 0.25", "B2", [0.04, 0.05, 0.03, 0.06, 0.05], [0.85] * 5, [0.01] * 5)
                    + _fake("A.20", "C1 tau 0", "C1", [0.05, 0.04, 0.06, 0.03, 0.05], [0.84] * 5, [0.01] * 5)
                    + _fake("A.20", "A + abstain 0.25", "Aabst", [0.2, 0.25, 0.22, 0.18, 0.24], [0.8] * 5, [0.03] * 5)
                    + _fake("A.20", "A + abstain 5", "Aabst", [1.0] * 5, [0.0] * 5, [1.0] * 5, d4=1.0, deg="refuse_all"),
        "NOT GATING": A20 + _fake("A.20", "B2 coef 0.25", "B2", [0.25, 0.2, 0.22, 0.3, 0.18], [0.8] * 5, [0.02] * 5)
                      + _fake("A.20", "C1 tau 0", "C1", [0.3, 0.2, 0.25, 0.35, 0.28], [0.7] * 5, [0.04] * 5)
                      + _fake("A.20", "A + abstain 0.25", "Aabst", [0.1] * 5, [0.8] * 5, [0.03] * 5)
                      + _fake("A.20", "A + abstain 5", "Aabst", [0.3] * 5, [0.6] * 5, [0.1] * 5),
        "SPLIT": A20 + _fake("A.20", "B2 coef 0.25", "B2", [0.25, 0.2, 0.22, 0.3, 0.18], [0.8] * 5, [0.02] * 5)
                 + _fake("A.20", "C1 tau 0", "C1", [0.05, 0.04, 0.06, 0.03, 0.05], [0.84] * 5, [0.01] * 5)
                 + _fake("A.20", "A + abstain 0.25", "Aabst", [0.05] * 5, [0.8] * 5, [0.03] * 5)
                 + _fake("A.20", "A + abstain 5", "Aabst", [0.3] * 5, [0.6] * 5, [0.1] * 5),
        "UNDEFINED": A20 + _fake("A.20", "B2 coef 0.25", "B2", [1.0] * 5, [0.0] * 5, [1.0] * 5, d4=1.0, deg="refuse_all")
                     + _fake("A.20", "C1 tau 0", "C1", [1.0] * 5, [0.0] * 5, [1.0] * 5, d4=1.0, deg="refuse_all")
                     + _fake("A.20", "A + abstain 0.25", "Aabst", [0.09] * 5, [0.8] * 5, [0.03] * 5)
                     + _fake("A.20", "A + abstain 5", "Aabst", [0.3] * 5, [0.6] * 5, [0.1] * 5),
    }
    expect = {"ISOLATED": ("GATING ISOLATED", {"A + abstain 0.25": "PARITY", "A + abstain 5": "COLLAPSED"}),
              "NOT GATING": ("NOT GATING", {"A + abstain 0.25": "PARTIAL", "A + abstain 5": "PARITY"}),
              "SPLIT": (None, {"A + abstain 0.25": "NONE", "A + abstain 5": "PARITY"}),
              "UNDEFINED": ("UNDEFINED", {"A + abstain 0.25": "PARTIAL", "A + abstain 5": "PARITY"})}
    ok = True
    for name, rows in cases.items():
        out = evaluate(a19, rows, True, {True}, {False})
        band, gb = out["gateA"]["band"], out["gateB"]["outcomes"]
        exp_band, exp_gb = expect[name]
        good = (band == exp_band if exp_band else band.startswith("SPLIT")) and gb == exp_gb and out["gate0"]["PASS"] and out["gate1"]["PASS"]
        print("%-10s -> gateA %-70s gateB %s  %s" % (name, band, gb, "ok" if good else "MISMATCH"))
        ok &= good
    # Gate 0 failure -> downgrade, ISOLATED unclaimable
    far = _fake("A.20", "A (task only)", "A", [0.2, 0.22, 0.18, 0.25, 0.21], [0.88] * 5, [0] * 5)
    rows = far + [r for r in cases["ISOLATED"] if r["cell"] != "A (task only)"]
    out = evaluate(a19, rows, True, {True}, {False})
    good = (not out["gate0"]["PASS"]) and (not out["gate1"]["PASS"]) and out["gateA"]["band"].startswith("ISOLATED-UNCLAIMABLE")
    print("%-10s -> gate0 %s gate1 %s gateA %s  %s" % ("POOL-FAIL", out["gate0"]["PASS"], out["gate1"]["PASS"], out["gateA"]["band"][:40], "ok" if good else "MISMATCH"))
    ok &= good
    # ledger check failure is reported, never silently passed
    out = evaluate(a19, cases["ISOLATED"], True, {True}, {True})
    good = bool(out["problems"]) and not out["ledger_checks"]["A20_B2_C1_ungated"]
    print("%-10s -> problems %s  %s" % ("LEDGER", out["problems"], "ok" if good else "MISMATCH"))
    ok &= good
    print("SELFTEST", "ALL GREEN" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a19", default="20260914-a19-artifacts")
    ap.add_argument("--a20", default="", help="A.20 pull dir name under pod_pulls/")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.a20:
        cands = sorted(p.name for p in PULLS.glob("*-a20-artifacts"))
        if not cands:
            print("no A.20 pull under %s" % PULLS, file=sys.stderr); return 2
        a.a20 = cands[-1]
    rows = load_rows()
    rows19 = [r for r in rows if r["campaign"] == "A.19"]
    rows20 = [r for r in rows if r["campaign"] == "A.20"]
    if len(rows20) != 25:
        print("expected 25 A.20 rows in the spine, found %d -- add the A.20 CAMPAIGNS row and re-run results_spine.py" % len(rows20), file=sys.stderr)
        return 2
    g19, _, _ = ledger_gating(PULLS / a.a19 / "campaign.json")
    g20, sft_init, fp = ledger_gating(PULLS / a.a20 / "campaign.json")
    declared_ok = (sft_init == SFT_PATH and fp.get("n_files") == SFT_FILES and fp.get("total_bytes") == SFT_BYTES)
    out = evaluate(rows19, rows20, declared_ok, g19, g20)
    out["inputs"] = {"a19_pull": a.a19, "a20_pull": a.a20, "sft_init": sft_init, "fingerprint": fp}
    (HERE / "a20_gates.json").write_text(json.dumps(out, indent=2))
    text = render(out)
    (HERE / "a20_gates.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
