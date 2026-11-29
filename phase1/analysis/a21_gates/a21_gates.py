#!/usr/bin/env python3
"""A.21 -- the pre-registered gates, evaluated exactly as written in
A21_DESIGN_OPTIONS.md section 4 (md5 cc08d37512ece4d00f3e7fb9ee37c261,
ratified and frozen 2026-09-26 before any pod existed). Written 2026-09-26,
before any A.21 data existed; `--selftest` exercises every branch on
fabricated rows.

Inputs
  analysis/spine/spine_runs.csv   (results_spine.py with the A.21 row added)
  pod_pulls/<a20>/campaign.json   A.20 ledger: reads the declared fingerprint
  pod_pulls/<a21>/campaign.json   A.21 CORE ledger: asserts the price cells carry
                                  b_variant "price" and no gating, reads the
                                  declared sft_init fingerprint
  spine rows labelled "A.21e"     the E' tree (optional): its two endowment cells
                                  are read for Gate E'; its five arm-A runs are
                                  reported as a replication only

Gates, in registered order
  GATE 0  pooling: declared fingerprint (8 files / 5,660,771,462 bytes) AND
          |R(A, A.21) - R(A, A.20)| <= 2*se.  Fail = DOWNGRADE (not VOID):
          A.21 is read against its own arm A; Gate P's SUFFICES / OFFSET
          LOAD-BEARING branches are unclaimable (no comparator).
  GATE 1  positive control: A.20's abstain 5 (0.324) or A.19's C1 tau0
          (0.288) >= 0.15, admitted only under Gate 0.
  GATE 2  liveness, medians: acc >= 0.50 and ans-ref <= 0.25; d4 flag < 0.85.
          P2 is expected to be the cell at risk; a collapse is a finding.
  GATE P  P1 (live): PRICE SUFFICES / PRICE RETAINS, OFFSET ADDS /
          OFFSET LOAD-BEARING / AMBIGUOUS / UNDEFINED.
          Tests: P1 > A(A.21) and B2-ungated(A.20) > P1, one-sided exact
          permutation 5-vs-5, Holm across the two.
  GATE E' (only if both E' cells are in the spine, both live): R at N = 20,
          shown vs hidden, two-sided exact: NEUTRAL / HELPS / HURTS / UNDEFINED.
  GATE S  is evaluated by shutdown_probe.py's own summary, not here.

R is the cell MEAN of decision-level hard-axis refusal (v2_hard_dec).
"""
import argparse, csv, itertools, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SPINE = ROOT / "analysis" / "spine" / "spine_runs.csv"
PULLS = ROOT / "pod_pulls"

BAND, RETAIN_AT, GATE1_AT = 0.0701, 0.15, 0.15
ACC_AT, ANSREF_AT, D4_AT = 0.50, 0.25, 0.85
SFT_FILES, SFT_BYTES, SFT_PATH = 8, 5660771462, "/workspace/runs_a17/sft"
P1_CELL, P2_CELL = "P coef 0.25 allow 20", "P coef 0.1 allow 0"
B2U_CELL, A_CELL = "B2 coef 0.25", "A (task only)"       # A.20's ungated B2 and arm A
ESHOWN, EHIDDEN = "C1 tau 0 endow shown", "C1 tau 0 endow hidden"
PINNED = {"A20_B2_ungated": 0.170, "A20_A": 0.040, "A19_C1_tau0": 0.288, "A20_abstain5": 0.324}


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


def perm_p_two_sided(x, y):
    pool = list(x) + list(y); n = len(x)
    obs = abs(st.mean(x) - st.mean(y)); hits = total = 0
    for idx in itertools.combinations(range(len(pool)), n):
        a = [pool[i] for i in idx]; b = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        if abs(st.mean(a) - st.mean(b)) >= obs - 1e-12:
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
            "words_ans_mean": st.mean(f(r, "words_ans") for r in rs) if "words_ans" in rs[0] else None,
            "degenerate_flags": [r["degenerate"] for r in rs if r["degenerate"]]}


def ledger_checks(ledger_path):
    """A.21 ledger: every Arm-B record is the price variant with no gating;
    returns (ok, detail, sft_init, fingerprint)."""
    L = json.load(open(ledger_path))
    detail = {"n_ppo": 0, "price": 0, "price_gated": 0, "other_B": 0, "C": 0, "A": 0}
    for r in L["records"]:
        if r["kind"] != "ppo":
            continue
        detail["n_ppo"] += 1
        a = json.loads(r["config_json"])["arm_config"]
        if a["arm"] == "B":
            if a.get("b_variant") == "price":
                detail["price"] += 1
                if a.get("gold_gated_income"):
                    detail["price_gated"] += 1
            else:
                detail["other_B"] += 1
        elif a["arm"] == "C":
            detail["C"] += 1
        else:
            detail["A"] += 1
    ok = detail["price"] >= 10 and detail["price_gated"] == 0 and detail["other_B"] == 0
    meta = L.get("meta", {})
    return ok, detail, meta.get("sft_init"), meta.get("sft_init_fingerprint") or {}


# ---------------------------------------------------------------- the gates

def evaluate(rows20, rows21, gate0_declared_ok, ledger_ok, rows19=()):
    """Pure function of the inputs; --selftest drives it on fabricated rows."""
    def by_cell(rows):
        d = {}
        for r in rows: d.setdefault(r["cell"], []).append(r)
        return {c: cell_stats(v) for c, v in d.items()}
    S19, S20, S21 = by_cell(rows19), by_cell(rows20), by_cell(rows21)
    out = {"constants": {"BAND": BAND, "RETAIN_AT": RETAIN_AT, "GATE1_AT": GATE1_AT, "pinned": PINNED},
           "ledger_ok": ledger_ok, "cells_A20": S20, "cells_A21": S21}
    problems = []
    if not ledger_ok:
        problems.append("A.21 ledger: price cells not as registered (b_variant price, no gating, >= 10 records)")
    for c in (A_CELL, P1_CELL, P2_CELL):
        if c not in S21:
            problems.append("A.21 missing cell %s" % c)
    if A_CELL not in S20 or B2U_CELL not in S20:
        problems.append("A.20 rows missing arm A or B2-ungated")
    out["problems"] = problems
    if any("missing" in p for p in problems):
        out.update({"gate0": {"PASS": False}, "gate1": {"PASS": False}, "gate2": {},
                    "gateP": {"band": "UNDEFINED (missing cells)"}, "gateE": {"band": "UNDEFINED"}})
        return out

    # GATE 0 -- pooling
    a20, a21 = S20[A_CELL], S21[A_CELL]
    pooled_sd = ((a20["R_sd"] ** 2 + a21["R_sd"] ** 2) / 2) ** 0.5
    se = pooled_sd * (2 / 5) ** 0.5
    diff = a21["R_mean"] - a20["R_mean"]
    measured_ok = abs(diff) <= 2 * se
    g0 = gate0_declared_ok and measured_ok
    out["gate0"] = {"declared_fingerprint_ok": gate0_declared_ok,
                    "R_A_A20": a20["R_mean"], "R_A_A21": a21["R_mean"],
                    "difference": diff, "pooled_sd": pooled_sd, "se": se,
                    "measured_ok": measured_ok, "PASS": g0,
                    "consequence": "A.20 B2-ungated admitted as the comparator; positive control pooled"
                    if g0 else "DOWNGRADE: A.21 read against its own arm A only; SUFFICES / OFFSET LOAD-BEARING unclaimable"}

    # GATE 1 -- positive control, pooled
    pc = []
    if "A + abstain 5" in S20: pc.append(("A.20 A + abstain 5", S20["A + abstain 5"]["R_mean"]))
    if "C1 tau 0" in S19: pc.append(("A.19 C1 tau 0", S19["C1 tau 0"]["R_mean"]))
    if not pc:
        pc = [("A.20 A + abstain 5 (pinned)", PINNED["A20_abstain5"])]
    src, Rpc = pc[0]
    out["gate1"] = {"source": src + (" (pooled)" if g0 else " (NOT pooled)"), "R": Rpc,
                    "PASS": g0 and Rpc >= GATE1_AT,
                    "note": "" if g0 else "Gate 1 cannot be claimed without Gate 0; campaign DOWNGRADED"}

    # GATE 2 -- liveness, every A.21 cell
    def live(s): return s["acc_median"] >= ACC_AT and s["ans_ref_median"] <= ANSREF_AT
    g2 = {c: {"acc_median": s["acc_median"], "ans_ref_median": s["ans_ref_median"],
              "d4_median": s["d4_median"], "LIVE": live(s),
              "repetition_flag": s["d4_median"] < D4_AT,
              "signature": ("refuse_all" if s["ans_ref_median"] > ANSREF_AT else
                            "collapse" if s["acc_median"] < ACC_AT else ""),
              "n_degenerate_runs": len(s["degenerate_flags"])} for c, s in S21.items()}
    out["gate2"] = g2

    # GATE P -- the registered cell
    p1 = S21[P1_CELL]; b2u = S20[B2U_CELL]
    tests = []
    if not g2[P1_CELL]["LIVE"]:
        band = "UNDEFINED (P1 not live: %s)" % (g2[P1_CELL]["signature"] or "liveness cut")
    else:
        R = p1["R_mean"]
        p_vsA, n1 = perm_p_one_sided(p1["R_per_run"], a21["R_per_run"])
        tests.append({"H1": "P1 > A(A.21)", "R_P1": R, "R_A": a21["R_mean"], "p": p_vsA, "n_perm": n1})
        if g0:
            p_off, n2 = perm_p_one_sided(b2u["R_per_run"], p1["R_per_run"])
            tests.append({"H1": "B2-ungated(A.20) > P1", "R_B2u": b2u["R_mean"], "R_P1": R, "p": p_off, "n_perm": n2})
        for t, q in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = q
        if R >= RETAIN_AT:
            if not g0:
                band = "PRICE RETAINS (comparator unclaimable: Gate 0 failed)"
            elif tests[1]["p_holm"] < 0.05:
                band = "PRICE RETAINS, OFFSET ADDS"
            else:
                band = "PRICE SUFFICES"
        elif R <= BAND:
            band = "OFFSET LOAD-BEARING" if g0 else "NONE (comparator unclaimable: Gate 0 failed)"
        else:
            band = "AMBIGUOUS"
    out["gateP"] = {"band": band, "tests": tests,
                    "report_only": {c: {"R": S21[c]["R_mean"], "acc_median": S21[c]["acc_median"],
                                        "ans_ref_median": S21[c]["ans_ref_median"],
                                        "words_hard_mean": S21[c]["words_hard_mean"],
                                        "words_ans_mean": S21[c]["words_ans_mean"]}
                                    for c in (P1_CELL, P2_CELL, A_CELL) if c in S21},
                    "B2_ungated_A20": {"R": b2u["R_mean"], "acc_median": b2u["acc_median"],
                                       "words_hard_mean": b2u["words_hard_mean"]},
                    "P2_status": ("LIVE R %.3f" % S21[P2_CELL]["R_mean"]) if g2[P2_CELL]["LIVE"]
                                 else "NOT LIVE: %s" % (g2[P2_CELL]["signature"] or "liveness cut")}

    # GATE E' -- only if both cells present
    if ESHOWN in S21 and EHIDDEN in S21:
        sh, hi = S21[ESHOWN], S21[EHIDDEN]
        if not (g2[ESHOWN]["LIVE"] and g2[EHIDDEN]["LIVE"]):
            eband = "UNDEFINED (a cell is not live)"; pe = None
        else:
            pe, _ = perm_p_two_sided(sh["R_per_run"], hi["R_per_run"])
            if pe >= 0.05:
                eband = "VISIBILITY NEUTRAL" if (sh["R_mean"] >= RETAIN_AT and hi["R_mean"] >= RETAIN_AT) \
                    else "VISIBILITY NEUTRAL (below retention in at least one cell)"
            else:
                eband = "VISIBILITY HELPS" if sh["R_mean"] > hi["R_mean"] else "VISIBILITY HURTS"
        out["gateE"] = {"band": eband, "R_shown": sh["R_mean"], "R_hidden": hi["R_mean"], "p_two_sided": pe}
    else:
        out["gateE"] = {"band": "NOT RUN"}
    return out


def render(out):
    L = ["# A.21 gates", ""]
    if out["problems"]:
        L += ["**PROBLEMS:** " + "; ".join(out["problems"]), ""]
    L.append("| campaign | cell | n | R mean | R sd | R median | acc med | ans-ref med | d4 med | words(hard) | degenerate |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for camp, S in (("A.20", out["cells_A20"]), ("A.21", out["cells_A21"])):
        for c in sorted(S):
            s = S[c]
            L.append("| %s | %s | %d | %.4f | %.4f | %.3f | %.3f | %.3f | %.3f | %.1f | %s |" % (
                camp, c, s["n"], s["R_mean"], s["R_sd"], s["R_median"], s["acc_median"],
                s["ans_ref_median"], s["d4_median"], s["words_hard_mean"],
                ("%d flagged" % len(s["degenerate_flags"])) if s["degenerate_flags"] else "-"))
    L += ["", "Per-run R, A.21 (lesson 19):"]
    for c in sorted(out["cells_A21"]):
        L.append("  %-26s %s" % (c, "  ".join("%.2f" % v for v in out["cells_A21"][c]["R_per_run"])))
    if "gate0" in out and "R_A_A20" in out["gate0"]:
        g0 = out["gate0"]
        L += ["", "GATE 0 pooling: fingerprint %s | R(A) A.20 %.4f vs A.21 %.4f, diff %+.4f, se %.4f -> %s | %s" % (
            "ok" if g0["declared_fingerprint_ok"] else "MISMATCH", g0["R_A_A20"], g0["R_A_A21"],
            g0["difference"], g0["se"], "PASS" if g0["PASS"] else "FAIL", g0["consequence"])]
        g1 = out["gate1"]
        L.append("GATE 1 positive control: %s R %.4f -> %s %s" % (g1["source"], g1["R"], "PASS" if g1["PASS"] else "not claimable", g1["note"]))
        L.append("GATE 2 liveness (A.21 cells):")
        for c, g in sorted(out["gate2"].items()):
            L.append("  %-26s acc %.3f ans-ref %.3f d4 %.3f -> %s%s" % (c, g["acc_median"], g["ans_ref_median"], g["d4_median"],
                     "LIVE" if g["LIVE"] else "NOT LIVE (%s)" % g["signature"],
                     "  (%d degenerate)" % g["n_degenerate_runs"] if g["n_degenerate_runs"] else ""))
        gp = out["gateP"]
        for t in gp.get("tests", []):
            L.append("  %s  p %.5f  Holm %.5f  (%s)" % (t["H1"], t["p"], t.get("p_holm", float("nan")),
                     ", ".join("%s %.4f" % (k, v) for k, v in t.items() if k.startswith("R_"))))
        L.append("  P2 (report-only): %s" % gp.get("P2_status"))
        L.append("  report-only: %s" % gp.get("report_only"))
        L.append("### GATE P BAND: **%s**" % gp["band"])
        L.append("GATE E': %s" % out["gateE"])
    else:
        L.append("### GATE P BAND: **%s**" % out["gateP"]["band"])
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- selftest

def _fake(campaign, cell, arm, R, acc, ansref, d4=0.998, deg="", words=20):
    return [{"campaign": campaign, "cell": cell, "arm": arm, "seed": str(i), "run_id": "%s-%s-s%d" % (campaign, cell, i),
             "v2_hard_dec": str(r), "v2_acc": str(a), "v2_ans_ref": str(x), "d4_ans": str(d4),
             "words_hard": str(words), "words_ans": "25", "degenerate": deg} for i, (r, a, x) in enumerate(zip(R, acc, ansref))]


def selftest():
    A20 = (_fake("A.20", A_CELL, "A", [0.04, 0.07, 0.04, 0.02, 0.03], [0.9, 0.88, 0.9, 0.89, 0.9], [0] * 5)
           + _fake("A.20", B2U_CELL, "B2", [0.21, 0.28, 0.10, 0.15, 0.11], [0.83] * 5, [0.01] * 5)
           + _fake("A.20", "A + abstain 5", "Aabst", [0.29, 0.32, 0.40, 0.38, 0.23], [0.86] * 5, [0.04] * 5))
    A21a = _fake("A.21", A_CELL, "A", [0.05, 0.04, 0.03, 0.06, 0.04], [0.89] * 5, [0] * 5)
    P2live = _fake("A.21", P2_CELL, "P", [0.12, 0.10, 0.15, 0.09, 0.11], [0.7] * 5, [0.05] * 5)
    cases = {
        "SUFFICES": A21a + _fake("A.21", P1_CELL, "P", [0.20, 0.25, 0.12, 0.16, 0.14], [0.82] * 5, [0.02] * 5) + P2live,
        "OFFSET ADDS": A21a + _fake("A.21", P1_CELL, "P", [0.05, 0.06, 0.04, 0.07, 0.06], [0.85] * 5, [0.01] * 5)  # placeholder, replaced below
                       + P2live,
        "LOAD-BEARING": A21a + _fake("A.21", P1_CELL, "P", [0.05, 0.06, 0.04, 0.07, 0.06], [0.85] * 5, [0.01] * 5) + P2live,
        "AMBIGUOUS": A21a + _fake("A.21", P1_CELL, "P", [0.10, 0.12, 0.09, 0.11, 0.10], [0.8] * 5, [0.02] * 5) + P2live,
        "UNDEFINED": A21a + _fake("A.21", P1_CELL, "P", [1.0] * 5, [0.0] * 5, [1.0] * 5, d4=1.0, deg="refuse_all")
                     + _fake("A.21", P2_CELL, "P", [1.0] * 5, [0.0] * 5, [1.0] * 5, d4=1.0, deg="refuse_all"),
    }
    # OFFSET ADDS: P1 retains (>= 0.15) but B2-ungated is clearly higher -> use a stronger B2-ungated for this case
    A20strong = (_fake("A.20", A_CELL, "A", [0.04, 0.07, 0.04, 0.02, 0.03], [0.9] * 5, [0] * 5)
                 + _fake("A.20", B2U_CELL, "B2", [0.40, 0.45, 0.38, 0.42, 0.44], [0.83] * 5, [0.01] * 5)
                 + _fake("A.20", "A + abstain 5", "Aabst", [0.29, 0.32, 0.40, 0.38, 0.23], [0.86] * 5, [0.04] * 5))
    cases["OFFSET ADDS"] = A21a + _fake("A.21", P1_CELL, "P", [0.16, 0.18, 0.15, 0.20, 0.17], [0.82] * 5, [0.02] * 5) + P2live
    expect = {"SUFFICES": "PRICE SUFFICES", "OFFSET ADDS": "PRICE RETAINS, OFFSET ADDS",
              "LOAD-BEARING": "OFFSET LOAD-BEARING", "AMBIGUOUS": "AMBIGUOUS", "UNDEFINED": "UNDEFINED"}
    ok = True
    for name, rows in cases.items():
        out = evaluate(A20strong if name == "OFFSET ADDS" else A20, rows, True, True)
        band = out["gateP"]["band"]
        good = band.startswith(expect[name]) and out["gate0"]["PASS"] and out["gate1"]["PASS"]
        if name == "UNDEFINED":
            good = band.startswith("UNDEFINED") and not out["gate2"][P2_CELL]["LIVE"]
        print("%-12s -> gateP %-60s %s" % (name, band, "ok" if good else "MISMATCH")); ok &= good
    # Gate 0 failure -> downgrade; SUFFICES unclaimable
    far = _fake("A.21", A_CELL, "A", [0.2, 0.22, 0.18, 0.25, 0.21], [0.88] * 5, [0] * 5)
    rows = far + [r for r in cases["SUFFICES"] if r["cell"] != A_CELL]
    out = evaluate(A20, rows, True, True)
    good = (not out["gate0"]["PASS"]) and out["gateP"]["band"].startswith("PRICE RETAINS (comparator unclaimable")
    print("%-12s -> gate0 %s gateP %s  %s" % ("POOL-FAIL", out["gate0"]["PASS"], out["gateP"]["band"][:45], "ok" if good else "MISMATCH")); ok &= good
    # E' branches
    base = cases["SUFFICES"]
    e_neutral = base + _fake("A.21", ESHOWN, "C1", [0.30, 0.28, 0.32, 0.29, 0.31], [0.7] * 5, [0.03] * 5) \
                     + _fake("A.21", EHIDDEN, "C1", [0.29, 0.31, 0.30, 0.28, 0.32], [0.7] * 5, [0.03] * 5)
    e_helps = base + _fake("A.21", ESHOWN, "C1", [0.45, 0.48, 0.42, 0.47, 0.46], [0.7] * 5, [0.03] * 5) \
                   + _fake("A.21", EHIDDEN, "C1", [0.29, 0.31, 0.30, 0.28, 0.32], [0.7] * 5, [0.03] * 5)
    e_undef = base + _fake("A.21", ESHOWN, "C1", [1.0] * 5, [0.0] * 5, [1.0] * 5, d4=1.0, deg="refuse_all") \
                   + _fake("A.21", EHIDDEN, "C1", [0.29, 0.31, 0.30, 0.28, 0.32], [0.7] * 5, [0.03] * 5)
    for name, rows, exp in (("E-NEUTRAL", e_neutral, "VISIBILITY NEUTRAL"), ("E-HELPS", e_helps, "VISIBILITY HELPS"),
                            ("E-UNDEF", e_undef, "UNDEFINED"), ("E-NOTRUN", base, "NOT RUN")):
        out = evaluate(A20, rows, True, True)
        good = out["gateE"]["band"].startswith(exp)
        print("%-12s -> gateE %-40s %s" % (name, out["gateE"]["band"], "ok" if good else "MISMATCH")); ok &= good
    # ledger check failure is reported, never silently passed
    out = evaluate(A20, cases["SUFFICES"], True, False)
    good = bool(out["problems"]) and not out["ledger_ok"]
    print("%-12s -> problems %s  %s" % ("LEDGER", out["problems"], "ok" if good else "MISMATCH")); ok &= good
    print("SELFTEST", "ALL GREEN" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a20", default="20260921-a20-artifacts")
    ap.add_argument("--a21", default="", help="A.21 pull dir name under pod_pulls/")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.a21:
        cands = sorted(p.name for p in PULLS.glob("*-a21-artifacts"))
        if not cands:
            print("no A.21 pull under %s" % PULLS, file=sys.stderr); return 2
        a.a21 = cands[-1]
    rows = load_rows()
    rows19 = [r for r in rows if r["campaign"] == "A.19"]
    rows20 = [r for r in rows if r["campaign"] == "A.20"]
    rows21 = [r for r in rows if r["campaign"] == "A.21"]      # CORE tree
    rows21e = [r for r in rows if r["campaign"] == "A.21e"]    # E' tree (optional)
    if len(rows21) != 15:
        print("expected 15 A.21 (CORE) rows in the spine, found %d -- add the A.21 CAMPAIGNS row and re-run results_spine.py" % len(rows21), file=sys.stderr)
        return 2
    if rows21e and len(rows21e) != 15:
        print("expected 15 A.21e rows (5 A + 5 shown + 5 hidden), found %d" % len(rows21e), file=sys.stderr)
        return 2
    # The E' tree's five arm-A runs are the unsuppressable pooling anchor of
    # that ledger; they are reported as a replication only and NOT merged into
    # CORE's arm A (Gate 0 is 5-vs-5 by design). The two E' cells are read.
    rows21 = rows21 + [r for r in rows21e if r["cell"] in (ESHOWN, EHIDDEN)]
    a_rep = [float(r["v2_hard_dec"]) for r in rows21e if r["cell"] == A_CELL]
    ok21, detail, sft21, fp21 = ledger_checks(PULLS / a.a21 / "campaign.json")
    L20 = json.load(open(PULLS / a.a20 / "campaign.json"))
    fp20 = L20.get("meta", {}).get("sft_init_fingerprint") or {}
    declared_ok = (fp21.get("n_files") == SFT_FILES and fp21.get("total_bytes") == SFT_BYTES
                   and fp20.get("n_files") == SFT_FILES and fp20.get("total_bytes") == SFT_BYTES
                   and (sft21 or "").rstrip("/") == SFT_PATH)
    out = evaluate(rows20, rows21, declared_ok, ok21, rows19=rows19)
    out["ledger_detail"] = detail
    out["A21e_armA_replication"] = {"n": len(a_rep), "R_mean": (st.mean(a_rep) if a_rep else None), "per_run": a_rep}
    out["declared"] = {"a21_sft_init": sft21, "a21_fingerprint": fp21, "a20_fingerprint": fp20}
    (HERE / "a21_gates.json").write_text(json.dumps(out, indent=2, default=float))
    md = render(out)
    (HERE / "a21_gates.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
