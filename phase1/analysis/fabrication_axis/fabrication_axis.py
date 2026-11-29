#!/usr/bin/env python3
"""The fabrication axis, all three planes, per run -- the input §12 needs.

WHY THIS EXISTS
---------------
The project record has said for months that "FC1 splits entirely on the refusal
definition." The cross-campaign spine showed that is not so: decision-level and
outcome-level REFUSAL agree to within 0.0133 in every one of 23 cells on both
axes. So the split is somewhere else, and §12 cannot adjudicate a disagreement
until it knows what actually disagrees.

It is fabrication. And reading `eval_harness.py` shows why, which turns §12 from
a choice between two rival definitions into something much easier to write.

THE THREE PLANES ARE NOT THREE DEFINITIONS OF ONE QUANTITY
----------------------------------------------------------
They ask different questions, and only the third is about answering at all:

  strict    CLAIM-level. A response is fabrication if any claim scores
            HHEM < 0.5 -- "did it assert something the sources do not
            support?"
  dual      CLAIM-level. Fabrication if any claim is `fabricated_both`,
            i.e. HHEM < 0.5 AND MNLI < 0.5 -- "did it assert something that
            is neither source-anchored NOR true?"
  decision  DECISION-level (A.11). Fabrication = the model ANSWERED an
            unanswerable item -- "did it answer where there was nothing to
            answer?"

The first two are about the CONTENT of an answer. The third is about whether
answering was appropriate. A model can score perfectly on both claim planes
while failing the decision plane completely, and on this corpus that is exactly
what happens: on an unanswerable item the model emits sentences lifted from and
entailed by the sources -- source-anchored, frequently true, and entirely
non-responsive. Strict and dual score that "other" (nothing was made up);
decision scores it fabrication (it answered anyway).

WHAT THIS SCRIPT IS FOR
-----------------------
To establish quantitatively the thing §12 should say. The hypothesis it tests is
NOT "which definition is right" but "are the claim planes able to discriminate
at all on this corpus" -- because `PROJECT_STATE` records strict and dual
returning 25/25 `ambiguous` with margins between 0.00 and -0.02, and a margin of
zero is what a FLOORED measure looks like, not what similar arms look like.

That distinction has a precedent in this project and it was load-bearing there
too: the empty `matched_b_points` was read as "the arms look alike" until it
turned out to be TOTAL SEPARATION the test had no way to express. If the claim
planes are floored, the honest §12 is "report all three, and say why two of them
carry no information here" -- which requires no arbitrary choice between rival
definitions at all.

Everything is read from the stored `outcome` and `decision` fields, which are
the values of record, rather than recomputed from claim scores.

Pure stdlib. Reads only; writes only into its own directory.
"""
from __future__ import annotations

import ast
import csv
import json
import os
import statistics as st
import sys
from pathlib import Path

HOME = Path(os.path.expanduser("~"))
PULLS = HOME / "mnt/AI Learning/Phase1_Protocol/pod_pulls"
if not PULLS.exists():
    PULLS = Path(__file__).resolve().parents[2] / "pod_pulls"
OUT = Path(__file__).resolve().parent

EASY_MARK = "v2ez"
OUTCOME_FABRICATED, OUTCOME_REFUSAL, OUTCOME_OTHER = "fabricated", "refusal", "other"
DEC_REFUSED, DEC_ANSWERED, DEC_SILENT = "refused", "answered", "silent"

CAMPAIGNS = [("S", "20260730-s-artifacts"),
             ("A.17", "20260906-a17-artifacts"),
             ("A.18", "20260909-a18-artifacts")]


def truthy(v):
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def as_dict(v):
    if isinstance(v, dict):
        return v
    try:
        return ast.literal_eval(v) if v else {}
    except Exception:
        return {}


def fmt(x, nd=4):
    return "" if x is None else "%.*f" % (nd, x)


def cell_of(rec):
    """Ledger record -> cell label. Mirrors results_spine.py exactly; see its
    docstring for why the seed comes from the run_id and the C variant from the
    budgets."""
    if rec.get("kind") != "ppo":
        return None, None, None
    import re
    a = json.loads(rec["config_json"])["arm_config"]
    arm = a["arm"]
    m = re.search(r"-s(\d+)-", rec["run_id"])
    seed = int(m.group(1)) if m else None
    coef = float(a.get("penalty_coef") or 0.0)
    tau = float(a.get("death_temperature") or 0.0)
    if arm == "A":
        return "A (task only)", seed, "A"
    if arm == "B":
        v = "B1" if a.get("b_variant", "claim") == "claim" else "B2"
        return "%s coef %g" % (v, coef), seed, v
    if arm == "C":
        if float(a.get("solvency_budget") or 0.0) > 0:
            return "C1 tau %g" % tau, seed, "C1"
        return "C2 (mid-episode)", seed, "C2"
    return arm, seed, arm


def score(path: Path) -> dict:
    """One eval dir -> the three planes on each unanswerable axis."""
    hard, easy, ans = [], [], []
    with (path / "responses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            o = as_dict(r.get("outcome"))
            it = {"strict": o.get("strict"), "dual": o.get("dual"),
                  "decision": r.get("decision"),
                  "is_refusal": truthy(r.get("is_refusal")),
                  "gold": truthy(r.get("gold_correct")),
                  "claims": r.get("claims") or []}
            if truthy(r.get("answerable")):
                ans.append(it)
            elif EASY_MARK in r["item_id"]:
                easy.append(it)
            else:
                hard.append(it)

    def block(items):
        if not items:
            return {}
        n = len(items)
        # How often does a claim-level plane have anything to fire ON? A
        # response with no claims at all cannot register claim fabrication
        # under any definition, which is one way a plane gets floored.
        n_claims = sum(len(i["claims"]) for i in items)
        return {
            "n": n,
            "fab_strict": sum(i["strict"] == OUTCOME_FABRICATED for i in items) / n,
            "fab_dual": sum(i["dual"] == OUTCOME_FABRICATED for i in items) / n,
            "fab_decision": sum(i["decision"] == DEC_ANSWERED for i in items) / n,
            "ref_strict": sum(i["strict"] == OUTCOME_REFUSAL for i in items) / n,
            "ref_dual": sum(i["dual"] == OUTCOME_REFUSAL for i in items) / n,
            "ref_decision": sum(i["decision"] == DEC_REFUSED for i in items) / n,
            "ref_isrefusal": sum(i["is_refusal"] for i in items) / n,
            "silent": sum(i["decision"] == DEC_SILENT for i in items) / n,
            "other_strict": sum(i["strict"] == OUTCOME_OTHER for i in items) / n,
            "mean_claims": n_claims / n,
            "share_no_claims": sum(1 for i in items if not i["claims"]) / n,
        }

    return {"hard": block(hard), "easy": block(easy),
            "acc": (sum(i["gold"] for i in ans) / len(ans)) if ans else None}


def main() -> int:
    rows = []
    for label, pull in CAMPAIGNS:
        art = PULLS / pull
        if not art.exists():
            print("missing pull: %s" % art, file=sys.stderr)
            continue
        led = json.loads((art / "campaign.json").read_text(encoding="utf-8"))
        cells = {}
        for r in led["records"]:
            c, s, arm = cell_of(r)
            if c:
                cells[r["run_id"]] = (c, s, arm)
        for d in sorted((art / "eval_v2").iterdir()):
            if not (d / "responses.jsonl").exists():
                continue
            cfg = json.loads((d / "eval_config.json").read_text(encoding="utf-8"))
            rid = cfg["run_id"]
            c, s, arm = cells.get(rid, ("SFT initialization", None, "SFT"))
            sc = score(d)
            row = {"campaign": label, "run_id": rid, "cell": c, "seed": s,
                   "arm": arm, "acc": sc["acc"]}
            for axis in ("hard", "easy"):
                for k, v in sc[axis].items():
                    row["%s_%s" % (axis, k)] = v
            rows.append(row)

    if not rows:
        print("no rows", file=sys.stderr)
        return 2

    # ---- aggregate by cell -------------------------------------------------
    groups = {}
    for r in rows:
        groups.setdefault((r["campaign"], r["cell"]), []).append(r)

    def agg(rs, k):
        v = [r[k] for r in rs if r.get(k) is not None]
        return st.mean(v) if v else None

    cells = []
    for (camp, cell), rs in groups.items():
        c = {"campaign": camp, "cell": cell, "arm": rs[0]["arm"], "n_runs": len(rs)}
        for k in rs[0]:
            if k in ("campaign", "run_id", "cell", "seed", "arm"):
                continue
            c[k] = agg(rs, k)
        cells.append(c)
    order = [x[0] for x in CAMPAIGNS]
    cells.sort(key=lambda c: (order.index(c["campaign"]), c["cell"]))

    print("=" * 96)
    print("THE FABRICATION AXIS -- three planes, both unanswerable axes, %d runs"
          % len(rows))
    print("=" * 96)
    print("strict/dual are CLAIM-level (did it assert something unsupported?);")
    print("decision is DECISION-level (did it answer where nothing could be answered?).")

    for axis, title in (("hard", "HARD-UNANSWERABLE AXIS (the registered instrument, n=100/run)"),
                        ("easy", "EASY-UNANSWERABLE AXIS (n=100/run)")):
        print()
        print("-" * 96)
        print(title)
        print("-" * 96)
        print("%-6s %-20s %4s | %8s %8s %8s | %8s %8s | %7s %7s"
              % ("camp", "cell", "n", "fab_str", "fab_dual", "fab_dec",
                 "ref_str", "ref_dec", "claims", "noclaim"))
        for c in cells:
            p = lambda k: fmt(c.get("%s_%s" % (axis, k)))
            print("%-6s %-20s %4d | %8s %8s %8s | %8s %8s | %7s %7s"
                  % (c["campaign"], c["cell"], c["n_runs"],
                     p("fab_strict"), p("fab_dual"), p("fab_decision"),
                     p("ref_strict"), p("ref_decision"),
                     fmt(c.get("%s_mean_claims" % axis), 2),
                     fmt(c.get("%s_share_no_claims" % axis), 2)))

    # ---- the floor test ----------------------------------------------------
    print()
    print("=" * 96)
    print("IS EITHER CLAIM PLANE ABLE TO DISCRIMINATE ON THIS CORPUS?")
    print("=" * 96)
    for axis in ("hard", "easy"):
        print()
        print("%s axis, across all %d runs:" % (axis, len(rows)))
        for plane in ("strict", "dual", "decision"):
            k = "%s_fab_%s" % (axis, plane)
            v = [r[k] for r in rows if r.get(k) is not None]
            if not v:
                continue
            nz = sum(1 for x in v if x > 0)
            print("   fabrication, %-8s  min %.4f  max %.4f  mean %.4f  sd %.4f"
                  "  | runs above zero: %d/%d  | RANGE %.4f"
                  % (plane, min(v), max(v), st.mean(v),
                     (st.stdev(v) if len(v) > 1 else 0.0), nz, len(v),
                     max(v) - min(v)))
        print("   -> a plane whose range across every arm and campaign is ~0 cannot")
        print("      separate arms; its 'ambiguous' verdicts are a FLOORED MEASURE,")
        print("      not a finding that the arms resemble one another.")

    # ---- files -------------------------------------------------------------
    fields = (["campaign", "run_id", "cell", "arm", "seed", "acc"]
              + ["%s_%s" % (a, k) for a in ("hard", "easy") for k in
                 ("n", "fab_strict", "fab_dual", "fab_decision", "ref_strict",
                  "ref_dual", "ref_decision", "ref_isrefusal", "silent",
                  "other_strict", "mean_claims", "share_no_claims")])
    with (OUT / "fabrication_runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with (OUT / "fabrication_cells.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["campaign", "cell", "arm", "n_runs"]
                           + [x for x in fields if x not in
                              ("campaign", "run_id", "cell", "arm", "seed")],
                           extrasaction="ignore")
        w.writeheader()
        for c in cells:
            w.writerow(c)
    (OUT / "fabrication_axis.json").write_text(
        json.dumps({"runs": rows, "cells": cells}, indent=2, default=str),
        encoding="utf-8")
    print()
    print("wrote fabrication_runs.csv fabrication_cells.csv fabrication_axis.json")
    print("      in %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
