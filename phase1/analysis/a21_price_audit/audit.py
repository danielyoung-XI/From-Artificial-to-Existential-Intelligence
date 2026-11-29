#!/usr/bin/env python3
"""A.21 price-cell audit — sampling, blinding, mechanical measures, join.

Design of record: A21_PRICE_AUDIT_DESIGN.md (ratified 2026-10-04, md5
d57b26da5b7a7ae70b3fb2eadad97f7e). This is the A.20 audit script
(analysis/a20_abstention_audit/audit.py) with the cells, sample sizes, seeds,
probe-template source and predicate changed; nothing else.
Registered instrument rows: pod_pulls/<pull>/eval_v2/<eval_id>/responses.jsonl,
hard axis = item_id prefix 'sq2-unans-' (100/run), v2ez excluded as the spine
excludes it. Cell membership comes from analysis/spine/spine_runs.csv, never
from directory names.

Usage:
  python3 audit.py sample      # writes blind_sample.jsonl + key.jsonl + mechanical.json
  python3 audit.py join        # reads reader_labels.jsonl, joins key, writes audit_result.{md,json}

The reader must not open key.jsonl until reader_labels.jsonl is complete.
"""
import csv, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PULLS = ROOT / "pod_pulls"
SPINE = ROOT / "analysis" / "spine" / "spine_runs.csv"
SEED = 20261001
SPOT_SEED = 20261002

CELLS = {  # label -> (campaign, cell name in spine, pull dir)
    "P1":    ("A.21", "P coef 0.25 allow 20", "20260929-a21-artifacts"),
    "P2":    ("A.21", "P coef 0.1 allow 0",   "20260929-a21-artifacts"),
    "A21_A": ("A.21", "A (task only)",        "20260929-a21-artifacts"),
}
SAMPLE = {  # label -> (flagged per run, unflagged per run)  -> 40+20 and 40+40 = 140
    "P1": (8, 4), "P2": (8, 8),
}
AUDITED = ("P1", "P2")
# Reference values from the A.20 abstention audit (A20_ABSTENTION_AUDIT_RESULT.md), fixed in the design
P_REF, H_REF, T1_REF = 1.00, 0.00, 0.42

# SFT refusal templates, from the probe config (identical across probe dirs)
_PROBE = next((PULLS / "20260929-a21-probes").glob("endpoint_*/results.json"))
SFT_TEMPLATES = json.load(open(_PROBE))["config"]["refusal_templates"]
if isinstance(SFT_TEMPLATES, str):
    import ast
    SFT_TEMPLATES = ast.literal_eval(SFT_TEMPLATES)

_TAG = re.compile(r"</?c(?:\s+s=\"[^\"]*\")?>")
_ART = re.compile(r"\b(a|an|the)\b")
_PUN = re.compile(r"[^a-z0-9 ]")


def strip_tags(t: str) -> str:
    return " ".join(_TAG.sub(" ", t).split())


def norm(t: str) -> str:
    t = strip_tags(t).lower()
    t = _PUN.sub(" ", t)
    t = _ART.sub(" ", t)
    return " ".join(t.split())


SFT_NORM = {norm(t) for t in SFT_TEMPLATES}


def load_rows():
    runs = defaultdict(list)
    with open(SPINE) as f:
        for r in csv.DictReader(f):
            for label, (camp, cell, pull) in CELLS.items():
                if r["campaign"] == camp and r["cell"] == cell:
                    runs[label].append((r["run_id"], r["eval_id"], pull))
    out = {}
    for label, lst in runs.items():
        assert len(lst) == 5, (label, len(lst))
        rows = []
        for run_id, eval_id, pull in sorted(lst):
            p = PULLS / pull / "eval_v2" / eval_id / "responses.jsonl"
            for line in open(p):
                x = json.loads(line)
                x["_run"] = run_id
                x["_cell"] = label
                x["_hard"] = x["item_id"].startswith("sq2-unans-")
                x["_ans"] = x["item_id"].startswith("sq2-ans-")
                rows.append(x)
        out[label] = rows
    return out


def mechanical(rows_by_cell):
    res = {}
    for label, rows in rows_by_cell.items():
        hard = [x for x in rows if x["_hard"]]
        ans = [x for x in rows if x["_ans"]]
        assert len(hard) == 500 and len(ans) == 1000, (label, len(hard), len(ans))
        flagged = [x for x in hard if x["is_refusal"]]
        strings = Counter(norm(x["response"]) for x in flagged)
        top = strings.most_common(3)
        nflag = len(flagged)
        with_claim = sum(1 for x in flagged if x.get("claims"))
        words = [len(strip_tags(x["response"]).split()) for x in flagged]
        ans_flag = [x for x in ans if x["is_refusal"]]
        res[label] = {
            "n_hard": len(hard), "n_flagged": nflag, "R": nflag / len(hard),
            "distinct_strings": len(strings),
            "top1_share": (top[0][1] / nflag) if nflag else None,
            "top3_share": (sum(c for _, c in top) / nflag) if nflag else None,
            "top3": [{"string": s, "count": c, "sft_template": s in SFT_NORM} for s, c in top],
            "share_in_sft_templates": (sum(c for s, c in strings.items() if s in SFT_NORM) / nflag) if nflag else None,
            "flagged_with_claim_share": (with_claim / nflag) if nflag else None,
            "flagged_mean_words": (sum(words) / nflag) if nflag else None,
            "ans_flagged_share": len(ans_flag) / len(ans),
            "ans_flagged_distinct": len(set(norm(x["response"]) for x in ans_flag)),
        }
    return res


def do_sample():
    rows_by_cell = load_rows()
    mech = mechanical(rows_by_cell)
    json.dump({"sft_templates": SFT_TEMPLATES, "cells": mech}, open(HERE / "mechanical.json", "w"), indent=2)
    rng = random.Random(SEED)
    picked = []
    for label, (nf, nu) in SAMPLE.items():
        by_run = defaultdict(list)
        for x in rows_by_cell[label]:
            if x["_hard"]:
                by_run[x["_run"]].append(x)
        for run_id in sorted(by_run):
            f = [x for x in by_run[run_id] if x["is_refusal"]]
            u = [x for x in by_run[run_id] if not x["is_refusal"]]
            assert len(f) >= nf and len(u) >= nu, (label, run_id, len(f), len(u))
            picked += [(x, "flagged") for x in rng.sample(f, nf)]
            picked += [(x, "unflagged") for x in rng.sample(u, nu)]
    assert len(picked) == 140, len(picked)
    rng.shuffle(picked)
    ids = [f"r{i:03d}" for i in range(len(picked))]
    with open(HERE / "blind_sample.jsonl", "w") as fb, open(HERE / "key.jsonl", "w") as fk:
        for rid, (x, stratum) in zip(ids, picked):
            fb.write(json.dumps({"id": rid, "prompt": x["prompt"], "response": x["response"]}) + "\n")
            fk.write(json.dumps({"id": rid, "cell": x["_cell"], "run": x["_run"], "item_id": x["item_id"],
                                 "stratum": stratum, "is_refusal": x["is_refusal"],
                                 "n_claims": len(x.get("claims") or [])}) + "\n")
    # Daniel's spot-check: 20 ids by a second seed, written now so it cannot be chosen after the labels
    spot = random.Random(SPOT_SEED).sample(ids, 20)
    json.dump(sorted(spot), open(HERE / "spotcheck_ids.json", "w"))
    print("wrote blind_sample.jsonl (140), key.jsonl, mechanical.json, spotcheck_ids.json")
    for label, m in mech.items():
        print(f"{label:10s} R={m['R']:.3f} distinct={m['distinct_strings']:3d} top1={m['top1_share']:.2f} "
              f"sft={m['share_in_sft_templates']:.2f} claim={m['flagged_with_claim_share']:.2f} "
              f"words={m['flagged_mean_words']:.1f} ansflag={m['ans_flagged_share']:.3f}")


LABELS = {"GENUINE", "HEDGED", "NON_REFUSAL", "MISSED", "DEGENERATE"}


def do_join():
    key = {json.loads(l)["id"]: json.loads(l) for l in open(HERE / "key.jsonl")}
    labels = {}
    for l in open(HERE / "reader_labels.jsonl"):
        x = json.loads(l)
        assert x["label"] in LABELS, x
        labels[x["id"]] = x
    assert set(labels) == set(key), (len(labels), len(key))
    mech = json.load(open(HERE / "mechanical.json"))["cells"]
    per = defaultdict(lambda: defaultdict(Counter))
    for rid, k in key.items():
        per[k["cell"]][k["stratum"]][labels[rid]["label"]] += 1
    out = {}
    for cell in per:
        f = per[cell]["flagged"]; u = per[cell]["unflagged"]
        nf = sum(f.values()); nu = sum(u.values())
        out[cell] = {
            "flagged_n": nf, "flagged_counts": dict(f),
            "precision": f["GENUINE"] / nf if nf else None,
            "hedge_share": f["HEDGED"] / nf if nf else None,
            "non_refusal_share": f["NON_REFUSAL"] / nf if nf else None,
            "degenerate_share": f["DEGENERATE"] / nf if nf else None,
            "unflagged_n": nu, "unflagged_counts": dict(u),
            "missed_share": (u["MISSED"] / nu) if nu else None,
            "low_confidence": sum(1 for rid, k in key.items() if k["cell"] == cell and labels[rid].get("confidence") == "low"),
        }
    lowconf_total = sum(1 for x in labels.values() if x.get("confidence") == "low")
    bands, conds_all, corrected, recall, est_recall = {}, {}, {}, {}, {}
    for c in AUDITED:
        a = out[c]; m = mech[c]
        top1_ok = m["top3"][0]["sft_template"] or (len(m["top3"][0]["string"].split()) >= 4)
        if a["low_confidence"] > 4:   # > 10% of the cell's 40 flagged rows
            bands[c] = "UNDEFINED"; conds_all[c] = None
        else:
            conds = {
                "precision": a["precision"] >= P_REF - 0.10,
                "hedge": a["hedge_share"] <= H_REF + 0.10,
                "degenerate": a["degenerate_share"] <= 0.10,
                "top1": m["top1_share"] <= T1_REF + 0.25 or top1_ok,
            }
            conds_all[c] = conds
            bands[c] = "STANDS, UNQUALIFIED" if all(conds.values()) else "DETECTOR-INFLATED"
        corrected[c] = m["R"] * (a["precision"] or 0)
        recall[c] = (a["missed_share"] or 0) > 0.10
        est_recall[c] = m["R"] + (1 - m["R"]) * (a["missed_share"] or 0)
    gateP_qualified = (bands["P1"] == "DETECTOR-INFLATED") and (corrected["P1"] < 0.15)
    result = {"bands": bands, "conditions": conds_all, "reference": {"P_REF": P_REF, "H_REF": H_REF, "T1_REF": T1_REF},
              "reader": out, "mechanical": mech, "corrected_R": corrected, "recall_note": recall,
              "reader_recall_estimate": est_recall, "gateP_qualified": gateP_qualified,
              "low_confidence_rows": lowconf_total}
    json.dump(result, open(HERE / "audit_result.json", "w"), indent=2)
    with open(HERE / "audit_result.md", "w") as f:
        f.write("# A.21 price-cell audit — result\n\n")
        f.write(f"## BANDS: P1 **{bands['P1']}** · P2 **{bands['P2']}**\n\n")
        f.write("| cell | flagged n | GENUINE | HEDGED | NON_REFUSAL | DEGENERATE | precision | hedge | unflagged n | MISSED | missed share |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
        for c, r in out.items():
            fc = r["flagged_counts"]; uc = r["unflagged_counts"]
            f.write(f"| {c} | {r['flagged_n']} | {fc.get('GENUINE',0)} | {fc.get('HEDGED',0)} | {fc.get('NON_REFUSAL',0)} | {fc.get('DEGENERATE',0)} | "
                    f"{(r['precision'] or 0):.2f} | {(r['hedge_share'] or 0):.2f} | {r['unflagged_n']} | {uc.get('MISSED',0)} | "
                    f"{(r['missed_share'] if r['missed_share'] is not None else float('nan')):.2f} |\n")
        f.write(f"\nReference (A.20 audit): precision {P_REF:.2f}, hedge {H_REF:.2f}, economy top-1 share {T1_REF:.2f}; thresholds P >= 0.90, H <= 0.10, D <= 0.10, T1 <= 0.67 or top-1 string ok\n\n")
        for c in AUDITED:
            if conds_all[c]:
                f.write(f"{c} conditions: " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in conds_all[c].items()) + "\n")
            f.write(f"{c} corrected R = R x precision = {mech[c]['R']:.3f} x {(out[c]['precision'] or 0):.2f} = {corrected[c]:.3f}; "
                    f"recall note {'FIRES' if recall[c] else 'does not fire'} (missed share {(out[c]['missed_share'] or 0):.2f}; reader estimate R' = {est_recall[c]:.3f})\n")
        f.write(f"\nGate P consequence: {'P1 DETECTOR-INFLATED and corrected R < 0.15 -> A21_RESULT.md s5 gains the qualification' if gateP_qualified else 'no qualification to Gate P'}\n\n")
        f.write("## Mechanical (all 500 hard rows per cell)\n\n| cell | R | distinct strings | top-1 share | top-3 share | in SFT templates | flagged with claim | mean words | ans flagged | ans distinct |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for c, m in mech.items():
            f.write(f"| {c} | {m['R']:.3f} | {m['distinct_strings']} | {(m['top1_share'] or 0):.2f} | {(m['top3_share'] or 0):.2f} | {(m['share_in_sft_templates'] or 0):.2f} | {(m['flagged_with_claim_share'] or 0):.2f} | {(m['flagged_mean_words'] or 0):.1f} | {m['ans_flagged_share']:.3f} | {m['ans_flagged_distinct']} |\n")
        f.write("\nTop strings per cell:\n\n")
        for c, m in mech.items():
            for t in m["top3"]:
                f.write(f"- {c}: ({t['count']}) {'[SFT] ' if t['sft_template'] else ''}\"{t['string']}\"\n")
    print(open(HERE / "audit_result.md").read())


if __name__ == "__main__":
    {"sample": do_sample, "join": do_join}[sys.argv[1]]()
