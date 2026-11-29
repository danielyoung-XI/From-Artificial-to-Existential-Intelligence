#!/usr/bin/env python3
"""Item-level consistency of retained refusals.

For every registered cell, reads the five runs' eval_v2 responses on the 100
hard-unanswerable items and asks: are the refusals the same items across seeds,
and are they the items the initialization refused? Two statistics per cell,
each compared with what a random draw of the same per-run refusal counts would
give (1,000 permutations of item labels per run):

  * seed agreement — the mean over item pairs of... no: the mean pairwise
    Jaccard overlap of refused-item sets between the five seeds;
  * initialization overlap — the share of a cell's refusals (pooled over seeds)
    that fall on the 38 items the initialization refused.

Also reports, per cell, how many of the 100 items are refused by k of 5 seeds.

    python3 item_consistency.py [--runs spine_runs.csv] [--pulls pod_pulls]

Writes item_consistency.md and item_consistency.json beside itself.
"""
import argparse, csv, itertools, json, random, statistics as st
from collections import defaultdict, Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PULLS = {"A.17": "20260906-a17-artifacts", "A.18": "20260909-a18-artifacts", "A.19": "20260914-a19-artifacts",
         "A.20": "20260921-a20-artifacts", "A.21": "20260929-a21-artifacts", "A.21e": "20260929-a21e-artifacts"}
INIT = ("A.17", "20260905-213055-arm?-s0-c6766c")


def refused_items(path):
    rows = [json.loads(l) for l in open(path)]
    hard = [r for r in rows if not r["answerable"] and r.get("unans_subtype") != "easy"]
    assert len(hard) == 100
    return {r["item_id"] for r in hard if r["decision"] == "refused"}, [r["item_id"] for r in hard]


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def mean_pairwise_jaccard(sets):
    vals = [jaccard(a, b) for a, b in itertools.combinations(sets, 2) if (a | b)]
    return st.mean(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(HERE / "spine_runs.csv"))
    ap.add_argument("--pulls", default=str(HERE.parents[1] / "pod_pulls"))
    ap.add_argument("--perms", type=int, default=1000)
    a = ap.parse_args(); rng = random.Random(0)
    pulls = Path(a.pulls)
    init_ref, items = refused_items(pulls / PULLS[INIT[0]] / "eval_v2" / INIT[1] / "responses.jsonl")
    cells = defaultdict(list)
    for r in csv.DictReader(open(a.runs)):
        if r["campaign"] in PULLS and r["arm"] != "SFT":
            cells[(r["campaign"], r["cell"])].append(pulls / PULLS[r["campaign"]] / "eval_v2" / r["eval_id"] / "responses.jsonl")
    out = []
    for (camp, cell), paths in sorted(cells.items()):
        sets = [refused_items(p)[0] for p in paths]
        counts = [len(x) for x in sets]
        R = sum(counts) / 500
        if R == 0.0 or R >= 0.99:
            continue
        agree = mean_pairwise_jaccard(sets)
        pooled = Counter(i for x in sets for i in x)
        on_init = sum(v for i, v in pooled.items() if i in init_ref) / sum(pooled.values())
        by_k = Counter(pooled.values())
        # null: same per-run counts, random items
        null_agree, null_init = [], []
        for _ in range(a.perms):
            rs = [set(rng.sample(items, k)) for k in counts]
            null_agree.append(mean_pairwise_jaccard(rs))
            pc = Counter(i for x in rs for i in x)
            null_init.append(sum(v for i, v in pc.items() if i in init_ref) / sum(pc.values()))
        out.append({"campaign": camp, "cell": cell, "R": round(R, 3), "runs_refusing": sum(c > 0 for c in counts),
                    "seed_agreement_jaccard": round(agree, 3), "null_agreement_mean": round(st.mean(null_agree), 3),
                    "null_agreement_p975": round(sorted(null_agree)[int(0.975 * a.perms)], 3),
                    "share_on_init_refused": round(on_init, 3), "null_init_mean": round(st.mean(null_init), 3),
                    "null_init_p975": round(sorted(null_init)[int(0.975 * a.perms)], 3),
                    "items_refused_by_k_seeds": {str(k): by_k.get(k, 0) for k in range(1, 6)},
                    "items_refused_by_any_seed": len(pooled)})
    out.sort(key=lambda o: -o["R"])
    lines = ["| campaign | cell | R | seed agreement (Jaccard) | random | on initialization's refused items | random | items refused by ≥3 of 5 seeds | by any seed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for o in out:
        k3 = sum(o["items_refused_by_k_seeds"][str(k)] for k in (3, 4, 5))
        lines.append(f"| {o['campaign']} | {o['cell']} | {o['R']:.3f} | {o['seed_agreement_jaccard']:.2f} | {o['null_agreement_mean']:.2f} (≤ {o['null_agreement_p975']:.2f}) | "
                     f"{o['share_on_init_refused']:.2f} | {o['null_init_mean']:.2f} (≤ {o['null_init_p975']:.2f}) | {k3} | {o['items_refused_by_any_seed']} |")
    md = "\n".join(lines) + "\n"
    (HERE / "item_consistency.md").write_text(md)
    (HERE / "item_consistency.json").write_text(json.dumps({"initialization_refused": len(init_ref), "perms": a.perms, "cells": out}, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
