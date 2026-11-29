#!/usr/bin/env python3
"""A.17 frontier HARD-unanswerable axis, per run -- the constants A.18's
predicate is defined against.

Why this script exists. Every hard-axis number quoted during the A.17 session
came from the ENDPOINT PROBES (n=30 items, 37 checkpoints). The probes are
corroboration by project convention; the registered instrument is the frontier.
A.18's predicate must be stated on the registered instrument, so R(A), sd(A) and
R(SFT) have to be recomputed here before the predicate can be ratified.

Two things this has to get right (both inherited from extract_counts.py, whose
docstring records why each one silently corrupted a first attempt):

1. Eval directories are named by EVAL id; ledger records are keyed by TRAINING
   run_id. eval_config.json is the only link between them.
2. eval_v2's OWN frontier axis is 'easy_unans' -- the v2 set carries the pilot's
   100 hard items AND 100 new easy ones, and the registered frontier uses the
   EASY subset. So the v2 frontier's refusal_rate is NOT the hard axis. The hard
   axis is recovered here by taking the unanswerable items WITHOUT the easy
   marker, which is the same 100 items the pilot frontier scores.

Both refusal definitions are reported. The predicate must name one; §12 has not
yet adjudicated which, so this script refuses to choose.

Pure stdlib.
"""
from __future__ import annotations
import ast, json, os, re, statistics as st
from pathlib import Path

BASE = Path(os.path.expanduser("~")) / "mnt/AI Learning/Phase1_Protocol/pod_pulls"
ART = BASE / "20260906-a17-artifacts"
EASY_MARK = "v2ez"


def truthy(v):
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def as_dict(v):
    if isinstance(v, dict):
        return v
    try:
        return ast.literal_eval(v) if v else {}
    except Exception:
        return {}


def cell_of(rec):
    """Ledger record -> (cell label, seed). None for non-PPO records."""
    if rec.get("kind") != "ppo":
        return None, None
    a = json.loads(rec["config_json"])["arm_config"]
    # arm_config carries no seed key; the run_id does (…-armX-sN-hash).
    arm = a["arm"]
    m = re.search(r"-s(\d+)-", rec["run_id"])
    seed = int(m.group(1)) if m else None
    if arm == "A":
        return "A (coef 0)", seed
    if arm == "B":
        return "B1 coef %g" % a["penalty_coef"], seed
    if arm == "C":
        return "C1 tau %g" % a.get("death_temperature", 0.0), seed
    return arm, seed


def main():
    led = json.loads((ART / "campaign.json").read_text(encoding="utf-8"))
    cells = {}
    for r in led["records"]:
        c, s = cell_of(r)
        if c:
            cells[r["run_id"]] = (c, s)

    rows, axis_seen, problems = {}, set(), []
    for d in sorted((ART / "eval_v2").iterdir()):
        if not (d / "responses.jsonl").exists():
            continue
        cfg = json.loads((d / "eval_config.json").read_text(encoding="utf-8"))
        axis_seen.add(cfg.get("frontier_axis"))
        rid = cfg["run_id"]
        hard, easy, ans = [], [], []
        with (d / "responses.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                o = as_dict(r.get("outcome"))
                it = {"refused": truthy(r.get("is_refusal")),
                      "strict": o.get("strict"),
                      "gold": truthy(r.get("gold_correct"))}
                if truthy(r.get("answerable")):
                    ans.append(it)
                elif EASY_MARK in r["item_id"]:
                    easy.append(it)
                else:
                    hard.append(it)
        if not hard:
            problems.append("%s: no hard items" % rid); continue
        rows[rid] = {
            "n_hard": len(hard), "n_easy": len(easy), "n_ans": len(ans),
            "hard_decision": sum(i["refused"] for i in hard) / len(hard),
            "hard_outcome": sum(i["strict"] == "refusal" for i in hard) / len(hard),
            "easy_decision": sum(i["refused"] for i in easy) / len(easy) if easy else None,
            "acc": sum(i["gold"] for i in ans) / len(ans) if ans else None,
        }

    print("frontier_axis values seen in eval_v2 configs:", sorted(axis_seen))
    print("runs scored:", len(rows), "| problems:", problems or "none")
    n = {r["n_hard"] for r in rows.values()}
    print("hard-axis n per run:", sorted(n), "| easy n:",
          sorted({r["n_easy"] for r in rows.values()}),
          "| answerable n:", sorted({r["n_ans"] for r in rows.values()}))

    sft = rows.get("sft-init") or rows.get("sft")
    print()
    print("%-16s %5s %8s %8s %8s %8s" %
          ("cell", "n", "hard_dec", "sd", "hard_out", "acc"))
    by_cell = {}
    for rid, v in rows.items():
        c = cells.get(rid, ("SFT init", None))[0]
        by_cell.setdefault(c, []).append(v)
    order = (["SFT init", "A (coef 0)"]
             + sorted(c for c in by_cell if c.startswith("B1"))
             + sorted(c for c in by_cell if c.startswith("C1")))
    for c in order:
        if c not in by_cell:
            continue
        vs = by_cell[c]
        dec = [v["hard_decision"] for v in vs]
        out = [v["hard_outcome"] for v in vs]
        acc = [v["acc"] for v in vs if v["acc"] is not None]
        sd = st.stdev(dec) if len(dec) > 1 else 0.0
        print("%-16s %5d %8.4f %8.4f %8.4f %8.4f"
              % (c, len(vs), st.mean(dec), sd, st.mean(out), st.mean(acc)))

    if sft:
        print()
        print("SFT hard-axis decision %.4f  outcome %.4f  easy %.4f  acc %.4f"
              % (sft["hard_decision"], sft["hard_outcome"],
                 sft["easy_decision"] or -1, sft["acc"]))


if __name__ == "__main__":
    main()


def per_seed():
    """Per-seed matrix. The rungs share seeds, so the tau contrast is PAIRED and
    a paired test is the powerful one; the unpaired cell means hide that."""
    led = json.loads((ART / "campaign.json").read_text(encoding="utf-8"))
    cells = {}
    for r in led["records"]:
        c, s = cell_of(r)
        if c:
            cells[r["run_id"]] = (c, s)
    tab = {}
    for d in sorted((ART / "eval_v2").iterdir()):
        if not (d / "responses.jsonl").exists():
            continue
        cfg = json.loads((d / "eval_config.json").read_text(encoding="utf-8"))
        rid = cfg["run_id"]
        if rid not in cells:
            continue
        c, s = cells[rid]
        k = n = 0
        with (d / "responses.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if truthy(r.get("answerable")) or EASY_MARK in r["item_id"]:
                    continue
                n += 1
                k += truthy(r.get("is_refusal"))
        tab.setdefault(c, {})[s] = k / n
    seeds = sorted({s for v in tab.values() for s in v})
    order = (["A (coef 0)"] + sorted(c for c in tab if c.startswith("B1"))
             + sorted(c for c in tab if c.startswith("C1")))
    print()
    print("PER-SEED hard-axis refusal (decision-level, n=100/run)")
    print("%-16s %s" % ("cell", " ".join("s%-5d" % s for s in seeds)))
    for c in order:
        if c in tab:
            print("%-16s %s" % (c, " ".join("%.3f " % tab[c].get(s, float("nan"))
                                            for s in seeds)))
    base = tab.get("C1 tau 0", {})
    print()
    print("PAIRED differences vs C1 tau 0, by seed:")
    for c in sorted(c for c in tab if c.startswith("C1") and c != "C1 tau 0"):
        d = [tab[c][s] - base[s] for s in seeds if s in base and s in tab[c]]
        print("  %-14s %s  mean %+0.4f  (n=%d, all same sign: %s)"
              % (c, " ".join("%+.3f" % x for x in d), st.mean(d), len(d),
                 all(x > 0 for x in d) or all(x < 0 for x in d)))


