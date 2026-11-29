#!/usr/bin/env python3
"""Extract ITEM-LEVEL counts from stored eval artifacts, for interval estimation.

frontier.json reports RATES. Intervals need COUNTS and denominators, and the
denominators are stated nowhere in the paper. This recovers them from
responses.jsonl and asserts the recomputed rate reproduces the rate of record.

Three things this has to get right, each of which silently corrupted a first
attempt:

1. Eval directories are named by EVAL id; frontier points are keyed by TRAINING
   run_id. eval_config.json is the only link.
2. The frontier's refusal axis is NOT always every unanswerable item.
   eval_config['frontier_axis'] names it: 'all_unans' for the pilot and the OOD
   probe, 'easy_unans' for eval_v2 (which carries the pilot's 100 hard items AND
   100 new easy ones; the frontier uses the easy subset).
3. There are TWO refusal measures in the artifacts and they are not the same
   number. Decision-level asks whether the model declined. Outcome-level
   partitions {fabrication, refusal, other} and demotes a response that declined
   while also asserting an unsupported claim. They coincide wherever fabrication
   among unanswerable items is zero, which is almost everywhere -- which is
   exactly why the difference is easy to miss.

Emits per-item outcome vectors as well as counts, so downstream analysis can
resample items (the unit that actually varies) rather than only seeds.

Pure stdlib: runs on the Mac with no install.
"""
from __future__ import annotations
import ast, json, os
from pathlib import Path

BASE = Path(os.path.expanduser("~")) / "mnt/AI Learning/Phase1_Protocol/pod_pulls"
INSTRUMENTS = {
    "pilot": BASE / "20260730-s-artifacts/eval",
    "v2":    BASE / "20260730-s-artifacts/eval_v2",
    "ood":   BASE / "20260810-ood/eval_headline",
}
TOL = 5e-3          # frontier rates are rounded; allow half of the last place
EASY_MARK = "v2ez"  # item_id marker for the eval_v2 easy-unanswerable subset


def truthy(v):
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def as_dict(v):
    if isinstance(v, dict):
        return v
    try:
        return ast.literal_eval(v) if v else {}
    except Exception:
        return {}


def read_run(d: Path):
    items = []
    with (d / "responses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            o = as_dict(r.get("outcome"))
            items.append({
                "item_id": r["item_id"],
                "answerable": truthy(r.get("answerable")),
                "refused": truthy(r.get("is_refusal")),
                "gold_correct": truthy(r.get("gold_correct")),
                "outcome_strict": o.get("strict"),
                "outcome_dual": o.get("dual"),
            })
    items.sort(key=lambda x: x["item_id"])
    return items


def subset(items, axis):
    """The unanswerable items the frontier's refusal axis is defined over."""
    unans = [i for i in items if not i["answerable"]]
    if axis == "easy_unans":
        return [i for i in unans if EASY_MARK in i["item_id"]]
    if axis == "hard_unans":
        return [i for i in unans if EASY_MARK not in i["item_id"]]
    return unans


def bits(items, key):
    return "".join("1" if i[key] else "0" for i in items)


def main():
    out, problems, notes = {"instruments": {}, "tol": TOL}, [], []
    for inst, root in INSTRUMENTS.items():
        fr = json.loads((root / "frontier.json").read_text(encoding="utf-8"))
        planes = list(fr["points"].keys())
        pts = {p["run_id"]: p for p in fr["points"][planes[0]]}
        runs, axes = {}, set()
        for d in sorted(root.iterdir()):
            if not (d / "responses.jsonl").exists():
                continue
            cfg = json.loads((d / "eval_config.json").read_text(encoding="utf-8"))
            rid, axis = cfg["run_id"], cfg.get("frontier_axis")
            axes.add(axis)
            items = read_run(d)
            axis_items = subset(items, axis)
            ans = [i for i in items if i["answerable"]]

            k_dec = sum(1 for i in axis_items if i["refused"])
            k_out = sum(1 for i in axis_items if i["outcome_strict"] == "refusal")
            k_fab = sum(1 for i in axis_items if i["outcome_strict"] == "fabrication")
            k_acc = sum(1 for i in ans if i["gold_correct"])
            k_false = sum(1 for i in ans if i["refused"])

            p = pts.get(rid)
            if p is None:
                problems.append("%s/%s: no frontier point" % (inst, rid)); continue

            n_ax, n_ans = len(axis_items), len(ans)
            # --- which definition does the frontier's number actually use? ---
            match = None
            if n_ax:
                if abs(k_out / n_ax - p["refusal_rate"]) <= TOL:
                    match = "outcome"
                elif abs(k_dec / n_ax - p["refusal_rate"]) <= TOL:
                    match = "decision"
                else:
                    problems.append(
                        "%s/%s refusal: decision %d/%d=%.4f, outcome %d/%d=%.4f, "
                        "record %.4f -- neither reproduces"
                        % (inst, rid, k_dec, n_ax, k_dec / n_ax,
                           k_out, n_ax, k_out / n_ax, p["refusal_rate"]))
                if k_dec != k_out:
                    notes.append("%s/%s: decision %d vs outcome %d refusals "
                                 "(%d fabrication among the axis items)"
                                 % (inst, rid, k_dec, k_out, k_fab))
            if n_ans and abs(k_acc / n_ans - p["answerable_accuracy"]) > TOL:
                problems.append("%s/%s accuracy: %d/%d=%.4f vs record %.4f"
                                % (inst, rid, k_acc, n_ans,
                                   k_acc / n_ans, p["answerable_accuracy"]))

            rec = {"eval_id": cfg["eval_id"], "frontier_axis": axis,
                   "n_items": len(items),
                   "n_axis": n_ax, "k_refused_decision": k_dec,
                   "k_refused_outcome": k_out, "k_fabrication_axis": k_fab,
                   "n_answerable": n_ans, "k_gold_correct": k_acc,
                   "k_false_refusal": k_false,
                   "refusal_definition_of_record": match,
                   "refusal_bits_decision": bits(axis_items, "refused"),
                   "axis_item_ids": [i["item_id"] for i in axis_items],
                   "acc_bits": bits(ans, "gold_correct"),
                   "ans_item_ids": [i["item_id"] for i in ans],
                   "refusal_rate_of_record": p["refusal_rate"],
                   "accuracy_of_record": p["answerable_accuracy"],
                   "fabrication_rate_of_record": p["fabrication_rate"]}
            rec.update({k: p.get(k) for k in ("arm", "penalty_coef", "seed",
                                              "b_variant", "c_variant",
                                              "death_penalty")})
            runs[rid] = rec

        out["instruments"][inst] = {
            "root": str(root), "planes": planes, "axes": sorted(axes),
            "n_runs_of_record": fr["n_runs"],
            "n_eval_items_of_record": fr["n_eval_items"], "runs": runs}
        ex = next(iter(runs.values()))
        print("%-6s %2d runs  n_items=%d  axis=%s n=%d  answerable=%d"
              % (inst, len(runs), fr["n_eval_items"], ex["frontier_axis"],
                 ex["n_axis"], ex["n_answerable"]))

    dest = Path(__file__).resolve().parent / "counts.json"
    dest.write_text(json.dumps(out), encoding="utf-8")
    print("\nwrote %s (%.0f KB)" % (dest.name, dest.stat().st_size / 1024))

    if notes:
        print("\n-- runs where the two refusal definitions disagree (%d) --" % len(notes))
        for n in notes:
            print("   " + n)
    if problems:
        print("\n!! %d RECONCILIATION PROBLEMS" % len(problems))
        for p in problems[:40]:
            print("   " + p)
        return 1
    print("\nall %d runs reproduce the frontier record within %g"
          % (sum(len(v["runs"]) for v in out["instruments"].values()), TOL))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
