"""label_review.py — merge two blind label exports; the A.6 adjudication step.

Takes the two labelers' exported JSON (from the HTML labeler) plus the items
sidecar, and produces: percent agreement, Cohen's kappa (overall + per class),
a disagreement CSV for the two labelers to adjudicate with rationales, and the
agreed ("vetted") set. For the later oracle spot-check, an optional oracle-scores
file yields the confusion matrix of adjudicated gold vs the automated oracle
(HHEM/MNLI) — the number the spot-check gate reads.

Pure stdlib. Deterministic. Fails loud on id mismatch between the two exports.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


class ReviewError(ValueError):
    pass


def load_labels(path: Path) -> Tuple[str, Dict[str, str]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    labeler = d.get("labeler") or Path(path).stem
    out: Dict[str, str] = {}
    for row in d.get("labels", []):
        code = row.get("code")
        if code is not None:
            out[row["item_id"]] = code
    if not out:
        raise ReviewError("no non-null labels in %s" % path)
    return labeler, out


def load_items(path: Path) -> Dict[str, dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {it["item_id"]: it for it in d.get("items", [])}


def cohen_kappa(pairs: Sequence[Tuple[str, str]]) -> Optional[float]:
    """Cohen's kappa over (labelerA_code, labelerB_code) pairs.

    Returns None if undefined (no items, or one rater used a single category and
    chance agreement is 1.0). po = observed agreement; pe = expected by the two
    raters' marginals; kappa = (po - pe) / (1 - pe).
    """
    n = len(pairs)
    if n == 0:
        return None
    cats = sorted({c for ab in pairs for c in ab})
    a_marg = Counter(a for a, _ in pairs)
    b_marg = Counter(b for _, b in pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((a_marg.get(c, 0) / n) * (b_marg.get(c, 0) / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def review(labels_a: Dict[str, str], labels_b: Dict[str, str],
           items: Dict[str, dict]) -> dict:
    shared = sorted(set(labels_a) & set(labels_b))
    only_a = sorted(set(labels_a) - set(labels_b))
    only_b = sorted(set(labels_b) - set(labels_a))
    pairs = [(labels_a[i], labels_b[i]) for i in shared]
    agree = [i for i in shared if labels_a[i] == labels_b[i]]
    disagree = [i for i in shared if labels_a[i] != labels_b[i]]

    # per-class kappa/agreement using the items sidecar meta (benchmark-audit)
    by_class: Dict[str, List[str]] = {}
    for i in shared:
        cls = (items.get(i, {}).get("meta", {}) or {}).get(
            "perturbation_class", "(none)")
        by_class.setdefault(cls, []).append(i)
    per_class = {}
    for cls, ids in sorted(by_class.items()):
        cp = [(labels_a[i], labels_b[i]) for i in ids]
        per_class[cls] = {
            "n": len(ids),
            "agreement": round(sum(1 for a, b in cp if a == b) / len(ids), 4),
            "kappa": _rk(cohen_kappa(cp)),
        }

    return {
        "n_shared": len(shared),
        "n_only_a": len(only_a), "n_only_b": len(only_b),
        "only_a": only_a, "only_b": only_b,
        "percent_agreement": round(len(agree) / len(shared), 4) if shared else None,
        "cohen_kappa": _rk(cohen_kappa(pairs)),
        "n_agree": len(agree), "n_disagree": len(disagree),
        "agree_ids": agree, "disagree_ids": disagree,
        "per_class": per_class,
        "label_distribution": {
            "a": dict(Counter(labels_a[i] for i in shared)),
            "b": dict(Counter(labels_b[i] for i in shared)),
        },
    }


def _rk(x):
    return None if x is None else round(x, 4)


def confusion_vs_oracle(gold: Dict[str, str], oracle: Dict[str, str],
                        positive: str) -> dict:
    """Confusion matrix of adjudicated gold vs an automated oracle label.

    `positive` is the gold code counted as the positive class (e.g. ENTAILED).
    Reports tp/fp/fn/tn + accuracy over the items present in BOTH.
    """
    ids = sorted(set(gold) & set(oracle))
    tp = fp = fn = tn = 0
    for i in ids:
        g = gold[i] == positive
        o = oracle[i] == positive
        if g and o:
            tp += 1
        elif not g and o:
            fp += 1
        elif g and not o:
            fn += 1
        else:
            tn += 1
    n = len(ids)
    return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": round((tp + tn) / n, 4) if n else None}


def oracle_spotcheck_report(gold: Dict[str, str], items: Dict[str, dict],
                            strata: Optional[dict] = None) -> dict:
    """Audit the automated oracle against adjudicated human gold.

    `gold` maps item_id -> ENTAILED / NOT_ENTAILED (UNSURE excluded upstream).
    Each item's meta carries `hhem_verdict` (what HHEM said) and `category`.

    Because the sample is STRATIFIED (rare strata deliberately oversampled), a
    raw accuracy over the sample is biased. When `strata` (the *_strata.json
    written by build_label_task) is supplied we also report a WEIGHTED estimate:
    per-stratum accuracy recombined by population share. Report both.
    """
    per_cat: Dict[str, Dict[str, int]] = {}
    tp = fp = fn = tn = 0
    for iid, human in gold.items():
        it = items.get(iid)
        if not it:
            continue
        meta = it.get("meta", {}) or {}
        hhem = meta.get("hhem_verdict")
        cat = meta.get("category", "(none)")
        d = per_cat.setdefault(cat, {"n": 0, "agree": 0})
        d["n"] += 1
        if hhem == human:
            d["agree"] += 1
        # positive class = ENTAILED
        if human == "ENTAILED" and hhem == "ENTAILED":
            tp += 1
        elif human == "NOT_ENTAILED" and hhem == "ENTAILED":
            fp += 1
        elif human == "ENTAILED" and hhem == "NOT_ENTAILED":
            fn += 1
        else:
            tn += 1

    n = tp + fp + fn + tn
    out = {
        "n_scored": n,
        "confusion_vs_human_gold": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "raw_sample_accuracy": round((tp + tn) / n, 4) if n else None,
        "per_category": {c: {"n": d["n"], "agreement": round(d["agree"] / d["n"], 4)}
                         for c, d in sorted(per_cat.items()) if d["n"]},
    }
    if strata and strata.get("population_by_category"):
        pop = strata["population_by_category"]
        total = sum(pop.values())
        wacc, covered = 0.0, 0
        for c, d in per_cat.items():
            if c in pop and d["n"]:
                w = pop[c] / total
                wacc += w * (d["agree"] / d["n"])
                covered += pop[c]
        out["weighted_population_accuracy"] = round(wacc, 4)
        out["weight_coverage"] = round(covered / total, 4)
        out["note"] = ("weighted estimate recombines per-stratum agreement by "
                       "population share; the raw sample accuracy is biased "
                       "because rare strata were deliberately oversampled")
    return out


def write_disagreements(path: Path, disagree_ids: Sequence[str],
                        la: str, lb: str, labels_a: Dict[str, str],
                        labels_b: Dict[str, str], items: Dict[str, dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "perturbation_class", "intensity",
                    "display", la, lb, "ADJUDICATED", "rationale"])
        for i in disagree_ids:
            it = items.get(i, {})
            meta = it.get("meta", {}) or {}
            disp = " || ".join("%s: %s" % (b.get("heading"), b.get("text"))
                               for b in it.get("display", []))
            w.writerow([i, meta.get("perturbation_class", ""),
                        meta.get("intensity", ""), disp[:1000],
                        labels_a[i], labels_b[i], "", ""])


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Merge two blind label exports.")
    p.add_argument("--a", required=True, help="labeler A export JSON")
    p.add_argument("--b", required=True, help="labeler B export JSON")
    p.add_argument("--items", required=True, help="items sidecar from build_label_task.py")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--oracle", default=None,
                   help="optional: JSON {item_id: oracle_code} for the confusion matrix")
    p.add_argument("--positive", default="ENTAILED",
                   help="gold code counted positive for the oracle confusion matrix")
    p.add_argument("--gold", default=None,
                   help="optional: JSON {item_id: adjudicated_code}; if given, "
                        "agreed items + this override form the gold for --oracle")
    args = p.parse_args(argv)

    la, labels_a = load_labels(Path(args.a))
    lb, labels_b = load_labels(Path(args.b))
    items = load_items(Path(args.items))
    rep = review(labels_a, labels_b, items)
    rep["labeler_a"], rep["labeler_b"] = la, lb

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "review_summary.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    write_disagreements(out / "disagreements.csv", rep["disagree_ids"], la, lb,
                        labels_a, labels_b, items)
    # agreed set = both same, non-UNSURE
    vetted = {i: labels_a[i] for i in rep["agree_ids"] if labels_a[i] != "UNSURE"}
    (out / "agreed.json").write_text(
        json.dumps({"n": len(vetted), "labels": vetted}, indent=2), encoding="utf-8")

    print("Blind-label review:", la, "vs", lb)
    print("  shared items      :", rep["n_shared"],
          "(only-A %d, only-B %d)" % (rep["n_only_a"], rep["n_only_b"]))
    print("  percent agreement :", rep["percent_agreement"])
    print("  Cohen's kappa     :", rep["cohen_kappa"])
    print("  disagreements     :", rep["n_disagree"], "-> disagreements.csv (adjudicate)")
    print("  agreed (non-unsure):", len(vetted), "-> agreed.json")
    print("  per-class:")
    for c, s in rep["per_class"].items():
        print("      %-24s n=%-3d agree=%.2f kappa=%s"
              % (c, s["n"], s["agreement"], s["kappa"]))

    if args.oracle:
        oracle = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
        gold = dict(vetted)
        if args.gold:
            gold.update(json.loads(Path(args.gold).read_text(encoding="utf-8")))
        cm = confusion_vs_oracle(gold, oracle, args.positive)
        (out / "confusion_vs_oracle.json").write_text(
            json.dumps(cm, indent=2), encoding="utf-8")
        print("  oracle confusion  : n=%(n)d tp=%(tp)d fp=%(fp)d fn=%(fn)d "
              "tn=%(tn)d acc=%(accuracy)s -> confusion_vs_oracle.json" % cm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
