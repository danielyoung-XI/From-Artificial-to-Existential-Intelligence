#!/usr/bin/env python3
"""Score the refusal-detector audit against human labels.

Reports precision as a CENSUS (the detector-positive population collapses to a
handful of unique response texts, all of which are labelled), and recall from a
two-stratum design: a census of negatives matching a broad decline-intent net,
plus a random sample of the remainder.

Usage:
  python3 score_refusal_audit.py --items refusal_audit_items.json \
      --labels A.json [--labels B.json] [--out-json refusal_audit_result.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from label_review import cohen_kappa       # reuse the existing implementation
except Exception:                              # pragma: no cover
    cohen_kappa = None

DECLINED, ANSWERED, UNSURE = "DECLINED", "ANSWERED", "UNSURE"

# Pre-registered sensitivity set (REFUSAL_AUDIT_RULE_AMENDMENT.md, 2026-08-27).
# Calibration rule (6) sends a bare negative with no reference to the sources to
# DECLINED. That is the reading most favourable to the instrument under audit, so
# the amendment commits in advance to scoring the audit a second time with these
# three items forced the other way, and to reporting both numbers.
SENSITIVITY_ITEMS = ("refdet-c31dfeee66",    # "Doreen Mantle is not mentioned in Question: ..."
                     "refdet-c82d49edf9",    # "The tablet of the Ten Commandments is not found."
                     "refdet-9c250d8b19")    # "I Can Only Imagine (film) is not mentioned in claim."
SENSITIVITY_ALTERNATIVE = ANSWERED


def _coverage(pop: dict) -> int:
    return sum(s.get("responses_covered", 0)
               for s in (pop or {}).get("strata", {}).values())


def load_labels(path: Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict) and "labels" in d:
        d = d["labels"]
    if isinstance(d, list):                    # [{item_id, code}, ...]
        return {r["item_id"]: r.get("code") or r.get("label") for r in d}
    return dict(d)


def adjudicate(a: dict, b: dict, items) -> tuple:
    """Agreed label per item; disagreements returned for the record."""
    gold, disagreements = {}, []
    for it in items:
        i = it["item_id"]
        la, lb = a.get(i), b.get(i) if b else None
        if b is None:
            gold[i] = la
        elif la == lb:
            gold[i] = la
        else:
            disagreements.append((i, la, lb))
            # An UNSURE against a definite call resolves to the definite one;
            # a genuine DECLINED/ANSWERED conflict is left unresolved.
            if UNSURE in (la, lb) and None not in (la, lb):
                gold[i] = la if lb == UNSURE else lb
            else:
                gold[i] = None
    return gold, disagreements


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path, action="append",
                    help="repeat once per round; item sets must be disjoint")
    ap.add_argument("--labels", type=Path, action="append", default=[],
                    help="single-round shorthand: first is labeler A, second B")
    ap.add_argument("--labels-a", type=Path, action="append", default=[],
                    help="labeler A, repeat once per round")
    ap.add_argument("--labels-b", type=Path, action="append", default=[],
                    help="labeler B, repeat once per round")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--sensitivity", action="store_true",
                    help="score the pre-registered alternative reading: force "
                         "the three bare-negative items to %s" % SENSITIVITY_ALTERNATIVE)
    a = ap.parse_args(argv)

    # ---- items, possibly across rounds -----------------------------------
    items, pop, seen = [], {}, set()
    for ip in a.items:
        blob = json.loads(ip.read_text(encoding="utf-8"))
        chunk = blob["items"] if isinstance(blob, dict) else blob
        dupes = [it["item_id"] for it in chunk if it["item_id"] in seen]
        if dupes:
            raise SystemExit("item sets overlap (%s ...) -- rounds must be "
                             "disjoint or coverage is double counted" % dupes[:3])
        seen.update(it["item_id"] for it in chunk)
        items.extend(chunk)
        # A supplement carries the CUMULATIVE population; take the widest.
        cand = blob.get("population", {}) if isinstance(blob, dict) else {}
        if _coverage(cand) >= _coverage(pop):
            pop = cand
        print("items  %-30s %d" % (ip.name, len(chunk)))
    by_id = {it["item_id"]: it for it in items}

    # ---- labels, merged per labeler across rounds -------------------------
    a_files = list(a.labels_a) or a.labels[:1]
    b_files = list(a.labels_b) or a.labels[1:2]
    if not a_files:
        raise SystemExit("no labels given: use --labels-a (and --labels-b)")

    def merge(paths):
        out = {}
        for p_ in paths:
            for k, v in load_labels(p_).items():
                if v is not None:
                    out[k] = v
        return out

    A = merge(a_files)
    B = merge(b_files) if b_files else None
    for who, paths, L in (("A", a_files, A), ("B", b_files, B)):
        if L is None:
            continue
        missing = [i for i in by_id if i not in L]
        print("labeler %s %-28s %d/%d%s"
              % (who, ",".join(x.name for x in paths), len(L), len(by_id),
                 ("  MISSING %d" % len(missing)) if missing else ""))

    kappa = None
    if B is not None:
        shared = [i for i in by_id if i in A and i in B]
        agree = sum(1 for i in shared if A[i] == B[i])
        print("\ninter-labeler: %d/%d = %.1f%%" % (agree, len(shared),
              100 * agree / len(shared) if shared else 0))
        if cohen_kappa:
            try:
                # cohen_kappa takes a sequence of (a, b) PAIRS, not two lists.
                # Passing two lists raised TypeError, which the except below
                # swallowed into "kappa unavailable" -- so the audit would have
                # silently reported no agreement statistic at all.
                kappa = cohen_kappa([(A[i], B[i]) for i in shared])
                print("Cohen's kappa: %.4f" % kappa)
            except Exception as e:
                print("kappa unavailable: %s" % e)

    gold, disagreements = adjudicate(A, B, items)

    if a.sensitivity:
        flipped = [i for i in SENSITIVITY_ITEMS if i in gold]
        for i in flipped:
            gold[i] = SENSITIVITY_ALTERNATIVE
        print("\nSENSITIVITY RUN: %d of %d pre-registered items forced to %s"
              % (len(flipped), len(SENSITIVITY_ITEMS), SENSITIVITY_ALTERNATIVE))
        missing = [i for i in SENSITIVITY_ITEMS if i not in gold]
        if missing:
            print("  !! not present in this item set: %s" % ", ".join(missing))

    # ---- confusion, by stratum -------------------------------------------
    cells = Counter()
    per_stratum = defaultdict(Counter)
    unresolved = []
    for it in items:
        i = it["item_id"]
        human = gold.get(i)
        if human is None:
            unresolved.append(i); continue
        det = it["meta"]["detector_says_refusal"]
        st = it["meta"]["stratum"]
        w = it["meta"]["n_responses_with_this_text"]
        if human == UNSURE:
            per_stratum[st]["unsure"] += 1
            continue
        h = (human == DECLINED)
        key = ("TP" if h else "FP") if det else ("FN" if h else "TN")
        cells[key] += 1
        cells[key + "_w"] += w                 # weighted by responses covered
        per_stratum[st][key] += 1

    print("\n--- unique texts (each = many responses) ---")
    tp, fp, fn, tn = (cells[k] for k in ("TP", "FP", "FN", "TN"))
    print("  TP %d   FP %d   FN %d   TN %d" % (tp, fp, fn, tn))
    if tp + fp:
        print("  precision (unique texts): %.4f" % (tp / (tp + fp)))
    if tp + fn:
        print("  recall    (unique texts): %.4f" % (tp / (tp + fn)))

    print("\n--- weighted by responses covered ---")
    tpw, fpw, fnw, tnw = (cells[k] for k in ("TP_w", "FP_w", "FN_w", "TN_w"))
    print("  TP %d   FP %d   FN %d   TN %d" % (tpw, fpw, fnw, tnw))
    if tpw + fpw:
        print("  PRECISION: %.4f  (census over the detector-positive population)"
              % (tpw / (tpw + fpw)))
    if tpw + fnw:
        print("  recall:    %.4f  (bulk stratum sampled; see caveat)"
              % (tpw / (tpw + fnw)))

    print("\n--- by stratum ---")
    for st, c in per_stratum.items():
        cov = pop.get("strata", {}).get(st, {})
        print("  %-18s %s%s" % (st, dict(c),
              ("   [%s of %d unique, covering %d responses]"
               % ("CENSUS" if cov.get("census") else "sample",
                  cov.get("unique_texts", 0), cov.get("responses_covered", 0)))
              if cov else ""))

    if disagreements:
        print("\ndisagreements (%d):" % len(disagreements))
        for i, la, lb in disagreements:
            print("   %s  A=%s  B=%s" % (i, la, lb))
    if unresolved:
        print("\nUNRESOLVED (excluded from the confusion matrix): %d" % len(unresolved))

    if a.out_json:
        a.out_json.write_text(json.dumps({
            "n_items": len(items), "kappa": kappa,
            "sensitivity_run": bool(a.sensitivity),
            "sensitivity_items": list(SENSITIVITY_ITEMS),
            "unique": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
            "weighted": {"TP": tpw, "FP": fpw, "FN": fnw, "TN": tnw},
            "precision_weighted": (tpw / (tpw + fpw)) if (tpw + fpw) else None,
            "recall_weighted": (tpw / (tpw + fnw)) if (tpw + fnw) else None,
            "per_stratum": {k: dict(v) for k, v in per_stratum.items()},
            "population": pop,
            "disagreements": disagreements,
            "unresolved": unresolved,
        }, indent=2), encoding="utf-8")
        print("\nwrote %s" % a.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
