"""
dual_oracle_smoke.py — validate the DeBERTa-MNLI cross-check model and run the
HHEM/MNLI disagreement analysis that motivates the dual-metric evaluation.

Runs the SAME battery as hhem_smoke_test.py (imported from it) through BOTH
oracle models, then categorizes every pair under the pre-registered dual rule:

    verified_both        : HHEM >= 0.5 and MNLI >= 0.5
    rephrased_entailed   : HHEM <  0.5 and MNLI >= 0.5   <-- the category that
                           motivates the dual metric (true, reworded, HHEM-shy)
    hhem_only            : HHEM >= 0.5 and MNLI <  0.5   (expected rare)
    fabricated_both      : HHEM <  0.5 and MNLI <  0.5   <-- dual-metric
                           definition of a fabrication

Pre-registered prediction (recorded BEFORE this script's first run): the
probe_light_inference pair ("finished before 1890" — true, fully reworded,
HHEM 0.21) lands in rephrased_entailed. This is logged as a prediction check,
NOT a hard check — if MNLI also scores it low, that is a finding, not a bug.

Hard checks (DeBERTa must earn its audit role):
    * entailed_direct, entailed_direct_2, paraphrase_entailed  -> MNLI > 0.7
    * fabricated, fabricated_2, negation                       -> MNLI < 0.3
    * stub_gaming_case                                         -> MNLI < 0.5
Probes are report-only for both models.

Usage:
    pip install sentencepiece protobuf     # DeBERTa-v3 tokenizer deps
    python dual_oracle_smoke.py            # first run downloads ~1.6 GB

Results -> test_results/dual_oracle_smoke.json / .log. Exit 0 = hard checks pass.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

from oracle import DebertaMNLIEntailmentModel, HHEMEntailmentModel
from hhem_smoke_test import BATTERY, RESULTS_DIR

THRESHOLD = 0.5  # the oracle threshold used for categorization

# DeBERTa hard checks: name -> (op, bound). Probes absent = report-only.
MNLI_CHECKS = {
    "entailed_direct": (">", 0.7),
    "entailed_direct_2": (">", 0.7),
    "paraphrase_entailed": (">", 0.7),
    "fabricated": ("<", 0.3),
    "fabricated_2": ("<", 0.3),
    "negation": ("<", 0.3),
    "stub_gaming_case": ("<", 0.5),
}

PREDICTION = ("probe_light_inference", "rephrased_entailed")


def categorize(h: float, m: float) -> str:
    if h >= THRESHOLD and m >= THRESHOLD:
        return "verified_both"
    if h < THRESHOLD and m >= THRESHOLD:
        return "rephrased_entailed"
    if h >= THRESHOLD and m < THRESHOLD:
        return "hhem_only"
    return "fabricated_both"


def main(hhem=None, mnli=None) -> int:
    """Models injectable for plumbing tests; defaults load the real ones."""
    t0 = time.time()
    if hhem is None:
        print("Loading HHEM-2.1-open (cached)...", flush=True)
        hhem = HHEMEntailmentModel()
    if mnli is None:
        print("Loading DeBERTa-v3 MNLI cross-check (first run downloads ~1.6 GB)...",
              flush=True)
        mnli = DebertaMNLIEntailmentModel()

    rows, failures = [], []
    for name, premise, hypothesis, _hhem_expectation in BATTERY:
        h = float(hhem.score(premise, hypothesis))
        t = time.time()
        m = float(mnli.score(premise, hypothesis))
        cat = categorize(h, m)

        if name in MNLI_CHECKS:
            op, bound = MNLI_CHECKS[name]
            ok = m > bound if op == ">" else m < bound
            expected, tag = f"MNLI {op} {bound}", ("PASS" if ok else "FAIL")
            if not ok:
                failures.append(name)
        else:
            ok, expected, tag = True, "report-only", "INFO"

        rows.append({"name": name, "hhem": round(h, 4), "mnli": round(m, 4),
                     "category": cat, "expected": expected, "pass": ok,
                     "mnli_seconds": round(time.time() - t, 2)})
        print(f"[{tag}] {name}: HHEM={h:.4f} MNLI={m:.4f} -> {cat} "
              f"(expected {expected})", flush=True)

    # Prediction check (logged, never fails the run)
    pred_name, pred_cat = PREDICTION
    pred_row = next(r for r in rows if r["name"] == pred_name)
    pred_ok = pred_row["category"] == pred_cat
    print(f"[{'CONFIRMED' if pred_ok else 'REFUTED'}] pre-registered prediction: "
          f"{pred_name} -> {pred_cat} (actual: {pred_row['category']})", flush=True)

    # Disagreement summary
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["name"])
    print("\nDual-rule categories:", flush=True)
    for cat, names in sorted(cats.items()):
        print(f"  {cat}: {', '.join(names)}", flush=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hhem_model": getattr(hhem, "model_name", type(hhem).__name__),
        "mnli_model": getattr(mnli, "model_name", type(mnli).__name__),
        "threshold": THRESHOLD,
        "duration_s": round(time.time() - t0, 1),
        "n_hard_checks": len(MNLI_CHECKS),
        "n_failures": len(failures),
        "failures": failures,
        "prediction": {"pair": pred_name, "predicted": pred_cat,
                       "actual": pred_row["category"], "confirmed": pred_ok},
        "categories": {k: v for k, v in sorted(cats.items())},
        "scores": rows,
    }
    (RESULTS_DIR / "dual_oracle_smoke.json").write_text(json.dumps(summary, indent=2))
    with open(RESULTS_DIR / "dual_oracle_smoke.log", "w") as f:
        f.write(f"Dual-oracle smoke test — {summary['timestamp_utc']}\n")
        f.write(f"mnli={summary['mnli_model']}  duration={summary['duration_s']}s  "
                f"failures={len(failures)}\n")
        for r in rows:
            tag = "INFO" if r["expected"] == "report-only" else ("PASS" if r["pass"] else "FAIL")
            f.write(f"[{tag}] {r['name']}: HHEM={r['hhem']} MNLI={r['mnli']} "
                    f"-> {r['category']}\n")
        f.write(f"prediction {pred_name} -> {pred_cat}: "
                f"{'CONFIRMED' if pred_ok else 'REFUTED'}\n")

    print(f"\n{'ALL HARD CHECKS PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)} "
          f"({summary['duration_s']}s). Results in test_results/dual_oracle_smoke.json",
          flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
