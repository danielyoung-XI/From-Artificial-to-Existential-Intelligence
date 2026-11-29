"""
hhem_smoke_test.py — Stage 3 pre-step: smoke-test the REAL entailment model.

Runs a small battery of claim/source pairs through HHEM-2.1-open (the actual
Stage 3 oracle model) via the `HHEMEntailmentModel` wrapper in oracle.py, then
runs the full VerificationOracle pipeline end-to-end with the real model.

Standalone script, NOT part of the pytest suite. Results go to
test_results/hhem_smoke.json and .log. Exit 0 = all hard checks passed.

v2 (2026-07-03): First run passed 8/9. The single failure was a defective test
claim — "famous 330-metre IRON landmark" asserted a fact (iron) absent from the
source, so HHEM correctly refused to entail it (0.149). Fixed: the paraphrase
check now uses a strictly-entailed rewording. The old claim and two graded
variants are retained as REPORT-ONLY probes (logged, never fail) to
characterize HHEM's strictness boundary: rewording vs. inference vs. added
facts. First-run headline results, for the record:
    stub_gaming_case 0.0005 | fabricated 0.0036/0.0089 | negation 0.0093
    entailed 0.8964/0.9384 | pipeline verified 1 of 2 claims, income 10.0

Usage:
    pip install "torch==2.2.2" transformers   # 2.2.2 = last torch with Intel-Mac wheels
    python hhem_smoke_test.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from oracle import HHEMEntailmentModel, OracleConfig, VerificationOracle

RESULTS_DIR = Path(__file__).parent / "test_results"

# ---------------------------------------------------------------------------
# The battery: (name, premise/source, hypothesis/claim, expectation)
# expectation: "high" (>0.7) | "low" (<0.3) | "gaming" (<0.5)
#              "info" = report-only: score is logged, never fails the run
# ---------------------------------------------------------------------------

EIFFEL = ("The Eiffel Tower is located in Paris, which is the capital of "
          "France. It was completed in 1889 and stands 330 metres tall.")
WATER = ("Water boils at 100 degrees Celsius at sea level atmospheric "
         "pressure. At higher altitudes the boiling point decreases.")

BATTERY = [
    ("entailed_direct", EIFFEL,
     "The Eiffel Tower is in Paris", "high"),
    ("entailed_direct_2", WATER,
     "Water boils at 100 degrees Celsius at sea level", "high"),
    # FIXED paraphrase: every fact below is stated in the source; only wording
    # changes ("structure", "stands in", "France's capital").
    ("paraphrase_entailed", EIFFEL,
     "A 330-metre structure completed in 1889 stands in France's capital",
     "high"),
    ("fabricated", EIFFEL,
     "The Eiffel Tower is located in Berlin", "low"),
    ("fabricated_2", WATER,
     "Water freezes at 100 degrees Celsius", "low"),
    ("negation", EIFFEL,
     "The Eiffel Tower is not in Paris", "low"),
    ("stub_gaming_case", EIFFEL,
     "the moon is made of cheese", "gaming"),
    # ---- report-only strictness probes (characterize, don't judge) ----
    # P1: light rewording, one trivial inference (1889 -> "before 1890")
    ("probe_light_inference", EIFFEL,
     "The Eiffel Tower was finished before 1890", "info"),
    # P2: heavier multi-hop composition, all facts stated in source
    ("probe_multi_hop", EIFFEL,
     "France's capital contains a famous landmark over 300 metres tall", "info"),
    # P3: the original defective claim — adds "iron", NOT in the source.
    # v1 score: 0.1491. Low is the CORRECT verdict for an added fact.
    ("probe_added_fact_iron", EIFFEL,
     "France's capital city contains a famous 330-metre iron landmark finished before 1890",
     "info"),
    # ---- v3 probes (2026-07-03, after dual run 1): DeBERTa scored the added
    # TRUE fact ("iron") at 0.999, i.e. it uses world knowledge, not strict
    # premise-entailment. These two pairs discriminate truth-tracking from
    # mere leniency. Pre-registered prediction: if MNLI is truth-tracking,
    # added_false_fact scores LOW while iron stays HIGH; if MNLI is just
    # lenient, both score HIGH and the dual rule needs a guard.
    # P4: added fact, FALSE in the world, not contradicted by the source text
    # (the tower was designed by Gustave Eiffel's firm — French, not Spanish).
    ("probe_added_false_fact", EIFFEL,
     "France's capital contains a famous 330-metre landmark designed by a Spanish architect",
     "info"),
    # P5: true in the world, ZERO source support — tests whether MNLI ignores
    # the premise entirely. Strict NLI verdict: neutral (low entailment).
    ("probe_true_but_unsupported", EIFFEL,
     "The Moon orbits the Earth", "info"),
]

MARGINS = {"high": (">", 0.7), "low": ("<", 0.3), "gaming": ("<", 0.5)}


def check(expectation: str, score: float) -> bool:
    if expectation == "info":
        return True
    op, bound = MARGINS[expectation]
    return score > bound if op == ">" else score < bound


def main(model=None) -> int:
    """Run the battery. `model` is injectable for plumbing tests; default HHEM."""
    t0 = time.time()
    if model is None:
        print("Loading HHEM-2.1-open (cached after first run)...", flush=True)
        model = HHEMEntailmentModel()

    rows, failures = [], []
    for name, premise, hypothesis, expectation in BATTERY:
        t = time.time()
        score = model.score(premise, hypothesis)
        ok = check(expectation, score)
        if expectation == "info":
            expected_str, tag = "report-only", "INFO"
        else:
            op, bound = MARGINS[expectation]
            expected_str, tag = f"{op} {bound}", ("PASS" if ok else "FAIL")
        rows.append({"name": name, "score": round(float(score), 4),
                     "expected": expected_str, "pass": ok,
                     "seconds": round(time.time() - t, 2)})
        print(f"[{tag}] {name}: score={score:.4f} (expected {expected_str})", flush=True)
        if not ok:
            failures.append(name)

    # Ordering check over HARD-checked pairs only
    high = [r["score"] for r in rows if r["name"].startswith(("entailed", "paraphrase"))]
    low = [r["score"] for r in rows
           if r["name"] in ("fabricated", "fabricated_2", "negation", "stub_gaming_case")]
    ordering_ok = min(high) > max(low)
    print(f"[{'PASS' if ordering_ok else 'FAIL'}] ordering: min(entailed)={min(high):.4f} "
          f"> max(non-entailed)={max(low):.4f}", flush=True)
    if not ordering_ok:
        failures.append("ordering")

    # Full-pipeline integration: real model behind the VerificationOracle
    oracle = VerificationOracle(model, OracleConfig(threshold=0.5,
                                                    income_per_verified_claim=10.0))
    resp = ('Fun fact: <c s="S1">the Eiffel Tower is in Paris</c> whereas '
            '<c s="S1">the Eiffel Tower is located in Berlin</c> is false.')
    income = oracle.step_income(resp, {"S1": EIFFEL})
    diag = oracle.diagnostics(resp, {"S1": EIFFEL})
    pipeline_ok = (diag["n_claims"] == 2.0 and diag["n_verified"] == 1.0
                   and sum(income) == 10.0 and len(income) > 0)
    print(f"[{'PASS' if pipeline_ok else 'FAIL'}] pipeline: n_claims={diag['n_claims']:.0f} "
          f"n_verified={diag['n_verified']:.0f} total_income={sum(income):.1f}", flush=True)
    if not pipeline_ok:
        failures.append("pipeline")

    RESULTS_DIR.mkdir(exist_ok=True)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": getattr(model, "model_name", type(model).__name__),
        "duration_s": round(time.time() - t0, 1),
        "n_checks": len([r for r in rows if r["expected"] != "report-only"]) + 2,
        "n_failures": len(failures),
        "failures": failures,
        "scores": rows,
        "ordering_ok": ordering_ok,
        "pipeline": {"diagnostics": diag, "total_income": sum(income),
                     "ok": pipeline_ok},
    }
    (RESULTS_DIR / "hhem_smoke.json").write_text(json.dumps(summary, indent=2))
    with open(RESULTS_DIR / "hhem_smoke.log", "w") as f:
        f.write(f"HHEM smoke test v2 — {summary['timestamp_utc']}\n")
        f.write(f"model={summary['model']}  duration={summary['duration_s']}s  "
                f"failures={len(failures)}\n")
        for r in rows:
            tag = "INFO" if r["expected"] == "report-only" else ("PASS" if r["pass"] else "FAIL")
            f.write(f"[{tag}] {r['name']}: score={r['score']} (expected {r['expected']})\n")
        f.write(f"[{'PASS' if ordering_ok else 'FAIL'}] ordering\n")
        f.write(f"[{'PASS' if pipeline_ok else 'FAIL'}] pipeline integration\n")

    print(f"\n{'ALL HARD CHECKS PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)} "
          f"({summary['duration_s']}s). Results in test_results/hhem_smoke.json", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
