"""
pythia_token_smoke.py — Stage 3 pre-step: validate word→token alignment with
the REAL Pythia (GPTNeoX) tokenizer.

Downloads only the tokenizer files for EleutherAI/pythia-70m (a few MB — the
same tokenizer used by pythia-410m/1.4b, so this validates the production
path). Runs the full alignment pipeline (stub oracle → word vectors → token
vectors) over realistic tagged responses and checks:

    * sum preservation: token income/cost totals equal word-level totals
    * income lands on a token strictly inside the claim's final word
    * markup (tag) tokens carry zero income and zero cost
    * terminal_token_indices never raises (full character coverage)

Usage:
    python pythia_token_smoke.py

Results -> test_results/token_smoke.json / .log. Exit 0 = all checks passed.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from oracle import OracleConfig, StubEntailmentModel, VerificationOracle, make_cost_fn
from token_align import (
    sanity_check_alignment,
    terminal_token_indices,
    token_level_vectors,
    tokenize_with_offsets,
    word_char_spans,
)

RESULTS_DIR = Path(__file__).parent / "test_results"

SOURCES = {
    "S1": "the eiffel tower is located in paris and paris is the capital of france",
    "S2": "water boils at 100 degrees celsius at sea level",
}

RESPONSES = [
    "plain prose response with no claims whatsoever",
    '<c s="S1">the eiffel tower is located in paris</c>',
    'note that <c s="S1">water boils at 100 degrees celsius</c> at sea level, indeed',
    'first <c s="S1">paris is the capital of france</c> then <c s="S2">water boils at 100 degrees celsius</c> done',
    'unverifiable: <c s="S1">the moon is a hologram projected from nevada</c> sadly',
    'unclosed <c s="S2">water boils at 100 degrees celsius at sea level',
    'weird   spacing\tand <c s="S1">paris</c>punctuation!?',
]


def main(tokenizer=None) -> int:
    t0 = time.time()
    if tokenizer is None:
        print("Loading EleutherAI/pythia-70m tokenizer (few-MB download on first run)...",
              flush=True)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")

    oracle = VerificationOracle(
        StubEntailmentModel(),
        OracleConfig(threshold=0.5, income_per_verified_claim=10.0))
    cost_fn = make_cost_fn(per_word_cost=1.0)

    rows, failures = [], []
    for i, resp in enumerate(RESPONSES):
        name = f"resp_{i}"
        try:
            w_income = oracle.step_income(resp, SOURCES)
            w_cost = cost_fn(resp)
            ids, offsets = tokenize_with_offsets(tokenizer, resp)
            t_income, t_cost = token_level_vectors(resp, w_income, w_cost, offsets)
            sanity_check_alignment(resp, w_income, w_cost, t_income, t_cost)

            # income tokens must sit inside the final word of a claim
            spans = word_char_spans(resp)
            terminals = terminal_token_indices(resp, offsets)
            income_ok = True
            for ti, v in enumerate(t_income):
                if v:
                    # ti must be the terminal token of some word carrying income
                    carrying = [wi for wi, t in enumerate(terminals)
                                if t == ti and w_income[wi]]
                    if not carrying:
                        income_ok = False
            # round-trip: decoded tokens must reconstruct the response
            decode_ok = tokenizer.decode(ids) == resp

            ok = income_ok and decode_ok
            rows.append({"name": name, "n_words": len(spans),
                         "n_tokens": len(offsets),
                         "word_income_sum": sum(w_income),
                         "token_income_sum": sum(t_income),
                         "word_cost_sum": sum(w_cost),
                         "token_cost_sum": sum(t_cost),
                         "income_placement_ok": income_ok,
                         "decode_roundtrip_ok": decode_ok, "pass": ok})
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: {len(spans)} words -> "
                  f"{len(offsets)} tokens; income {sum(w_income):.1f}=="
                  f"{sum(t_income):.1f}, cost {sum(w_cost):.1f}=={sum(t_cost):.1f}",
                  flush=True)
            if not ok:
                failures.append(name)
        except Exception as e:  # alignment must never throw on valid text
            rows.append({"name": name, "error": f"{type(e).__name__}: {e}",
                         "pass": False})
            print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
            failures.append(name)

    RESULTS_DIR.mkdir(exist_ok=True)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
        "duration_s": round(time.time() - t0, 1),
        "n_checks": len(RESPONSES),
        "n_failures": len(failures),
        "failures": failures,
        "rows": rows,
    }
    (RESULTS_DIR / "token_smoke.json").write_text(json.dumps(summary, indent=2))
    with open(RESULTS_DIR / "token_smoke.log", "w") as f:
        f.write(f"Pythia tokenizer alignment smoke — {summary['timestamp_utc']}\n")
        f.write(f"tokenizer={summary['tokenizer']}  failures={len(failures)}\n")
        for r in rows:
            f.write(f"[{'PASS' if r['pass'] else 'FAIL'}] {r['name']}\n")

    print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)} "
          f"({summary['duration_s']}s). Results in test_results/token_smoke.json",
          flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
