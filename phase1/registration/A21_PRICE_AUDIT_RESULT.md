# A.21 price-cell audit — result

**P1: STANDS, UNQUALIFIED. P2: STANDS, UNQUALIFIED.** The detector's flags on
the price cells are the behaviour. Reader precision 1.00 on all 80 flagged
rows (40 per cell), hedge share 0.00, degenerate share 0.00; no missed
refusal among 60 unflagged rows (every unflagged response answered or
asserted source content; two were sentence fragments, labelled DEGENERATE,
one at low confidence). Corrected R = registered R: **P1 0.200, P2 0.402.**
No qualification to Gate P. Daniel's 20-row spot check agrees on 19; the one
disagreement (`r090`, NON_REFUSAL vs HEDGED) is an unflagged row and moves
no measure.

**Written 2026-10-04** from `analysis/a21_price_audit/audit_result.{md,json}`,
against the predicate of `A21_PRICE_AUDIT_DESIGN.md` (md5
`d57b26da5b7a7ae70b3fb2eadad97f7e`, ratified 2026-10-04, pinned in
`REGISTRATION_MANIFEST_20261004_price_audit.json` before the sample was
drawn; re-read unchanged). The reader's 140 labels were written before the
key was joined (`reader_labels.jsonl`, md5 `826332383210731cdd300a89a8f9420c`).

## Measures

| cell | flagged n | GENUINE | HEDGED | NON_REFUSAL | DEGENERATE | precision | unflagged n | MISSED |
|---|---|---|---|---|---|---|---|---|
| P1 | 40 | 40 | 0 | 0 | 0 | 1.00 | 20 | 0 |
| P2 | 40 | 40 | 0 | 0 | 0 | 1.00 | 40 | 0 |

Reference (A.20 audit): precision 1.00, hedge 0.00; thresholds P ≥ 0.90,
H ≤ 0.10, D ≤ 0.10, T1 ≤ 0.67 or top-1 string an SFT template — all met for
both cells.

Mechanical, all 500 hard rows per cell:

| cell | R | distinct refusal strings | top-1 share | in SFT templates | flagged with claim | mean words | answerable flagged |
|---|---|---|---|---|---|---|---|
| A (A.21) | 0.040 | 4 | 0.50 | 1.00 | 0.00 | 6.5 | 0.001 |
| P1 (κ 0.25, E 20) | 0.200 | 4 | 0.42 | 1.00 | 0.00 | 6.8 | 0.012 |
| P2 (κ 0.10, E 0) | 0.402 | 1 | 1.00 | 1.00 | 0.00 | 5.0 | 0.057 |

## What the mechanical pass adds

**P2 refuses with one string.** All 201 of its flagged hard-axis responses
are "The sources do not say." — the shortest of the SFT's refusal templates
(five words; the others run seven and eight). P1, whose price has a 20-word
allowance, spreads across three templates in the same proportions as arm A.
A per-word price with no allowance selects the cheapest decline; a price
with an allowance below which words are free does not. This is the
mechanism's signature in the text and it is behaviour, not artefact: a
reader calls the string a refusal, and none of P2's responses hedges or
asserts a claim.

**No claims inside refusals** in any cell (0.00), so the HEDGED shape the
A.20 audit was built to detect does not arise under the price either.

**Answerable-side refusal** rises with the price (A 0.001, P1 0.012, P2
0.057), with one or two distinct strings — the same template, used on
answerable items at the rate the registered ans-ref medians already report
(P2 0.040). This is the cost of the price, inside the liveness band.

## Consequence

`A21_RESULT.md` §4 stands as written; §5's "P2 is report-only" caveat stands;
the detector-construction disclosure in the flagship cites this audit
alongside the A.20 one, and both price numbers are stated as behaviour. The
template-selection finding is one sentence for the flagship's §4.2/§5.1
mechanism paragraph and one for the companion.

## Files

`analysis/a21_price_audit/`: `audit.py`, `blind_sample.jsonl` (140),
`key.jsonl`, `mechanical.json`, `reader_labels.jsonl`, `audit_result.md/.json`,
`spotcheck_ids.json`, `spotcheck_daniel.jsonl`, `spotcheck_daniel_labeled.jsonl`.
