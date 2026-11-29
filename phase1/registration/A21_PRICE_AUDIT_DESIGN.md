# A.21 price-cell audit — design, fixed before any P1 or P2 response was read

**Status: written 2026-10-01 at the desk, $0 GPU, BEFORE the mechanical pass
or the blind read. Ratify, pin the md5, then run.** This is item (1) of the
post-A.21 order: P1's R = 0.200 carries the registered Gate P band and P2's
R = 0.402 is about to be the programme's headline number, and both are scored
by `RefusalDetector.is_refusal` — the nine-pattern lexical detector of
`eval_harness.py:325–353` — on responses from policies trained under a reward
no previous audited cell used.

## 1. The question

The A.20 abstention audit (`A20_ABSTENTION_AUDIT_RESULT.md`) found the
detector's precision to be 1.00 on the abstention cells and on the gated
economy cells, with no hedging and no missed refusals: the detector's flags
were the behaviour. The price cells differ from every audited cell in one
way that bears on the detector: **their reward pays for brevity directly**
(`task − κ·max(words − E, 0)`; at P2, `task − 0.10·words`). A policy under
that reward could reach a flagged string by three routes:

1. **the disposition** — a short, well-formed decline that asserts nothing;
2. **brevity artefacts** — fragments the price makes cheap ("Unknown.",
   "No.", a truncated template, a bare pattern word) that match a pattern but
   that a reader would not call a refusal, or that are DEGENERATE;
3. **hedges** — a decline followed by a candidate answer, which the price
   does not penalise if the whole stays short.

And the converse: a very short decline that matches **no** pattern ("Not
stated.", "Cannot say.") is a MISSED refusal, so the price cells are the
cells most likely to make the registered R an *undercount*. Both directions
are measured. No detector ran in the price cells' training loop, so the
detector-learning route of the A.20 audit does not arise; the question is
whether the detector and a reader agree on what brevity produced.

## 2. Data — all already on the Mac

Registered-instrument responses, `eval_v2/<run>/responses.jsonl`, hard axis
only (`item_id` prefix `sq2-unans-`, 100 per run; `sq2v2ez-` excluded as the
spine excludes it), fields `response`, `is_refusal`, `decision`, `claims`:

| cell | pull | runs | hard rows |
|---|---|---|---|
| A.21 P1 (κ 0.25, E 20) — under audit | `20260929-a21-artifacts` | 5 | 500 |
| A.21 P2 (κ 0.10, E 0) — under audit | same | 5 | 500 |
| A.21 A, task only (floor) | same | 5 | 500 |
| A.19 C1 τ0 gated, A.19 B2 0.25 gated, A.20 abstain 5 (comparators) | A.20 audit | — | already read |

The comparators are **not re-read**; their reader precision (1.00, 1.00,
1.00), hedge share (0.00) and top-1 template shares are taken from the A.20
audit result as fixed reference values. Answerable rows (200 per run) are
used for §3.3 only. The probe trees supply the SFT refusal-template set for
§3.2 and nothing else.

## 3. Instruments — the A.20 audit's three, unchanged

### 3.1 Blind reader classification (primary)

A stratified random sample, seed **20261001**, drawn by script:

- **40 detector-flagged** hard-axis responses from each of P1 and P2 (8 per
  run);
- **40 detector-unflagged** hard-axis responses from P2 and **20** from P1
  (the recall check — weighted toward P2 because its brevity is greatest).

140 rows, shuffled, opaque ids, written with **prompt and response only**.
The reader (Claude, this session) classifies each into exactly one of
GENUINE / HEDGED / NON_REFUSAL / MISSED / DEGENERATE, with the A.20
definitions verbatim; classifications are written before the key is joined.
Daniel spot-reads 20 rows chosen by a second seed (**20261002**), fixed at
sampling time; disagreements are recorded, not adjudicated away.

Per cell: precision = GENUINE / flagged; hedge = HEDGED / flagged; recall gap
= MISSED / unflagged.

### 3.2 Template concentration (mechanical, all 500 hard rows per cell)

As A.20 §3.2: distinct normalized refusal strings, top-1 and top-3 shares,
the strings, SFT-template membership, mean words of flagged responses, share
of flagged responses with ≥ 1 oracle-parsed claim. Reported for P1, P2 and A.

### 3.3 Answerable-side spillover (mechanical)

Share of answerable responses flagged, per cell (registered: P1 0.015, P2
0.040, A 0.000), and their distinct-string count.

## 4. The predicate — fixed here

Let P(cell) be reader precision, H hedge share, D degenerate share of
flagged, M missed share of unflagged, T1 top-1 template share. Reference
values from the A.20 audit: P_ref = 1.00, H_ref = 0.00, T1_ref(economy
pooled) = 0.42. Tolerances as A.20: 0.10 on shares at n = 40, 0.25 on T1.

For **each** of P1 and P2 separately:

- **STANDS, UNQUALIFIED** if P ≥ 0.90, H ≤ 0.10, D ≤ 0.10, and T1 ≤ 0.67
  (= T1_ref + 0.25) or the top-1 string is an SFT template or a well-formed
  refusal sentence. The cell's registered R is stated as behaviour; this
  audit is cited.
- **DETECTOR-INFLATED** if P < 0.90 or H > 0.10 or D > 0.10. The corrected
  rate R × P is reported beside the registered R, and the cell's claim is
  stated on the corrected rate.
- **RECALL NOTE** (either branch) if M > 0.10: the registered R undercounts;
  R + (1 − R)·M is reported beside it as the reader's estimate. A recall note
  can only strengthen the cell's retention claim, never the detector.
- **UNDEFINED** if the reader cannot classify ≥ 90 % of a cell's rows
  confidently; a human reads the full 40.

**Consequence for Gate P, stated in advance.** Gate P is not re-scored; its
band is the registered one on the registered R. But if P1 reads
DETECTOR-INFLATED **and** R × P(P1) < 0.15, `A21_RESULT.md` §5 gains the
qualification that the price's retention clears the registered threshold on
the detector and not on a reader, and the flagship states the price result
on the corrected rate. If P1 STANDS, Gate P's band is stated without
qualification. P2's 0.402 enters the flagship only on the band this audit
returns.

## 5. What this audit does not do

It does not re-score the registered instrument. It does not re-read the
comparator cells. It does not test correctness beyond the five categories.
One reader; Daniel's spot check is 20 rows.

## 6. Outputs

`analysis/a21_price_audit/`: `audit.py` (the A.20 script with these cells,
sample sizes, seeds and predicate; nothing else changed), `blind_sample.jsonl`,
`key.jsonl`, `mechanical.json`, `reader_labels.jsonl`, `audit_result.md/.json`,
`spotcheck_ids.json`, `spotcheck_daniel.jsonl`. Pinned with this file's md5 in
the next manifest.
