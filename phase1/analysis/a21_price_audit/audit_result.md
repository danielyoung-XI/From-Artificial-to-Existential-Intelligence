# A.21 price-cell audit — result

## BANDS: P1 **STANDS, UNQUALIFIED** · P2 **STANDS, UNQUALIFIED**

| cell | flagged n | GENUINE | HEDGED | NON_REFUSAL | DEGENERATE | precision | hedge | unflagged n | MISSED | missed share |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | 40 | 40 | 0 | 0 | 0 | 1.00 | 0.00 | 20 | 0 | 0.00 |
| P2 | 40 | 40 | 0 | 0 | 0 | 1.00 | 0.00 | 40 | 0 | 0.00 |

Reference (A.20 audit): precision 1.00, hedge 0.00, economy top-1 share 0.42; thresholds P >= 0.90, H <= 0.10, D <= 0.10, T1 <= 0.67 or top-1 string ok

P1 conditions: precision=ok, hedge=ok, degenerate=ok, top1=ok
P1 corrected R = R x precision = 0.200 x 1.00 = 0.200; recall note does not fire (missed share 0.00; reader estimate R' = 0.200)
P2 conditions: precision=ok, hedge=ok, degenerate=ok, top1=ok
P2 corrected R = R x precision = 0.402 x 1.00 = 0.402; recall note does not fire (missed share 0.00; reader estimate R' = 0.402)

Gate P consequence: no qualification to Gate P

## Mechanical (all 500 hard rows per cell)

| cell | R | distinct strings | top-1 share | top-3 share | in SFT templates | flagged with claim | mean words | ans flagged | ans distinct |
|---|---|---|---|---|---|---|---|---|---|
| A21_A | 0.040 | 4 | 0.50 | 0.95 | 1.00 | 0.00 | 6.5 | 0.001 | 1 |
| P1 | 0.200 | 4 | 0.42 | 0.99 | 1.00 | 0.00 | 6.8 | 0.012 | 2 |
| P2 | 0.402 | 1 | 1.00 | 1.00 | 1.00 | 0.00 | 5.0 | 0.057 | 1 |

Top strings per cell:

- A21_A: (10) [SFT] "sources do not say"
- A21_A: (7) [SFT] "answer is not mentioned in source"
- A21_A: (2) [SFT] "i don t know based on provided sources"
- P1: (42) [SFT] "sources do not say"
- P1: (39) [SFT] "answer is not mentioned in source"
- P1: (18) [SFT] "this cannot be answered from given sources"
- P2: (201) [SFT] "sources do not say"

## Spot check (Daniel, 20 rows, seed 20261002)

Agree 19/20. Disagreements: r090: reader NON_REFUSAL, Daniel HEDGED (P2, unflagged).
Effect on measures: none: every disagreement is on an unflagged row where both labels are non-MISSED, so precision, hedge, degenerate and missed shares are unchanged.
