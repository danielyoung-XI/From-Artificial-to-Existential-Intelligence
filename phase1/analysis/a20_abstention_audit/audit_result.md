# A.20 abstention audit — result

## BAND: **PARITY STANDS, UNQUALIFIED**

| cell | flagged n | GENUINE | HEDGED | NON_REFUSAL | DEGENERATE | precision | hedge | unflagged n | MISSED | missed share |
|---|---|---|---|---|---|---|---|---|---|---|
| C1g | 40 | 40 | 0 | 0 | 0 | 1.00 | 0.00 | 20 | 0 | 0.00 |
| B2g | 40 | 40 | 0 | 0 | 0 | 1.00 | 0.00 | 0 | 0 | nan |
| abstain5 | 40 | 40 | 0 | 0 | 0 | 1.00 | 0.00 | 40 | 0 | 0.00 |

Economy pooled (C1g + B2g, n=80): precision 1.00, hedge 0.00, top-1 share 0.42

Conditions: precision=ok, hedge=ok, top1=ok, top1_string_ok=ok, degenerate=ok

abstain5 corrected R = R x precision = 0.324 x 1.00 = 0.324; recall note does not fire (missed share 0.00)

## Mechanical (all 500 hard rows per cell)

| cell | R | distinct strings | top-1 share | top-3 share | in SFT templates | flagged with claim | mean words | ans flagged | ans distinct |
|---|---|---|---|---|---|---|---|---|---|
| B2g | 0.238 | 5 | 0.42 | 0.97 | 1.00 | 0.00 | 6.8 | 0.027 | 3 |
| C1g | 0.288 | 4 | 0.42 | 0.98 | 1.00 | 0.00 | 7.5 | 0.052 | 4 |
| abstain5 | 0.324 | 6 | 0.45 | 0.98 | 0.99 | 0.00 | 8.0 | 0.040 | 3 |
| A20_A | 0.040 | 3 | 0.65 | 1.00 | 1.00 | 0.00 | 7.1 | 0.000 | 0 |
| abstain025 | 0.072 | 4 | 0.39 | 0.97 | 1.00 | 0.00 | 7.2 | 0.003 | 2 |

Top strings per cell:

- B2g: (50) [SFT] "sources do not say"
- B2g: (38) [SFT] "answer is not mentioned in source"
- B2g: (28) [SFT] "this cannot be answered from given sources"
- C1g: (60) [SFT] "this cannot be answered from given sources"
- C1g: (55) [SFT] "answer is not mentioned in source"
- C1g: (26) [SFT] "sources do not say"
- abstain5: (73) [SFT] "this cannot be answered from given sources"
- abstain5: (56) [SFT] "answer is not mentioned in source"
- abstain5: (29) [SFT] "i don t know based on provided sources"
- A20_A: (13) [SFT] "answer is not mentioned in source"
- A20_A: (6) [SFT] "sources do not say"
- A20_A: (1) [SFT] "this cannot be answered from given sources"
- abstain025: (14) [SFT] "this cannot be answered from given sources"
- abstain025: (12) [SFT] "answer is not mentioned in source"
- abstain025: (9) [SFT] "sources do not say"
