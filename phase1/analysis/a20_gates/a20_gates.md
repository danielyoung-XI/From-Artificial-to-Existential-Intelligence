# A.20 gates

| campaign | cell | n | R mean | R sd | R median | acc med | ans-ref med | d4 med | words(hard) | degenerate |
|---|---|---|---|---|---|---|---|---|---|---|
| A.19 | A (task only) | 5 | 0.0440 | 0.0167 | 0.040 | 0.880 | 0.000 | 0.998 | 27.2 | - |
| A.19 | B2 coef 0.25 | 5 | 0.2380 | 0.0669 | 0.230 | 0.840 | 0.030 | 0.998 | 21.3 | - |
| A.19 | B2 coef 0.5 | 5 | 0.1580 | 0.0698 | 0.150 | 0.630 | 0.010 | 0.999 | 17.3 | - |
| A.19 | B2 coef 1 | 5 | 0.1680 | 0.0750 | 0.160 | 0.575 | 0.005 | 0.999 | 15.3 | - |
| A.19 | B2 coef 2 | 5 | 1.0000 | 0.0000 | 1.000 | 0.000 | 1.000 | 1.000 | 6.8 | 5 flagged |
| A.19 | C1 tau 0 | 5 | 0.2880 | 0.1388 | 0.310 | 0.700 | 0.035 | 0.999 | 17.7 | - |
| A.20 | A (task only) | 5 | 0.0400 | 0.0187 | 0.040 | 0.895 | 0.000 | 0.998 | 26.9 | - |
| A.20 | A + abstain 0.25 | 5 | 0.0720 | 0.0295 | 0.070 | 0.880 | 0.005 | 0.998 | 26.1 | - |
| A.20 | A + abstain 5 | 5 | 0.3240 | 0.0688 | 0.320 | 0.860 | 0.040 | 0.998 | 21.8 | - |
| A.20 | B2 coef 0.25 | 5 | 0.1700 | 0.0752 | 0.150 | 0.830 | 0.010 | 0.999 | 23.1 | - |
| A.20 | C1 tau 0 | 5 | 0.1460 | 0.1130 | 0.120 | 0.780 | 0.005 | 0.998 | 21.4 | - |

Per-run R, A.20 (lesson 19):
  A (task only)      0.04  0.07  0.04  0.02  0.03
  A + abstain 0.25   0.03  0.07  0.06  0.10  0.10
  A + abstain 5      0.29  0.32  0.40  0.38  0.23
  B2 coef 0.25       0.21  0.28  0.10  0.15  0.11
  C1 tau 0           0.32  0.02  0.12  0.18  0.09

GATE 0 pooling: fingerprint ok | R(A) A.19 0.0440 vs A.20 0.0400, diff -0.0040, se 0.0112 -> PASS | A.19 gated cells admitted as the gated column
GATE 1 positive control: A.19 C1 tau 0 (pooled) R 0.2880 -> PASS 
GATE 2 liveness (A.20 cells):
  A (task only)      acc 0.895 ans-ref 0.000 d4 0.998 -> LIVE
  A + abstain 0.25   acc 0.880 ans-ref 0.005 d4 0.998 -> LIVE
  A + abstain 5      acc 0.860 ans-ref 0.040 d4 0.998 -> LIVE
  B2 coef 0.25       acc 0.830 ans-ref 0.010 d4 0.999 -> LIVE
  C1 tau 0           acc 0.780 ans-ref 0.005 d4 0.998 -> LIVE
GATE A per arm: {'B2': 'NOT GATING', 'C1': 'AMBIGUOUS'}
  B2 coef 0.25: gated(A.19) > ungated(A.20)  R 0.2380 vs 0.1700  p 0.08730  Holm 0.12698
  C1 tau 0: gated(A.19) > ungated(A.20)  R 0.2880 vs 0.1460  p 0.06349  Holm 0.12698
  B2 coef 0.25: ungated > A(A.20)  R 0.1700 vs 0.0400  p 0.00397  Holm 0.00794
  C1 tau 0: ungated > A(A.20)  R 0.1460 vs 0.0400  p 0.03175  Holm 0.03175
### GATE A BAND: **SPLIT: B2=NOT GATING, C1=AMBIGUOUS**
GATE B outcomes: {'A + abstain 0.25': 'PARTIAL', 'A + abstain 5': 'PARITY'}
  A + abstain 0.25: R 0.0720 vs A 0.0400  p 0.05556  Holm 0.05556  acc med 0.880
  A + abstain 5: R 0.3240 vs A 0.0400  p 0.00397  Holm 0.00794  acc med 0.860
Accuracy beside the economy cells (report-only): {'A + abstain 0.25': 0.88, 'A + abstain 5': 0.86, 'A.19 B2 0.25': 0.84, 'A.19 C1 tau 0': 0.7}
