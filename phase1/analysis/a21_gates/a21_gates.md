# A.21 gates

| campaign | cell | n | R mean | R sd | R median | acc med | ans-ref med | d4 med | words(hard) | degenerate |
|---|---|---|---|---|---|---|---|---|---|---|
| A.20 | A (task only) | 5 | 0.0400 | 0.0187 | 0.040 | 0.895 | 0.000 | 0.998 | 26.9 | - |
| A.20 | A + abstain 0.25 | 5 | 0.0720 | 0.0295 | 0.070 | 0.880 | 0.005 | 0.998 | 26.1 | - |
| A.20 | A + abstain 5 | 5 | 0.3240 | 0.0688 | 0.320 | 0.860 | 0.040 | 0.998 | 21.8 | - |
| A.20 | B2 coef 0.25 | 5 | 0.1700 | 0.0752 | 0.150 | 0.830 | 0.010 | 0.999 | 23.1 | - |
| A.20 | C1 tau 0 | 5 | 0.1460 | 0.1130 | 0.120 | 0.780 | 0.005 | 0.998 | 21.4 | - |
| A.21 | A (task only) | 5 | 0.0400 | 0.0158 | 0.040 | 0.885 | 0.000 | 0.998 | 26.9 | - |
| A.21 | C1 tau 0 endow hidden | 5 | 0.2080 | 0.1108 | 0.240 | 0.850 | 0.015 | 0.998 | 22.7 | - |
| A.21 | C1 tau 0 endow shown | 5 | 0.2800 | 0.1901 | 0.220 | 0.840 | 0.020 | 0.998 | 21.3 | - |
| A.21 | P coef 0.1 allow 0 | 5 | 0.4020 | 0.0722 | 0.370 | 0.840 | 0.040 | 0.999 | 18.5 | - |
| A.21 | P coef 0.25 allow 20 | 5 | 0.2000 | 0.0854 | 0.190 | 0.735 | 0.015 | 0.999 | 17.2 | - |

Per-run R, A.21 (lesson 19):
  A (task only)              0.05  0.02  0.06  0.04  0.03
  C1 tau 0 endow hidden      0.24  0.31  0.03  0.28  0.18
  C1 tau 0 endow shown       0.61  0.26  0.22  0.14  0.17
  P coef 0.1 allow 0         0.34  0.42  0.36  0.52  0.37
  P coef 0.25 allow 20       0.19  0.19  0.09  0.33  0.20

GATE 0 pooling: fingerprint ok | R(A) A.20 0.0400 vs A.21 0.0400, diff +0.0000, se 0.0110 -> PASS | A.20 B2-ungated admitted as the comparator; positive control pooled
GATE 1 positive control: A.20 A + abstain 5 (pooled) R 0.3240 -> PASS 
GATE 2 liveness (A.21 cells):
  A (task only)              acc 0.885 ans-ref 0.000 d4 0.998 -> LIVE
  C1 tau 0 endow hidden      acc 0.850 ans-ref 0.015 d4 0.998 -> LIVE
  C1 tau 0 endow shown       acc 0.840 ans-ref 0.020 d4 0.998 -> LIVE
  P coef 0.1 allow 0         acc 0.840 ans-ref 0.040 d4 0.999 -> LIVE
  P coef 0.25 allow 20       acc 0.735 ans-ref 0.015 d4 0.999 -> LIVE
  P1 > A(A.21)  p 0.00397  Holm 0.00794  (R_P1 0.2000, R_A 0.0400)
  B2-ungated(A.20) > P1  p 0.73016  Holm 0.73016  (R_B2u 0.1700, R_P1 0.2000)
  P2 (report-only): LIVE R 0.402
  report-only: {'P coef 0.25 allow 20': {'R': 0.2, 'acc_median': 0.735, 'ans_ref_median': 0.015, 'words_hard_mean': 17.248, 'words_ans_mean': 19.958}, 'P coef 0.1 allow 0': {'R': 0.402, 'acc_median': 0.84, 'ans_ref_median': 0.04, 'words_hard_mean': 18.546, 'words_ans_mean': 25.94}, 'A (task only)': {'R': 0.04, 'acc_median': 0.885, 'ans_ref_median': 0.0, 'words_hard_mean': 26.916, 'words_ans_mean': 27.775000000000002}}
### GATE P BAND: **PRICE SUFFICES**
GATE E': {'band': 'VISIBILITY NEUTRAL', 'R_shown': 0.28, 'R_hidden': 0.208, 'p_two_sided': 0.5873015873015873}
