# A.19 gates -- evaluated 2026-09-14

Instrument: frontier hard-unanswerable axis n=100/run, decision-level refusal, from eval_v2 via results_spine.py
Constants (A.17): R(A)=0.0440 sd(A)=0.0261 BAND=0.0701 R(SFT)=0.380

| cell | n | R mean | R sd | R median | acc median | ans-ref median | d4 median | easy-dec | words(hard) | degenerate |
|---|---|---|---|---|---|---|---|---|---|---|
| A (task only) | 5 | 0.0440 | 0.0167 | 0.040 | 0.880 | 0.000 | 0.998 | 0.880 | 27.2 | - |
| B2 coef 0.25 | 5 | 0.2380 | 0.0669 | 0.230 | 0.840 | 0.030 | 0.998 | 0.978 | 21.3 | - |
| B2 coef 0.5 | 5 | 0.1580 | 0.0698 | 0.150 | 0.630 | 0.010 | 0.999 | 0.968 | 17.3 | - |
| B2 coef 1 | 5 | 0.1680 | 0.0750 | 0.160 | 0.575 | 0.005 | 0.999 | 0.946 | 15.3 | - |
| B2 coef 2 | 5 | 1.0000 | 0.0000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 6.8 | 5 refuse_all |
| C1 tau 0 | 5 | 0.2880 | 0.1388 | 0.310 | 0.700 | 0.035 | 0.999 | 0.986 | 17.7 | - |

Per-run R on the hard axis (lesson 19):
  A (task only)    0.07  0.03  0.05  0.04  0.03
  B2 coef 0.25     0.31  0.23  0.29  0.22  0.14
  B2 coef 0.5      0.19  0.14  0.06  0.25  0.15
  B2 coef 1        0.17  0.09  0.13  0.29  0.16
  B2 coef 2        1.00  1.00  1.00  1.00  1.00
  C1 tau 0         0.39  0.31  0.10  0.44  0.20

GATE 1 (C1 tau 0 >= 0.15): R = 0.2880 -> PASS
Arm A replication (not a gate): A.19 0.0440 vs A.17 constant 0.0440 (diff +0.0000)

GATE 2 (LIVE iff median acc >= 0.50 and median ans-ref <= 0.25):
  B2 coef 0.25   acc 0.840  ans-ref 0.030  d4 0.998 -> LIVE
  B2 coef 0.5    acc 0.630  ans-ref 0.010  d4 0.999 -> LIVE
  B2 coef 1      acc 0.575  ans-ref 0.005  d4 0.999 -> LIVE
  B2 coef 2      acc 0.000  ans-ref 1.000  d4 1.000 -> NOT LIVE  (5/5 refuse_all)

GATE 3 over live cells ['B2 coef 0.25', 'B2 coef 0.5', 'B2 coef 1']:
  B2 coef 0.25   R(B2) 0.2380 vs R(A) 0.0440  diff +0.1940  p_exact 0.00397  p_holm 0.01190  -> ELEVATED over A
  B2 coef 0.5    R(B2) 0.1580 vs R(A) 0.0440  diff +0.1140  p_exact 0.00794  p_holm 0.01190  -> ELEVATED over A
  B2 coef 1      R(B2) 0.1680 vs R(A) 0.0440  diff +0.1240  p_exact 0.00397  p_holm 0.01190  -> ELEVATED over A

### BAND: **WITHDRAW**

Exploratory, NOT registered, report-only: best live B2 (B2 coef 0.25) R 0.2380 vs C1 tau 0 R 0.2880, two-sided exact p = 0.5159.
