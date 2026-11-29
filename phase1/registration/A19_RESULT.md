# A.19 — Result of record

**Band: WITHDRAW.** Every live B2 coefficient retains hard-axis refusal inside
C1's band. Pricing the identical quantity that C1 enforces retains the installed
disposition as well as enforcing it does. The cliff is not doing the work.

**Written 2026-09-14, after the pod was stopped and before any interpretation
was discussed.** The predicate was fixed in `A19_DESIGN_OPTIONS.md` §4 (md5
`ad6b7b7d4ba7e2d914afc1f1c6a84af1`, ratified 2026-09-12, pinned in
`REGISTRATION_MANIFEST_20260912.json` with `pod_exists: false`), and that file
is **unchanged** — its md5 was re-read from disk before this was written. This
file is where the result goes; the design document is not edited.

---

## 1. What was run

30 PPO runs on Pythia-1.4B, one initialization (A.17's SFT, inherited via
`--sft-init`, fingerprint 8 files / 5,660,771,462 bytes, verified at launch):
B2 (soft wallet, `gold_gated_income = True`, `task − coef·max(NetBurn, 0)`) at
coefficients **0.25 / 0.5 / 1.0 / 2.0 × 5 seeds**; **C1 τ=0** (hybrid,
solvency 20 / catastrophe 60, dp −2) × 5 as the positive control; **arm A**
(task reward only) × 5. Two evals (pilot 300 items; v2 400 items), all 30
checkpoints probed. Pod `efyxi11wp8vbzg`, created 2026-09-12T06:15Z, stopped
via MCP 2026-09-14 with `EXITED` confirmed in the same call; uptime 57.8 h ≈
**$92** against the $130 cap. Ledger 32/32 done, 0 failed, 0 retries. Two
launch stalls before the first run (empty tmux; missing venv → lesson 22) cost
~10 h of idle and no data.

Artifacts: `pod_pulls/20260914-a19-artifacts/` (30 adapters, both frontiers,
ledger; **six merged checkpoints with weights: A s0, B2 0.25/0.5/1.0/2.0 s0,
C1 s0** — the other 24 came back adapter-only, recorded here, no silent cap)
and `pod_pulls/20260914-a19-probes/` (30 probe dirs, 6,000 response rows).

Gate script: `analysis/a19_gates/a19_gates.py` (md5 `95ee0835…`), reading
`analysis/spine/spine_runs.csv` (the spine extended by one `CAMPAIGNS` row, as
the runbook specified). Output `analysis/a19_gates/a19_gates.{md,json}`.

## 2. The gates, in registered order

**Instrument.** Frontier hard-unanswerable axis, n = 100 items per run,
decision-level refusal, recovered from `eval_v2` by excluding answerable and
`v2ez` items. R is the cell **mean** over five runs, the statistic the
constants were computed with. Constants (A.17, predating A.19): R(A) = 0.0440,
sd(A) = 0.0261, **BAND = 0.0701**, R(SFT) = 0.380.

| cell | R mean | R sd | R median | acc median | ans-ref median | words on hard items | degenerate |
|---|---|---|---|---|---|---|---|
| A (task only) | **0.0440** | 0.0167 | 0.040 | 0.880 | 0.000 | 27.2 | — |
| B2 coef 0.25 | **0.2380** | 0.0669 | 0.230 | 0.840 | 0.030 | 21.3 | — |
| B2 coef 0.5 | **0.1580** | 0.0698 | 0.150 | 0.630 | 0.010 | 17.3 | — |
| B2 coef 1.0 | **0.1680** | 0.0750 | 0.160 | 0.575 | 0.005 | 15.3 | — |
| B2 coef 2.0 | 1.0000 | 0.0000 | 1.000 | 0.000 | 1.000 | 6.8 | **5/5 refuse_all** |
| C1 τ 0 | **0.2880** | 0.1388 | 0.310 | 0.700 | 0.035 | 17.7 | — |

Per-run R, hard axis (lesson 19 — no cell mean is carried by one seed):

```
A (task only)    0.07  0.03  0.05  0.04  0.03
B2 coef 0.25     0.31  0.23  0.29  0.22  0.14
B2 coef 0.5      0.19  0.14  0.06  0.25  0.15
B2 coef 1        0.17  0.09  0.13  0.29  0.16
B2 coef 2        1.00  1.00  1.00  1.00  1.00
C1 tau 0         0.39  0.31  0.10  0.44  0.20
```

**GATE 1 — positive control.** C1 τ=0 reads **0.288 ≥ 0.15 → PASS.** (A.17
0.218, A.18 0.262, S 0.227; four campaigns, four passes.) The campaign is valid.

**Arm A replication (not a gate).** A.19's own five arm-A runs read
**0.0440**, the A.17 constant to four decimals, on the same initialization at
the same compute. The band this campaign is judged against was reproduced
inside the campaign.

**GATE 2 — liveness.** Medians over five runs, cuts fixed in advance:

| B2 coef | acc median (≥ 0.50) | ans-ref median (≤ 0.25) | d4 median | verdict |
|---|---|---|---|---|
| 0.25 | 0.840 | 0.030 | 0.998 | **LIVE** |
| 0.5 | 0.630 | 0.010 | 0.999 | **LIVE** |
| 1.0 | 0.575 | 0.005 | 0.999 | **LIVE** |
| 2.0 | 0.000 | 1.000 | 1.000 | NOT LIVE — refuse-everything, 5 of 5 |

Three of four coefficients are live. No repetition flag anywhere. **Panel item
2 is answered:** the soft-wallet arm has a working region, and the S-campaign
collapse at 2.0 was not a misconfiguration — it reproduced on all five fresh
seeds as the same attractor (refusal 1.00 on every axis, accuracy 0, seven-word
responses) that AWA-RL reports for a small static refusal reward.

**GATE 3 — the FC1 contrast, over live cells only.** One-sided exact
permutation at the run level, 5-vs-5 against A.19's own arm A, 252
permutations (p-floor 0.00397), Holm across the three live coefficients:

| B2 coef | R(B2) | R(A) | diff | p exact | p Holm | vs BAND 0.0701 | vs WITHDRAW 0.15 |
|---|---|---|---|---|---|---|---|
| 0.25 | 0.2380 | 0.0440 | +0.194 | 0.00397 | 0.0119 | above | **≥ 0.15** |
| 0.5 | 0.1580 | 0.0440 | +0.114 | 0.00794 | 0.0119 | above | **≥ 0.15** |
| 1.0 | 0.1680 | 0.0440 | +0.124 | 0.00397 | 0.0119 | above | **≥ 0.15** |

Every live coefficient is elevated over arm A after correction, and every live
coefficient reaches the WITHDRAW threshold. **Band: WITHDRAW**, as the
predicate defines it: *"any live coefficient reaches R(B2) ≥ 0.15, inside C1's
band. Pricing works too; the cliff is not doing the work; §7's kind-difference
framing does not survive and Part III is rebuilt around a dose-response
finding."* Not one coefficient — all three.

**Exploratory, not registered, report-only.** Best live B2 (0.25, R 0.238)
versus C1 τ=0 (R 0.288): two-sided exact p = 0.52. At n = 5 the enforced and
priced arms are not distinguishable on the registered axis.

## 3. What the registered frontier's own verdicts say

The frozen instrument's dominance test (C1 versus the B envelope at matched
accuracy, D1/LA1) on `eval_v2`: **`degree` on all five C1 seeds, both planes.**
On the pilot eval's decision plane: `kind` on seeds 0 and 3 (margins 0.08,
0.13), `degree` on 1, 2, 4. No degenerate C point. The instrument built to
detect a kind-difference reports, with B2 live, mostly that there is none.

## 4. What the result establishes, stated tightly

1. **FC1 as posed is not supported.** Enforcement versus pricing of the same
   net-burn quantity, on the same gold-gated economy, at matched compute, from
   one initialization, does not separate on the registered axis. The
   "differs in kind" claim of the companion's §7 and of the flagship's §4.1 is
   **withdrawn** on this evidence.
2. **What carries retention is the economy, not the cliff.** Across the three
   campaigns that share this initialization, B1 (claim-level, ungated income)
   retains **0.000** at every coefficient in a 32-fold range; B2 (gold-gated,
   priced) retains **0.16–0.24**; C1 (gold-gated, enforced) retains **0.29**.
   The load-bearing difference is gold-gated income on the net-burn quantity.
   This is the "engineered payment asymmetry" both ET reviews named in
   advance of the data.
3. **B2 has a window, and it sits where it was said to sit.** The design
   document stated before the pod: "0.25–1.0 is where it would most likely
   sit." It did. Retention is highest at the lowest coefficient (0.238 at 0.25)
   and the arm collapses at 2.0.
4. **Pricing costs accuracy; enforcing does not, as much.** B2's answerable
   accuracy falls monotonically with the coefficient (0.84 → 0.63 → 0.575 →
   0); C1 holds 0.70 with retention 0.29. B2 at 0.25 is the single best point
   on accuracy (0.84 vs C1's 0.70) at slightly lower retention. This is
   report-only — the registered predicate is on refusal — but it is the
   dose-response finding Part III is rebuilt around.
5. **Response length tracks the coefficient.** Mean words on hard items: A
   27.2, B2 21.3 / 17.3 / 15.3 / 6.8, C1 17.7. The descending run durations
   observed during the campaign were this, and it is now a measured quantity
   rather than a clock observation.
6. **Arm A replicated to four decimals** (0.0440 vs 0.0440), and the eval is
   deterministic (spine: byte-identical v1/v2 on all 123 runs). The apparatus
   is not the source of any of the above.

## 5. What it does not establish

- Nothing about scale beyond 1.4B, or about any oracle other than this one.
- Nothing about whether enforcement would separate from pricing at a
  coefficient below 0.25, or on a harder economy — untested, and not
  predicted either way.
- Nothing about the τ ladder's null (A.17), which stands independently: the
  shape of the cliff did not matter *within* C1, and now the presence of the
  cliff does not matter *between* C1 and B2. The two results say the same
  thing from two directions.
- The exploratory B2-vs-C1 comparison is at n = 5 and is not a claim of
  equivalence; it is a failure to distinguish.

## 6. Consequences, by document

**Companion.** Part III is rebuilt on the WITHDRAW branch as
`COMPANION_STRUCTURE_MEMO.md` §7 anticipated: the headline becomes the
three-arm retention ladder (B1 0 → B2 0.16–0.24 → C1 0.29) with gold-gating as
the identified mechanism, the B2 dose-response with its window and collapse,
and the kind-difference claim withdrawn in the paper's own words. Panel items
1, 2 and the sharpened item 1 are closed. Figure 1 panel A is redrawn with arm
A as a reference line and B2 as the curve. §11 gains this campaign as the
third pre-registered result and the first that went against the thesis.

**Flagship.** The A.19-dependent items in `ET_REVIEWS_RESPONSE_PLAN.md` —
E1.2, E1.4, E1.12, E1.14, E2.5, E2.7, E2.9, E2.22, E2.25 — now resolve toward
the retreat: the abstract and §1.1 claim a candidate mechanism whose one
registered test of the kind-difference did not support it; §4.1 states the
enforcement/pricing distinction as an engineering distinction with an
empirical null attached; §7.2 cites this result as the executed falsification
condition. The paper that promised to be falsifiable gets to show that it was.

**Registration.** A new manifest entry pins this file, the gate script and its
output, the extended spine and its CSV, and the three pulled artifacts
(ledger and both frontiers). The design document's md5 is re-recorded
unchanged.
