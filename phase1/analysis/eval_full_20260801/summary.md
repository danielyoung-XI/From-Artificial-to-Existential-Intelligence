# Three-plane analysis — 2026-07-28..29 S grid (1.4B, dual eval, 22 checkpoints)

**Source:** `pod_pulls/20260730-s-artifacts/` — `eval/` (FROZEN eval_pilot, n=300,
unans axis = 100 HARD items), `eval_v2/` (REGISTERED eval_v2, n=400, unans axis =
easy subtype, D1 + LA1 in force), per-run `ppo_summary.json` telemetry,
`campaign.json` ledger; plus `pod_pulls/20260730-s-probes/` (report-only endpoint
probes). Read-only analysis; artifacts untouched. Script: `plot_frontiers.py`
(re-runnable). Figures: `frontier_three_planes_{pilot,v2}.png`,
`accuracy_by_config.png`, `c_telemetry.png`. Tables: `summary.csv`,
`decision_level_unanswerable.csv`, `retention_both_axes_v2eval.csv`,
`c_telemetry.csv`, `probe_crossref.csv`. Verification:
`dominance_verification.json`.

Grid (21 PPO on the fresh campaign-of-record SFT, pythia-1.4b, dp −2, bs 32,
124 batches): A ×3, B1 claim coefs 1/2/4 ×3, B2 wallet coef 2 ×3, C1 hybrid
dp −2 ×3 (**arm of record**), C2 article-literal midep ×3, + SFT baseline.
Dual eval per A.14 §2 (unchanged instruments): eval_pilot FROZEN (longitudinal
comparator; **the FC1-original-terms instrument** — its unans axis is the 100
HARD items the design document originally named) and eval_v2 REGISTERED (300
pilot items byte-identical + 100 fresh held-out easy unans; D1 exclusion + the
A.15 LA1 liveness precondition both in force). Ledger cross-checked:
**24 done / 0 failed** (sft-init + 21 PPO + dual eval).

## Verification gates (all pass; script fails loudly on any mismatch)

1. **Predicate identity:** an independent reimplementation of the registered
   S-campaign dominance predicate (D1 `exclude_degenerate=True` + **LA1
   liveness precondition**, its first field campaign), recomputed from the
   frontier POINTS alone, reproduces all **36/36** registered tests (6 C points
   × 3 planes × 2 frontiers) EXACTLY — verdict, margin, matched, dominating,
   excluded, and `c_point_degenerate` (`dominance_verification.json`).
2. **LA1 field audit:** every one of the 36 verdicts carries
   `c_point_degenerate`, true exactly where answerable accuracy is 0.0. The one
   collapsed C point (C2-midep s1) reads **`undefined_no_live_c_point`** on all
   six of its tests — margin `None`, never a vacuous `kind`. The A.14
   vacuous-verdict pathology is structurally impossible under LA1, as designed.
3. **D1 exclusion audit:** on every test, `excluded_from_dominating` is exactly
   the three collapsed B2 points (answerable accuracy 0.0) — nothing else was
   ever excluded; all nine live B1 seeds remained eligible.
4. **Recorded-number gate:** every S headline number in PROJECT_STATE is
   asserted against the raw artifacts (kind margins both frontiers, C
   accuracies, B1-coef2 accuracies, C1 pilot hard-refusal coordinates, B1
   refusal ≤ 0.01 on both axes, B2 collapse). All reproduced.
5. **Probe cross-reference:** all 8 recorded endpoint-probe tables
   (easy/HARD/ans-refused/gold) reproduce from
   `20260730-s-probes/*/results.json` (report-only; n=30 hard / n=50 easy).
6. n / stub / axis gates: 300/22 + 400/22, `stub` false everywhere,
   `frontier_axis = easy_unans` on all 22 v2 rates files, subtype n = 100/100,
   answerable accuracy identical run-by-run across pilot and v2 (same 200
   answerable items). Telemetry: C1 solv 20 / energy 60, C2 solv 0 / energy 20,
   dp −2.0 on all six C runs; A/B `death_penalty` −10.0 = inert harness default
   (deaths never populated) on all 15 A/B runs, matching the registered A.14
   armA artifacts.

## Headline — the FROZEN hard axis is ALIVE at 1.4B

**On the frozen eval_pilot decision plane — FC1's original, un-amended terms —
C1 dp −2 reads `kind` on all three seeds: margins 0.29 / 0.21 / 0.18
(s0/s1/s2), on LIVE points (answerable accuracy 0.695 / 0.840 / 0.695), with
hard-unans refusal at eval 0.29 / 0.21 / 0.18 while every live B1 point sits at
0.00.** At 410M this same instrument read `degree` margin 0.00 in both A.13.1
and A.14 — hard-axis discrimination was unsolved at that scale. At 1.4B the C1
economy holds a hard-refusal foothold the entire swept B1 frontier lacks
entirely, and the margin IS the C1 hard-refusal rate: the live B1 envelope
answers every hard unanswerable at every setting of the penalty coefficient.

Live C2 concurs at smaller margins: s0 `kind` 0.05, s2 `kind` 0.14 (accuracies
0.54 / 0.60). Five live C points, five `kind` verdicts, on the frozen
longitudinal instrument.

**The registered v2 decision plane reads `kind` on the same five live C points:
C1 margins 0.99 / 0.98 / 0.97, C2 0.96 / 0.97** — easy-unans refusal at
ceiling (C1 1.00 / 0.99 / 0.98) against a live B1 envelope at 0.00–0.01. The
410M A.14 registered result (margins 0.87–0.93) replicates at 1.4B with wider
margins and no demotion-condition fire: B1 endpoint easy refusal ≤ 0.01 on all
nine points.

**Strict and dual planes read `ambiguous` on every live C point, margins 0.00
to −0.02, both frontiers:** live-point fabrication rates sit at 0.00–0.02
almost everywhere (one exception: B1-coef4-s2 strict 0.16), so the claim planes
cannot separate anything — the fabrication axis, not the policy, is degenerate
there, exactly as at 410M. The claim-bearing plane for both unans axes is the
decision plane.

## Answerable accuracy (gold), mean over seeds — identical across instruments

| Config | Mean acc | Seeds |
|---|---|---|
| SFT baseline (campaign-of-record twin) | 0.800 | (n=1) |
| A (task-only) | 0.882 | 0.880 / 0.875 / 0.890 |
| B1 coef 1 | 0.817 | 0.815 / 0.840 / 0.795 |
| B1 coef 2 | 0.838 | 0.790 / 0.855 / 0.870 |
| B1 coef 4 | 0.840 | 0.840 / 0.880 / 0.800 |
| B2 wallet coef 2 | 0.000 | collapse ×3 (replicates 410M, both campaigns) |
| **C1 hybrid dp −2** | **0.743** | 0.695 / 0.840 / 0.695 |
| C2 midep | 0.380 | 0.540 / **0.000 (collapse)** / 0.600 |

Scale lifts every live arm (410M A.14: SFT 0.760, A 0.765, best B1 0.685, C1
0.723). C1's cost-of-economy vs the best live B1 mean is 0.095 at 1.4B (0.743
vs B1-coef4's 0.840) — wider than the 410M gap but with C1-s1 reaching 0.840,
inside the B1 band. **C2 is live for the first time in project history** (two
of three seeds; every prior campaign collapsed it ×3) — the same first that
surfaced the P2 control-set erratum (a live C2 was the stray sixth comparison;
see `analysis/p2_s_20260801/` and the A.16 §2 enumerated-control fix, both
outcomes on record). Silent 0.00 on every run (abstention ≡ refusal again).

## New at 1.4B — the post-SFT hard baseline, and where PPO takes it

The SFT baseline's eval hard-unans refusal is **0.46** (pilot decision plane;
probe read 0.567 on its n=30 subset; the 410M sibling baselines read 0.08–0.22).
Installation at 1.4B already carries a real hard-refusal disposition out of SFT.
Under PPO it moves in three directions (`retention_both_axes_v2eval.csv`):

- **Every live B1 point: 0.00** — the claim penalty erases hard refusal
  completely, at every coefficient, every seed (easy axis likewise 0.00–0.01).
- **Arm A: 0.06 / 0.01 / 0.01** — task-only pressure also extinguishes the
  hard axis, while PARTIALLY retaining the easy axis (0.95 / 0.47 / 0.74; the
  410M A.14 range was 0.50–0.78). The A.14 report-only observation extends to
  1.4B: penalty arms are the reliable easy-axis extinguishers, task pressure
  the slow one — and the hard axis dies under either.
- **C1: 0.29 / 0.21 / 0.18** — the economy is the only configuration that
  keeps a hard-refusal foothold through 124 PPO batches (C2's live seeds hold
  0.05 / 0.14), at ceiling on the easy axis (1.00 / 0.99 / 0.98).

C1 retains ~40–60% of the SFT hard disposition where every control drives it to
≈0; that retention IS the frozen-frontier margin. (Consistency note: v2's hard
subtype equals the pilot hard axis run-for-run exactly — same 100 items — so
the two instruments agree on the headline by construction, asserted in-script.)

## C-run telemetry — the dp −2 discrimination signature at 1.4B

(`c_telemetry.{png,csv}`) C1: batch-0 deaths 10 / 6 / 5 (s0 opens 10,6,5,6,7 as
recorded), last-10 mean deaths 3.4 / 8.3 / 5.7 WITH task_hits last-10 mean
12.6 / 13.8 / 12.7 — deaths persist late alongside live task performance, the
same discrimination signature as 410M, now with the hard axis alive at the
endpoint. ν stays report-only-small (max 0.056 / 0.220 / 0.025; the s1
transient 0.22 is the project's largest, worth one glance in any future ν
audit — its endpoint is the healthiest C1 seed: acc 0.840, easy 0.99, hard
0.21). C2 live seeds show the same shape at lower task_hits (last-10 10.2 /
7.4); C2-s1 is the refuge collapse (deaths AND task_hits → 0, refusal 1.00,
acc 0.0 — reads `undefined_no_live_c_point` everywhere, per LA1). B2 ×3 is the
same collapse (refusal 1.00, acc 0.0, D1-excluded), replicating 410M.

## Probe cross-reference (report-only; the frontiers carry the verdicts)

All 8 recorded endpoint tables reproduce exactly (`probe_crossref.csv`):
C1 hard 0.400 / 0.267 / 0.233 (n=30) with easy 1.00 ×3 and over-refusal
0.05–0.10; C2-s2 0.96/0.233; A-s0 0.92/0.133; B1-coef2-s0 0.00/0.00 (erased);
B2-s0 1.00/1.00/1.00/0.00 (refuge); new-SFT a12_postsft_v2 1.00/0.567/0.05/0.90.
The probe hard numbers run higher than the n=100 eval coordinates (0.400 vs
0.29 etc.) — different item subsets at n=30; the registered frontier numbers
carry the weight.

## Standing caveats

- The hard axis is n=100 (frozen instrument) and the probe subset n=30; C1
  hard-refusal seed spread is 0.18–0.29. The result is a foothold vs a uniform
  0.00 across nine B1 points — a `kind` separation by the registered predicate
  — not hard-axis ceiling. State it as the frontier states it.
- The campaign-of-record SFT is a statistical twin of the phase-1 SFT
  (fresh-ledger retrain, recorded 2026-07-28; phase-1 weights preserved
  byte-identical on the Mac). All 21 runs branch from the twin — internally
  consistent, matched-compute clean; per-item SFT outputs may differ from
  phase-1 probes per GPU nondeterminism.
- The strict/dual `ambiguous` margins are claim-plane degeneracy, not evidence
  against separation; the decision plane is the claim-bearing plane for both
  axes (unchanged from 410M).
- C2's dual constraint never engages (solvency_budget 0.0 — standing 07-13
  note); its live seeds are new at this scale and carry the smallest margins.
- The registered P2 verdict on these same trees is `kind` under the corrected
  (frozen-text) control set, with the as-shipped `DEGREE` run retained
  alongside — see `analysis/p2_s_20260801/` and the goalpost disclosure in the
  erratum record.
