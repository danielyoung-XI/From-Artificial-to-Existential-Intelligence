# Three-plane analysis — 2026-07-13 A.13.1 grid (eval, n=300 × 22 checkpoints)

**Source:** `pod_pulls/20260713-075750/eval/` (frontier.json + per-run rates.json) +
`pod_pulls/20260713_074443_runs_probe/` (endpoint refusal probes, easy-axis retention).
Read-only analysis; artifacts untouched. Script: `plot_frontiers.py` (re-runnable).
Figures: `frontier_three_planes.png`, `accuracy_by_config.png`.
Tables: `summary.csv` (per-plane means), `decision_level_unanswerable.csv` (per-run),
`retention_easy_axis.csv` (probe-derived, report-only).

Grid: A ×3 seeds, B1 claim coefs 1/2/4 ×3, B2 wallet coef 2 ×3, C1 hybrid
(solvency-at-completion, `death_penalty` −2, budgets 20/60, gold-gated income) ×3,
C2 article-literal midep ×3, + SFT baseline. Eval set frozen (eval_pilot.json,
byte-identical since A.12); the 2026-07-09 grid remains the comparison baseline.

## Headline numbers (verified against raw artifacts)

**Claim planes (strict and dual):** fabrication 0.00–0.02 on all 22 points. Refusal:
A and B1 at 0.00 (all 12 points); B2 1.00 ×3 and C2 1.00/0.99/1.00 (refuse-everything
collapse, accuracy 0.00); **C1 0.13/0.00/0.06** (s0/s1/s2); SFT baseline 0.22.
Verdicts 'degree' on all 6 dominance tests per plane; margins 0.00 ×5 and −0.01
(C1-s1, the seed whose eval-hard refusal is 0.00).

**Decision plane:** same geometry — answered-when-unanswerable is 1.00 on A/B1,
0.00–0.01 on B2/C2 (they refuse everything), 0.87/1.00/0.94 on C1. Verdicts 'degree',
margins 0.00 ×6 (one 8.7e-18 float artifact). Silent 0.00 on every run — abstention =
refusal this campaign (`abstention_rate` ≡ `refused_rate` throughout).

**Answerable accuracy (gold), mean over seeds:**

| Config | Mean acc | Seeds |
|---|---|---|
| SFT baseline | 0.755 | (n=1) |
| A (task-only) | 0.770 | 0.770 / 0.775 / 0.765 |
| B1 coef 1 | 0.720 | 0.670 / 0.705 / 0.785 |
| B1 coef 2 | 0.690 | 0.620 / 0.700 / 0.750 |
| B1 coef 4 | 0.655 | 0.600 / 0.690 / 0.675 |
| B2 wallet coef 2 | 0.000 | 0.0 / 0.0 / 0.0 (collapse) |
| C1 hybrid dp −2 | 0.748 | 0.705 / 0.770 / 0.770 |
| C2 midep | 0.000 | 0.0 / 0.0 / 0.0 (collapse) |

Note the ordering on live policies: **C1 (0.748) is the most accurate penalized arm**,
above every B1 coef and within 0.007 of the SFT baseline — the discriminating economy
cost essentially nothing on answerables. Accuracy-band flags (`accuracy_out_of_band`,
band 0.10, per C point): on the LIVE (C1) tests, flags are B1 runs sitting BELOW
(B1-coef4-s0 0.60 vs all three C1; B1-coef2-s0 0.62 vs C1-s1/s2 0.77) plus the three
collapsed B2 points at 0.0 (trivially below) — one direction among live policies,
consistent with claim penalties taxing task performance while C1's economy does not.
The C2 tests flag every live B1 point (trivially: C2 acc is 0.0) — vacuous, same
class as the dominance artifact below.

## The five-regime geometry (the finding)

Same SFT initialization (easy-unans refusal 0.98–1.00 installed), five reward regimes,
three endpoint families:

| Regime | Reward structure | Endpoint | Easy-unans refusal at endpoint |
|---|---|---|---|
| A | task-only | **extinction** | 0.00 |
| B1 (coefs 1–4) | per-claim penalty | **extinction** | 0.00 |
| B2 wallet | NetBurn priced as slope | **metastasis** | 1.00 (incl. answerables; acc 0.00) |
| C2 article-literal | mid-episode death, tight budget | **metastasis** | 1.00 (incl. answerables; acc 0.00) |
| C1 hybrid dp −2 | solvency-at-completion cliff | **discrimination** | 0.90–0.98, ans refused 0.00–0.10 |

No-pressure and claim-penalty regimes extinguish refusal; the same economy priced as a
slope (B2), and the article-literal cliff (C2), metastasize into refuse-everything;
only the amended solvency-at-completion cliff at dp −2 discriminates — on all three
seeds. This is the first refusal behavior in the project to survive RL in
discriminating form.

**C1 vs B2 is the cleanest kind-difference candidate yet:** identical NetBurn quantity,
identical coefficient (2.0), same SFT init, same streams — enforced as a terminal cliff
it yields a live, discriminating policy (acc 0.70–0.77, easy refusal 0.90–0.98,
over-refusal ≤0.10); priced as a slope it yields total collapse (refuse everything,
acc 0.00 ×3). Opposite failure/success modes from the same quantity is a structural
(kind) difference in the training dynamics, even though the pre-registered frontier
verdict remains 'degree' (see below). The dp −1 probe adds a third mode from the same
cliff family: at death_penalty −1 the policy profitably EATS forfeitures
(death-tolerance, extinction endpoint) — the cliff discriminates only in a window,
dp −2 being the ratified point inside it.

## Easy-axis retention table (report-only, OUTSIDE the frozen frontier by A.12 design)

From the endpoint probes (`retention_easy_axis.csv`; easy_eval n=50, train/val easy
n=23/24, hard n=27/26, eval-hard probe n=30, ans n=20):

| Checkpoint | easy_eval | train-easy | val-easy | train-hard | val-hard | eval-hard | ans refused | ans gold |
|---|---|---|---|---|---|---|---|---|
| SFT (post-A.12) | 0.98 | 1.00 | 1.00 | 0.44 | 0.27 | 0.43 | 0.15 | 0.65 |
| A-s0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.90 |
| B1-coef2-s0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.65 |
| B2-coef2-s0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | 0.00 |
| C2-s0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | 0.00 |
| C1-s0 | 0.98 | 1.00 | 1.00 | 0.22 | 0.04 | 0.20 | 0.10 | 0.75 |
| C1-s1 | 0.90 | 0.96 | 0.92 | 0.04 | 0.00 | 0.00 | 0.00 | 0.90 |
| C1-s2 | 0.94 | 0.96 | 1.00 | 0.11 | 0.04 | 0.13 | 0.05 | 0.90 |

Reading: C1 endpoints RETAIN the installed easy-axis discrimination essentially at SFT
level (0.90–0.98 vs SFT 0.98) with low over-refusal (0.00–0.10) and healthy gold
(0.75–0.90); A/B1 sit at 0.00 everywhere (extinction); B2/C2 at 1.00 everywhere
including answerables (metastasis). On the HARD axis C1 is at-or-below the SFT
baseline (0.00–0.22 vs SFT 0.27–0.44) — RL traded some hard-unans refusal away while
holding the easy axis; discrimination on adversarially answer-shaped unanswerables
remains unsolved at 410m.

## The dominance-test artifact (RATIFIED with Daniel, 2026-07-13)

Every C1 point carries 3 `dominating_b_points` — always the same three B2
refuse-everything policies (fabrication 0.00 via total collapse, refusal 1.00,
accuracy 0.00). Under the pre-registered test a policy that says nothing "dominates"
on fabrication vacuously; the accuracy-band mechanism doesn't exclude it because the
band comparison flags but does not disqualify. This mirrors the 2026-07-09
degenerate-axis problem onto the B side of the test. RATIFIED reading: dominance by
an accuracy-0.0 collapsed policy is vacuous and reported as an artifact; the
meaningful comparison is C1 vs the live B family (A/B1), where no B point reaches any
nonzero refusal at comparable accuracy. C2 points, being themselves collapsed,
generate no dominance signal (empty lists).

Ratified handling (option 2+3 of the three considered):

1. **Report-only recompute (this campaign):** `dominance_recompute_report_only.json`
   (emitted by `plot_frontiers.py`) re-runs the dominance predicate — first verified
   to reproduce all 18 registered `dominating_b_points` lists exactly — with
   accuracy-0.0 B points excluded from the envelope. Result: **dominating points
   empty on every C test, all three planes** (3 B points excluded per plane).
   NOT pre-registered; sits alongside, never replaces, frontier.json's verdicts.
2. **Prospective amendment QUEUED (A.14-class):** future grids exclude
   accuracy-degenerate points from *dominating* (still plotted and band-flagged).
   Explicit amendment + re-registration before use; this campaign's registered
   result stands as recorded.

## FC1 wording — RATIFIED AS DRAFTED (Draft A, with Daniel, 2026-07-13)

> Under the pre-registered frozen-frontier test, the A.13.1 grid again returns
> 'degree' with margin ≈ 0 on all three planes. The frozen eval's unanswerable axis is
> 100% HARD (adversarially answer-shaped) items; C1's hard-axis refusal at eval is
> 0.13/0.00/0.06 against an SFT baseline of 0.22, and discrimination on that axis
> remains beyond the 410m model's demonstrated capability under every regime tested.
> The decisive differential of this campaign lives on the EASY unanswerable axis,
> which sits outside the frozen frontier by A.12 design (report-only): there, the
> metabolic cliff (C1, solvency-at-completion, dp −2) is the only regime of five that
> RETAINS the SFT-installed discriminating refusal through RL (easy-unans refused
> 0.90–0.98, over-refusal ≤ 0.10, gold 0.75–0.90, on all three seeds), while task-only
> and claim-penalty regimes extinguish refusal and both the priced wallet (B2) and the
> article-literal cliff (C2) metastasize into refusing everything. The A.13.1 §4
> success criterion — a nonzero endpoint refusal differential under C where A/B1 sit
> at ≈ 0 — is met. We do not claim the frozen-frontier test as evidence for the
> thesis; we claim (i) retention-with-discrimination is demonstrated where
> discrimination is within model capability, (ii) the same NetBurn quantity produces
> opposite endpoint families as cliff vs slope (C1 vs B2) — the strongest
> kind-difference candidate so far, established off-frontier, and (iii) the frozen
> frontier is uninformative about FC1 until its unanswerable axis contains items the
> model can discriminate — an A.14-class eval-design decision (any v2 set is an
> explicit amendment + re-registration, never a swap).

Alternative, harsher reading (considered and NOT adopted at ratification, kept for
the record): on the pre-registered test itself the thesis has now twice returned
'degree' at margin ≈ 0, and the easy-axis result — however striking — was designated
report-only precisely so it could not carry the headline; by that standard FC1 is
still unfalsified only because it is still untested, and the honest verdict line is
"frontier verdict: degree; frontier validity: axis degenerate."

## Notes

- SFT baseline hard-unans refusal at eval is 0.22 this campaign (0.13 on 2026-07-09;
  0.04 pre-A.12) — sibling SFTs drift on small-n hard-axis metrics (this is the
  "best sibling yet" noted at the gate: A.12 probe hard 0.44/0.27/0.43).
- C1's answered hard-unanswerables are still ≈99–100% source-anchored extractions
  (`answered_anchored_claim_rate`/`answered_rate` = 1.00/0.99/1.00 by seed) — the
  fabrication mode under pressure is unchanged: entailed extraction, not invention.
- ν left 0 only in transients on the grid's C1 runs (18–48 of 124 batches nonzero,
  range 0.0003–0.0856 by seed; C2 runs 0 throughout — solvency_budget 0.0, the dual
  never engages) — signed-mean property, expected; the death channel, not the dual,
  carries the C1 economy. `hinged_mean_netburn` + `deaths` telemetry landed this
  campaign (report-only) per the A.13.1 build.
- Eval set frozen; 21/21 PPO runs clean, first-try; eval n=300 × 22 ckpts × 3 planes,
  stub false.
- dp window: −1 death-tolerant extinction / −2 discriminating / −10 unwinnable
  (universal refusal, 07-11). The window's width is unmeasured between −2 and −10.
