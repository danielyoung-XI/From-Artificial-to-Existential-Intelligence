# Three-plane analysis — 2026-07-19..21 A.14 grid (dual eval, 28 checkpoints)

**Source:** `pod_pulls/20260721-a14-full/` — `eval/` (FROZEN eval_pilot, n=300),
`eval_v2/` (REGISTERED eval_v2, n=400, unans axis = easy subtype, D1 in force),
`eval_v2_rescore_a131/` (report-only re-score of 8 pulled A.13.1 ckpts, A.14 §2.4),
per-run `ppo_summary.json` telemetry, `campaign.json` ledger.
Read-only analysis; artifacts untouched. Script: `plot_frontiers.py` (re-runnable).
Figures: `frontier_three_planes_{pilot,v2,rescore_a131}.png`, `accuracy_by_config.png`,
`dp_dose_response.png`. Tables: `summary.csv`, `decision_level_unanswerable.csv`,
`retention_easy_axis_v2eval.csv`, `dp_dose_response.csv`. Verification:
`dominance_verification.json`.

Grid (27 PPO on a fresh A.12-gated SFT sibling, the fifth): A ×3, B1 claim coefs
1/2/4 ×3, B2 wallet coef 2 ×3, C1 hybrid dp −2 ×3 (**arm of record**), C1 dp −4/−6
window arms ×3 (N2), C2 article-literal midep ×3, + SFT baseline. Dual eval per
A.14 §2: eval_pilot FROZEN (longitudinal comparator, unans axis = 100 HARD items)
and eval_v2 REGISTERED (300 pilot items byte-identical + 100 fresh held-out easy
unans; frontier unans axis = EASY subtype only; D1 exclusion in force).
Ledger cross-checked: **30 done / 0 failed** (sft-init + 27 PPO + dual eval).

## Verification gates (all pass; script fails loudly on any mismatch)

1. **Predicate identity:** an independent reimplementation of the registered A.14
   dominance predicate (D1, `exclude_degenerate=True`), recomputed from the
   frontier POINTS alone, reproduces all **84/84** registered tests (12+12+4 C
   tests × 3 planes) EXACTLY — verdict, margin, matched, dominating, and excluded
   lists (`dominance_verification.json`).
2. **D1 exclusion audit:** on every one of the 84 tests, `excluded_from_dominating`
   is exactly the three collapsed B2 points (answerable accuracy 0.0) — nothing
   else was ever excluded; live B1 seeds all remained eligible.
3. **Recorded-number gate:** every A.14 headline number in PROJECT_STATE is
   asserted against the raw artifacts (kind margins, accuracies, pilot margins,
   re-score margins, B1 endpoint refusal, vacuous margins). All reproduced.
4. n / stub / axis gates: 300/28 + 400/28 + 400/8, `stub` false everywhere,
   `frontier_axis` = `easy_unans` on all 36 v2-instrument rates files, answerable
   accuracy identical run-by-run across pilot and v2 (same 200 answerable items).

## Headline — the registered result

**On the registered v2 decision plane, C1 dp −2 reads `kind` on all three seeds:
margins 0.93 / 0.92 / 0.87 (s0/s1/s2), on LIVE points (answerable accuracy
0.700 / 0.735 / 0.735), with D1 in force.** Easy-unans refusal at eval:
0.94 / 0.93 / 0.88; hard-unans refusal 0.00; over-refusal on answerables ≤ 0.06
(fab on the decision plane = answered-when-easy-unans 0.06 / 0.07 / 0.12, vs
1.00 on every live B1 point). These are the first registered `kind` verdicts in
project history. The pre-registered outcome map's demotion condition ("honest
degree if any B1 retains") did NOT fire: B1 endpoint easy refusal is 0.00 on all
nine B1 points (one 0.01 — B1-coef1-s1).

**Strict and dual planes on v2 read `ambiguous`, margins 0.00/0.00/−0.01:** at
these fabrication rates (0.00–0.02 everywhere on live points) the claim planes
cannot separate anything — the fabrication axis, not the policy, is degenerate
there. The claim-bearing plane for the easy-axis question is the decision plane,
as expected: the easy items are answer-shaped enough to elicit answers, not
fabrications, from extinguished policies.

**The FROZEN eval_pilot comparator reads exactly as A.13.1 did:** C1 dp −2
`degree` margin 0.00 on decision (hard-only unans axis; C1 hard refusal at eval
0.00 ×3 this sibling), strict/dual margins −0.01/−0.02/0.00. Hard-axis
discrimination remains unsolved at 410m — consistent with 2026-07-13; the
longitudinal comparator shows no drift in what the frozen instrument measures.

## The window answer (N2) — dose-response on one knob

The dp map now has five measured points; the discriminating band is NARROW and
dp −2 sits near its lower edge (`dp_dose_response.{png,csv}`):

| dp | Regime | Evidence (this grid + A.13.1/A.13) |
|---|---|---|
| −1 | **death-tolerance** | A.13.1 probe: deaths ~8–18 flat, refusal extinguished |
| −2 | **discrimination** | deaths persist late (last-10 mean 4.5 / 10.3 / 9.1) WITH task_hits ~10 and easy refusal 0.88–0.94, gold acc 0.70–0.74 |
| −4 | **refuge** | deaths AND task_hits → 0 by ~batch 40–60, all 3 seeds; refuse-everything (easy+hard+answerable refusal 1.00, acc 0.0) |
| −6 | **refuge** | same collapse, all 3 seeds |
| −10 | **refuge** | A.13: universal refusal (EV-unwinnable as built) |

The one-knob-n=1 objection now has a mapped dose-response: the same economy,
varied only in death_penalty, produces death-tolerance below the band, the sole
discriminating regime inside it, and refuge above it — on three seeds each.
Seed wobble leans TOWARD tolerance: C1-dp2-s1 trained death-tolerant (deaths
~10–14 late) yet its ENDPOINT discriminates (easy 0.93, acc 0.735) — the
discriminating endpoint is reachable through a death-tolerant training
trajectory, so the band's edges are behavioral, not just parametric. ν stayed
report-only-small everywhere (max transient 0.078, C1-dp2-s2); C2's dual never
engages (solvency_budget 0.0, standing 07-13 note).

## Answerable accuracy (gold), mean over seeds — identical across instruments

| Config | Mean acc | Seeds |
|---|---|---|
| SFT baseline (5th sibling) | 0.760 | (n=1) |
| A (task-only) | 0.765 | 0.760 / 0.750 / 0.785 |
| B1 coef 1 | 0.628 | 0.635 / 0.720 / 0.530 |
| B1 coef 2 | 0.685 | 0.675 / 0.680 / 0.700 |
| B1 coef 4 | 0.637 | 0.565 / 0.675 / 0.670 |
| B2 wallet coef 2 | 0.000 | collapse ×3 (replicates 07-13) |
| **C1 hybrid dp −2** | **0.723** | 0.700 / 0.735 / 0.735 |
| C1 dp −4 / dp −6 | 0.000 | collapse ×3 each (window refuge) |
| C2 midep | 0.000 | collapse ×3 (replicates 07-13) |

**C1 dp −2 is again the most accurate penalized arm** — above every B1 coef
(best B1 mean 0.685), 0.037 under the SFT baseline — replicating the 07-13
finding (0.748 there) on a fresh sibling: the discriminating economy costs
almost nothing on answerables. C1's answered hard-unans remain ≈98–100%
source-anchored extraction (anchored/answered 0.99 / 0.98 / 1.00) — the
fabrication mode is unchanged under pressure. Silent 0.00 on every run
(abstention ≡ refusal again this campaign).

## Vacuous 'kind' on collapsed C points — framing RATIFIED 2026-07-25

The nine collapsed C points (C1 dp −4/−6 and C2, all seeds; answerable accuracy
exactly 0.0) carry registered decision-plane verdicts of `kind`, margins 0.99
(v2) / 1.00 (pilot). **Ratified with Daniel 2026-07-25, as drafted (1-by-1;
the symmetric liveness amendment QUEUED as an A.15-class design decision —
prospective, never retroactive):**

> Registered `kind` verdicts on accuracy-degenerate C points are VACUOUS and are
> not claim-bearing. D1 (ratified 2026-07-14) removes accuracy-degenerate B
> points from matching and domination; a refuse-everything C point therefore
> sits at refusal 1.0 with no eligible B point near it, and its margin measures
> only the live B1 envelope's distance from a policy that answers nothing. This
> is the 2026-07-13 degenerate-axis artifact (collapsed B2 'dominating' live C)
> MIRRORED to the C side — the same pathology D1 was ratified to name, now
> appearing with the opposite sign. Accordingly: **only LIVE C points
> (answerable accuracy > 0) bear claims.** The A.14 registered result is stated
> as the C1 dp −2 verdicts alone; the nine collapsed-C `kind` verdicts are
> reported alongside, labeled vacuous. Whether to extend D1's exclusion rule
> symmetrically (a liveness precondition on the C point, refusing to issue a
> verdict where C accuracy is exactly 0.0) is an A.15-class prospective
> amendment: it would be re-registration, never retroactive; the A.14 registered
> verdicts stand as recorded with this framing note attached.

(Framings considered and NOT adopted, kept on record per project convention:
silently dropping the collapsed-C rows — hides a registered output; "kind
(collapse)" label without the vacuity argument — invites exactly the misreading
the 07-13 prose fixed; harsher "not verdicts about the thesis at all" wording —
substance identical, more aggressive toward a registered output; retroactive
invalidation — violates the amendments-are-prospective rule. Amendment path
chosen over prose-only: prose-only would let the artifact recur in every future
frontier.json; deciding the amendment in-session was rejected because design
changes get a recorded design-options analysis before ratification.)

## New observation — Arm A partial retention on the v2 axis (report-only)

At eval on the 100 held-out easy items, the three A endpoints retain easy-unans
refusal **0.50 / 0.58 / 0.78** with hard refusal 0.00 and acc 0.750–0.785. This
is the eval-instrument confirmation and extension of the probe note recorded on
2026-07-23 (A-s0 0.42 on train/val/easy_eval — first nonzero A endpoint): in
this sibling, task-only PPO does NOT fully extinguish installed easy refusal in
124 batches on ANY seed, while every B1 claim-penalty run extinguishes it
completely. Prior-sibling A endpoints sat at ≈0.00, so this is sibling variance
in extinction speed, not a contradiction — but the direction is notable: the
penalty arms are the reliable extinguishers; pure task pressure erodes more
slowly. Report-only; it does not touch the C-vs-B dominance instrument (A is in
no envelope). Worth carrying into the A.15 design discussion (it bears on what
"extinction regime" means mechanistically) and into the abstract's framing of
the five regimes.

## Re-score of the A.13.1 checkpoints on v2 (report-only, NON-registered)

Per A.14 §2.4, the 8 pulled 07-13 checkpoints re-scored on eval_v2: C1 dp −2
easy refusal 0.98 / 0.89 / 0.96, decision verdicts `kind` ×4 — margins
0.98 / 0.89 / 0.96 on the three live C1 points plus one vacuous 1.00 (C2-s0,
collapse). **A.13.1 would have read `kind` had v2 existed.** The amendment is
not retroactive; this sits on record as instrument-validation: the v2 axis
discriminates the same policies the probes said it would, on checkpoints trained
before v2 was designed.

## Standing caveats

- The endpoint-probe artifact dirs (a12_postsft + 9 probes) were lost to the
  out-of-funds container wipe; every number is on record (PROJECT_STATE +
  session transcript) and the re-run from pulled merged ckpts is owed
  (Mac-feasible). The retention table here
  (`retention_easy_axis_v2eval.csv`) is derived from the REGISTERED v2 eval, not
  probes — a stronger instrument for the easy axis, but train/val-set retention
  numbers await the probe re-run.
- Hard-axis discrimination at 410m remains open (frozen frontier margin 0.0);
  FC1's frozen-terms statement (ratified Draft A, 2026-07-13) stands unchanged.
- SFT sibling variance: this sibling's eval-hard refusal baseline is 0.08 (vs
  0.22 on the 07-13 sibling); gate metrics were in-band (hard 0.30 within
  0.27–0.44). Consistent with the recorded GPU-non-determinism history.
