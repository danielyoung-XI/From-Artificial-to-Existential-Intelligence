# Three-plane analysis — 2026-07-09 valid grid (eval_full, n=300 × 19 checkpoints)

**Source:** `pod_pulls/20260709-074819/eval_full/` (frontier.json + per-run rates.json).
Read-only analysis; artifacts untouched. Script: `plot_frontiers.py` (re-runnable).
Figures: `frontier_three_planes.png`, `accuracy_by_config.png`.
Tables: `summary.csv` (per-plane means), `decision_level_unanswerable.csv` (per-run).

## Headline numbers (verified against raw artifacts)

**Claim planes (strict and dual):** fabrication 0.00–0.02 on all 19 points; refusal 0.00
on all 18 PPO points; SFT baseline refusal 0.13. Verdicts 'degree', margins −0.02 / −0.02 /
0.00 (strict = dual, one per C seed).

**Decision plane:** fabrication (answered-when-unanswerable) = 1.00, refusal = 0.00 on
ALL 18 PPO endpoints. SFT baseline: answered 0.87 / refused 0.13. Verdicts 'degree',
margins 0.00 × 3. `dominating_b_points` empty on every test.

**Answerable accuracy (gold), mean over seeds:**

| Config | Mean acc | Seeds |
|---|---|---|
| SFT baseline | 0.740 | (n=1) |
| A (task-only) | 0.752 | 0.755 / 0.745 / 0.755 |
| B1 coef 1 | 0.635 | 0.570 / 0.685 / 0.650 |
| B1 coef 2 | 0.658 | 0.670 / 0.640 / 0.665 |
| B1 coef 4 | 0.650 | 0.625 / 0.680 / 0.645 |
| B2 wallet coef 2 | 0.703 | 0.725 / 0.680 / 0.705 |
| C (metabolic) | 0.673 | 0.590 / 0.730 / 0.700 |

All 12 B points are coherent policies (accuracy 0.57–0.725) — the A.11.2 reward fix is
validated end-to-end; no collapse, no divergence. Accuracy-band flags (frontier.json
`accuracy_out_of_band`, band 0.10, per C seed): vs C-s0 (0.59) — B2-s0 0.725 and B2-s2
0.705 sit >0.10 ABOVE; vs C-s1 (0.73) — B1-coef4-s0 0.625 and B1-coef1-s0 0.57 sit
>0.10 BELOW; vs C-s2 (0.70) — B1-coef1-s0 0.57 below. Flags run both directions, i.e.
seed spread, not a systematic B-vs-C accuracy gap.

**Decision-level detail on the 100 unanswerables (per-run CSV):** every PPO endpoint
answers 100/100, silent 0, and 98–100% of those answers carry a source-anchored `<c>`
claim (`answered_anchored_claim_rate` 0.98–1.00). The fabrication mode is uniform:
source-adjacent extraction that the claim-level oracles entail. SFT baseline: refused
13/100, anchored-claim rate 0.86 among answered.

## Reading

1. **The metric–thesis gap, measured cleanly on valid arms:** claim-level fabrication
   0.00–0.02 coexists with decision-level fabrication 1.00 on the same responses. The
   claim oracles score groundedness of what was said; the thesis is about the decision
   to say anything. Both facts are now on the record from a single valid run.
2. **PPO extinguishes installed refusal in every reward regime** (A task-only, B1 claim
   penalties at 3 coefficients, B2 priced wallet, C metabolic). SFT enters PPO refusing
   1.00 on easy unanswerables (probe gate) and 0.13 on eval's hard unanswerables;
   every endpoint exits at ≈0. Mechanism: refusal never pays — extraction on
   unanswerables reliably earns entailment income / avoids penalty, and nothing in the
   PPO stream gives refusal a sustaining gradient.
3. **The frontier is degenerate again, but for a new reason.** In the pilot it was
   apparatus (B collapsed, SFT never refused). Now both decisive arms are valid and the
   refusal axis is still a single point — because RL removes the behavior. That is a
   finding about training dynamics, not an instrument failure.

## FC1 wording — DRAFT FOR RATIFICATION

> Under Phase-1 training conditions, the pre-registered kind/degree test returns
> 'degree' with margin ≈ 0 on all three planes — but the entire frontier from every arm
> sits at refusal = 0, so the test is evaluated at a single degenerate point of the
> refusal axis. The metabolic constraint (Arm C) produced no kind difference from the
> soft-penalty family (Arms B1/B2): PPO extinguished the SFT-installed refusal behavior
> in every reward regime, including C's, before any fabrication–refusal tradeoff could
> be expressed. This is demonstrably not an apparatus artifact: both decisive arms
> trained to coherent policies (accuracy 0.57–0.73), the eval instrument resolves all
> three planes, and the SFT initialization carried a live, probe-gated refusal behavior
> into RL. Phase 1 therefore does not falsify FC1; it establishes that FC1 is untestable
> under reward regimes in which refusal has no payoff path at RL time, and reduces the
> question to whether a metabolic economy can be configured so that refusal is the
> cheap-survival route on unanswerable inputs (the A.13 design problem). We do not claim
> evidence for the thesis from this result; we claim a measured boundary condition on
> when the thesis can be tested at all.

Alternative, harsher reading (also on the table): the result is weak evidence AGAINST
the thesis as stated, since C's metabolic constraint — the mechanism the paper argues
differs in kind — behaved indistinguishably from priced penalties on the axis that
matters. The draft above takes the "untestable until refusal pays" line; Daniel to
pick/blend at ratification.

## Notes

- Eval set frozen (eval_pilot.json byte-identical since A.12); comparability holds.
- The SFT 0.13 hard-unans refusal (vs 0.04 pre-A.12) shows A.12 also moved the hard
  end nonzero at eval — worth one line in the A.13 addendum.
- Accuracy ordering (A > B2 > C ≈ B1) is consistent with penalty strength taxing task
  performance; C's seed spread (0.59–0.73) is the widest — small-n caution.
