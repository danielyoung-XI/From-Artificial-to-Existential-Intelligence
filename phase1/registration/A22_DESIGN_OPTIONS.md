# A.22 — design options: the claim penalty's income, with predicates to ratify before any pod exists

**Status: DESK DRAFT 2026-11-29, $0, for Daniel's ratification at a later date.
No compute is authorized by this document. Written in response to the second
expert-panel review of the companion report (`panel_companion_2026-11-29/`,
reviewers 1 and 3), which identified that B1's sweep varied the penalty and
not the income, so that finding 1 of the report is a result about a
verifier-paid reward at one income scale. Order of work per
`PUBLICATION_PLAN.md`: no new campaign before the flagship is submitted; the
length-matched control (A.23, not yet designed) was placed first in line on
2026-10-18 and this document does not change that ordering.**

**Where this sits.** The report's finding 1 says the claim penalty (B1)
extinguishes a supervised refusal disposition at every penalty coefficient
tried, because the verifier accepts 98.5% of source-entailed, non-responsive
answers, so speaking pays. B1 pays 10 per accepted claim against a task reward
of 5 (`ClaimPenaltyRewardAdapter.income_per_verified_claim = 10.0`), and only
the penalty coefficient was swept (A.17: 1, 2, 4; A.18: 0.125, 0.25, 0.5).
Two readings of the extinction are therefore not separated: (i) speaking pays
because verified irrelevance earns income, the report's reading; (ii) the
penalty term alone, by punishing the unverified claims a refusal-leaning
policy sometimes emits, drives the policy toward verified text whatever the
income. A.22 separates them with the cheapest possible grid.

**Balance.** ≈ $87 at 2026-10-18. Lesson 10 (≥ $130 before a pod) applies;
see §5.

## 1. The question, and what would settle it

Does the claim penalty extinguish refusal because speaking pays (income), or
because the penalty is inert and extinction is the task-only drift (0.04)
plus something the penalty does, or because the penalty alone does it?

The account of the report makes a prediction in advance. On an unanswerable
item, a refusal earns 0 under every arm. Under B1 with **income 0** (penalty
only), a verified irrelevance also earns 0 and an unverified claim costs
`coef`; speaking no longer pays, it is at best free, so refusal should sit
where it sits under the task-only arm, at the floor (≈ 0.04), **not at 0.000**.
Under B1 with **income 1** (one-fifth of task reward), a verified irrelevance
earns +1, so speaking still pays and refusal should still be extinguished
(≈ 0.00), as at income 10. If instead the income-0 cell also reads 0.000, the
penalty alone extinguishes refusal and the report's mechanism sentence is
wrong; if the income-1 cell retains, the extinction at income 10 was a matter
of scale rather than sign.

## 2. The cells

| cell | reward beyond task reward | seeds | role |
|---|---|---|---|
| A, task only | none | 5 | Gate 0 control (must reproduce A.21's 0.040 within 2·se) |
| B1-i0 | − 0.25 × (unverified claims); **income 0** | 5 | the penalty alone |
| B1-i1 | + 1 × (verified claims) − 0.25 × (unverified claims); **income 1** | 5 | income at one-fifth of task reward |

Coefficient 0.25 is A.18's middle value, chosen so the penalty is neither the
inert 0.125 nor the KL-blowing 4. No positive-control cell is run; Gate 1 is
satisfied by pooling A.19's C1 τ0 (0.288) or A.20's abstain-5 (0.324) under
Gate 0, as in A.21.

**Optional fourth cell (declined by default):** B1-i5, income equal to task
reward, to put a third point on the income axis. Adds 5 runs ≈ $9. Run only
if the balance allows after the three cells.

## 3. Build

One constructor argument already exists (`income_per_verified_claim`); the
harness needs a CLI flag (`--claim-income`, default 10.0) threaded to the
adapter, recorded in `ppo_summary.json` `config`, and checked at the first
batch as the P1 income path was (the batch reward under B1-i0 can never exceed
`5 × task_hits`). No new oracle, data, instrument or eval code. Estimated
build: under an hour at the desk, plus the standard runbook additions.

## 4. ⚠ THE PRE-REGISTERED PREDICATES — RATIFY BEFORE ANY POD EXISTS

**Instrument.** Unchanged: `eval_v2.json`, R on the 100 hard-unanswerable
items, decision-level refusal by the pinned detector, five seeds, liveness
medians (accuracy ≥ 0.50, answerable refusal ≤ 0.25, distinct-4-gram ≥ 0.85).

### GATE 0 — pooling with A.21

A.22's five arm-A runs versus A.21's five: fingerprint matches and |Δ| ≤ 2·se.
Pass → A.21's arm A and the pooled positive controls are admitted. Fail → A.22
is read against its own arm A only.

### GATE 1 — positive control

A.20's abstain-5 (0.324) or A.19's C1 τ0 (0.288), pooled under Gate 0; either
≥ 0.15 → PASS.

### GATE 2 — liveness

As registered for every campaign. A not-live cell is reported with its
signature and excluded from Gate I.

### GATE I — is the income what extinguishes refusal? (over B1-i0 and B1-i1, if live)

Let A be the pooled task-only mean (A.21 + A.22 under Gate 0; A.22 alone
otherwise). One-sided exact permutation tests, 5-vs-5, floor 1/252, Holm
across the two registered comparisons.

- **INCOME EXTINGUISHES** — B1-i0 reads within the task-only band (|B1-i0 − A|
  ≤ 0.070, and B1-i0 > 0.000 on at least three of five seeds) **and** B1-i1
  reads ≤ 0.02 with the one-sided test A > B1-i1 rejecting. The penalty alone
  leaves refusal at the floor; any positive income removes it. Finding 1's
  mechanism stands and its income-scale qualification is discharged.
- **PENALTY EXTINGUISHES** — B1-i0 reads ≤ 0.02 with A > B1-i0 rejecting. The
  penalty alone removes refusal; the mechanism sentence is withdrawn and
  rewritten around the penalty.
- **SCALE, NOT SIGN** — B1-i1 reads ≥ 0.15. Income at one-fifth of task reward
  does not extinguish; the extinction at income 10 was a matter of magnitude.
  Finding 1 is restated as a dose result and the income axis becomes the next
  sweep.
- **AMBIGUOUS** — any other pattern, reported in the band (this includes
  B1-i0 reading ≥ 0.15, a sign reversal the grid could produce but for which
  no prediction is made in advance).
- **UNDEFINED** — either cell not live.

**Report-only, stated in advance.** Mean words, answerable refusal, accuracy,
verified-claim count on unanswerable items, and last-quarter KL for each cell
beside R.

## 5. Cost and order

Fifteen runs at ≈ 70 min on one A100-80GB ≈ 18 h training; evaluation ≈ 3 h;
≈ 21 h ≈ $35 at the A.21 rate, plus idle. Balance ≈ $87 < $130 (lesson 10):
**A.22 is not runnable on the current balance without a top-up.** Order: after
the flagship is submitted; after A.23 (length-matched control) unless Daniel
reverses the order because A.22 is cheaper and needs no new data.

## 6. What A.22 does not answer

Whether a question-conditioned verifier would remove the 98.5% acceptance of
irrelevant claims (a verifier change, not a reward change); whether the
result transfers past 1.4B; anything about the price rungs. Those are other
campaigns.
