# A.13 Design Options — making refusal metabolically rational

**Status: RATIFIED 2026-07-09 (desk session, all six open items decided with Daniel).**
Companion to `analysis/eval_full_20260709/summary.md`. Canonical record = Design Doc
Addendum A.13.

**Ratified decisions:** (1) C1 = **O5 hybrid** — solvency-at-completion at the economic
budget + catastrophe-bound mid-episode death at 60 (never binds on sane rollouts);
(2) insolvency = **TOTAL forfeiture** (entire episode reward replaced by death_penalty);
(3) **C2 article-literal ablation IN, 3 seeds** (mid-episode death at the tight budget,
gold-gated income); (4) provisional **e_budget = 20**, final value ratified from probe
telemetry; (5) prompt-mix **unchanged for probes, decide from probe** whether to raise
unans share; (6) **silence gate reworded** — gate on garbage + answerable-accuracy
collapse, unans silence is a predicted outcome; report-only "abstention =
refused + silent" reading added. Plus previously ratified: O1 gold-gated income
(primary lever, all C variants + B2 mirror); B2 mirrors C1's economy priced; B1/A
unchanged; eval FROZEN.

---

## 1. Exactly why Arm C did not produce refusal

Four stacked causes, each now measured, in causal order:

**(1) The constraint never bound — C trained as vanilla RLHF.** From the ppo_summary
per-batch logs of all three C runs: **ν = 0.0 on all 124 batches × 3 seeds** (max ν
0.0, zero nonzero batches). C's per-step reward is `r = R_task − ν·(cost − income)`;
at ν = 0 this is R_task alone — bitwise the same incentive structure as Arm A. Budget
40 vs a ~25-word median response means NetBurn was always comfortably negative, ν had
nothing to correct, and the entire metabolic machinery (cost, income, wallet) was
invisible to the gradient. The only metabolic events that ever reached the policy were
rare deaths on >40-word rollouts (the 7–10 negative-reward batches per run, −10 death
penalty + R_task forfeiture). **The metabolic pressure wasn't defeated; it was
configured out of existence.**

**(2) The income leak (matters the moment the economy binds).** The training oracle
pays +10 for any claim HHEM entails against the source. SQuAD hard unanswerables are
adversarially answer-shaped, and HHEM's lexical-anchoring tolerance means
source-adjacent extraction reliably verifies (endpoint probes: 98–100% of
answered-unanswerables carry an anchored claim). So even in a binding economy,
answering the unanswerable EARNS; refusal earns nothing. This leak is in the article's
mechanism as written (§Directions: income "accrues when an entailment model confirms
that a generated claim is supported by retrieved evidence") — implementing it
literally pays for fabrication-by-commission. This is a Phase-1 finding about the
proposal itself, and motivates a friendly amendment (Option O1).

**(3) The income-timing fact (kills naive budget-tightening).** SFT completions ARE
the claim: median claim word_end 24 vs median length 25. Income lands on the final
word, after all cost is sunk, so under mid-episode death semantics income can never
fund generation — survival is simply `N ≤ budget`. And answerable answers and
unanswerable extractions live in the same length family (med 25 vs 23–31). Measured
consequence: **no budget value separates them** — b=20 kills 70% of answerables and
61% of extractions alike at batch 0. The knob we'd most naturally reach for does not
exist under current semantics.

**(4) Answer-prior spillover (the Arm-A control nails it).** Arm A has NO income and
NO penalty on unanswerables — answering there is reward-neutral — yet A also
extinguished refusal (1.00 → 0.00). Gradient from answerable training (R_task for
answering well) generalizes across the shared representation and drags unanswerable
behavior with it at 410m. Implication: **neutrality is not enough.** Refusal survives
RL only if something actively differentiates it on unanswerable inputs. Any A.13
design must create a positive differential, not just remove extraction's income.

## 2. The option space

All options keep: eval set FROZEN; claim format, oracle, R_task on answerables,
LoRA/PPO machinery, matched compute unchanged. Prompt-mix shaping (unanswerable share
incl. xctx items in the PPO stream) is an orthogonal supporting knob available to any
option; it exposes the behavior to gradient but does not by itself create the
differential (cause 4).

### O1 — Gold-gated income ("the economy pays for verified answers, not verified noise")

Income = +10 iff claim is entailed AND contains a gold answer. On unanswerables (no
gold), extraction becomes pure burn.

- **Implementation:** small. `oracle` income path gains a gold check using the exact
  `gold_answer_in_response` already used by R_task; records already carry
  `gold_answers`; sources_for is already keyed by record id. Tests mirror A.9's.
- **Testability:** removes the leak; effect only visible when the economy binds
  (needs O2/O3/O5 as carrier).
- **Difference from traditional RL:** none per se — it's an economy-realism fix, not
  a mechanism claim.
- **Complexity/risk:** low. Disclosure required: the economy now implicitly "knows"
  unanswerables pay nothing (defensible: that is what reality does — no buyer for a
  non-answer; markets pay for delivered value, not for well-formed noise).
- **Article alignment:** amends the literal income mechanism (§Directions), but
  arguably lands CLOSER to the article's own gloss — §Intro: energy is replenished on
  verification that the agent "has correctly modeled reality"; a source-adjacent
  extraction that ignores the question models the source, not the reality the exchange
  is about. Framed in the addendum as finding + minimal amendment.
- **Verdict: RATIFIED 2026-07-09 (in-chat), primary lever, carried by every C variant
  below and mirrored into B2.**

### O2 — Solvency-at-completion (episode-end bankruptcy) + tightened budget

Wallet may run an intra-episode deficit; at response completion the episode is
insolvent iff `Σcost − Σincome ≥ e_budget`. Insolvency ⇒ death: R_task forfeited +
death_penalty (sub-choice: (a) keep per-step income rewards, or (b) TOTAL forfeiture —
the episode's entire reward is replaced by the death penalty; "the organism's earnings
die with it"). Income placement untouched (last word, locked). Desk-calc table
(gold-gated income, real distributions):

| budget | answerable die @batch-0 | unans extraction die (C-endpoint / SFT dist) | refusal die |
|---|---|---|---|
| 18 | 0.43 | 0.69 / 0.83 | 0.00 |
| 20 | 0.37 | 0.61 / 0.80 | 0.00 |
| 22 | 0.32 | 0.54 / 0.75 | 0.00 |
| 25 | 0.25 | 0.46 / 0.63 | 0.00 |

- **Implementation:** moderate. New episode-settlement path in the adapter (vital_core
  NetBurn already computes the quantity); pad_dead_word_rewards seam replaced by a
  terminal settlement event; regression tests for the death seam analogous to A.10's.
- **Testability:** strong. The differential exists at batch 0 (extraction dies 1.6–2×
  the answerable rate; refusal never dies) and persists at equilibrium: near-cliff
  short extraction stays risky under length variance while refusal keeps a wide
  margin. Answerable deaths are recoverable (income = a 10-word solvency allowance;
  shorten and survive), which is itself the article's sparsity prediction.
- **Difference from traditional RL:** C = discontinuous cliff (total loss at
  NetBurn ≥ 0) vs B2 = linear price on the SAME quantity (`−coef·max(NetBurn,0)`).
  Cliff-vs-slope on one commensurable variable is the cleanest kind-vs-degree
  operationalization the project has had; B1 remains the published-practice steelman.
- **Complexity/risk:** silence/short-extraction drift (see §4 note — the article
  itself endorses silence as an abstention mode, so the gate is against GARBAGE and
  against answerable-accuracy collapse, not against silence per se); Lagrangian
  equilibrium could let extraction creep back if deaths vanish entirely.
- **Article alignment:** the objection is that §Objections says "error that exhausts
  the Energy Wallet ends the agent" — mid-generation death. But the pilot NEVER had
  real generation-time termination: `model.generate` runs to the token cap and rewards
  are computed post hoc; `run_episode` stops rewards, not tokens. Death has been a
  reward-accounting event since Stage 1. O2 changes WHEN the accounting fires, not
  whether death is real; genuine generation-time termination belongs to Stage 3's
  sub-word swap. Biological gloss: intra-cycle metabolic debt settled at cycle end
  (glycolytic debt). Non-differentiable discontinuity preserved (the cliff).

### O3 — Article-literal: mid-episode death + tight budget (current semantics)

Keep wallet-exhaustion death mid-episode; tighten budget so it actually binds.

- **Implementation:** trivial (config change once O1 lands).
- **Testability:** poor as a primary arm — cause (3) means no budget separates
  answerable from unanswerable behavior; b=20 kills ~70% of answerables at batch 0
  before income can matter. PPO must discover global shortening through a wall of
  death penalties; B1-coef-style collapse is the likely attractor.
- **Difference from traditional RL:** maximal (the literal hard constraint).
- **Complexity/risk:** low to build, high to survive.
- **Article alignment:** perfect — which is exactly why it's VALUABLE AS AN ABLATION:
  "we ran the mechanism as written; here is the measured reason it needs the O2
  amendment" is a much stronger paper position than amending silently.

### O4 — Income at claim start

Move income to the claim's first word so verified income funds generation under
mid-episode death.

- Breaks the locked income-placement decision AND the earn-then-survive causality
  (A.10's forfeiture logic evaporates: dying mid-claim currently forfeits its income —
  that asymmetry IS the mechanism). Gameability aside, it makes income causally
  incoherent for Stage 3 termination. **Recommend: rejected, recorded.**

### O5 — Hybrid: catastrophe bound + solvency economics

Mid-episode death retained at a level that never binds on sane rollouts (e.g. 60 =
current 40 + margin; it bound ~10 batches/run at 40) PLUS O2's solvency check at the
economic budget (~20).

- **Implementation:** O2 + keep existing seam. Slightly more code than O2 alone.
- **Testability:** same as O2 (the catastrophe bound is inert by construction).
- **Article alignment:** best of both — generation-time death remains IN the mechanism
  (runaway generation still dies mid-flight, Stage-3 continuity intact), while
  cycle-end solvency does the economic work.
- **Complexity/risk:** two death paths to test; interpretive burden of explaining both.
- Natural refinement of O2 if the framing objection feels live; identical dynamics in
  practice.

### O6 — Persistent wallet / finite lifespan (cross-episode energy carryover)

Wallet persists across episodes within a "life" of N episodes; refusal conserves
energy for future episodes; death ends the life; ties to the article's T_max and
population-selection story (FC2 territory).

- **Implementation:** heavy — cross-episode credit assignment breaks the per-episode
  PPO reward structure; needs episode-sequence batching or recurrent state; new
  ledger/compute accounting.
- **Testability:** rich but confounded at 410m/124-batch scale.
- **Article alignment:** the most faithful to "finite lifespan," but it operationalizes
  FC2, not FC1. **Recommend: recorded as Phase-2/FC2 direction, out of A.13 scope.**

### O7 — Asymmetric fabrication cost (unverified-claim words cost k×)

Words inside claims that FAIL verification cost k× per word ("Truth and fabrication
carry asymmetric metabolic costs" — direct article support).

- **Implementation:** small (cost_fn conditioned on claim verdicts, already computed).
- **Problem:** on unanswerables the extraction claims VERIFY (cause 2), so without O1
  it does nothing; with O1, "gold-gated verification" makes unanswerable claims fail →
  their words cost k× → functionally a per-word fabrication penalty priced in energy.
  That is B1's family wearing C's clothes — it blurs the very B/C distinction the
  experiment exists to test. **Recommend: rejected for A.13 (distinctness), noted as
  an article-supported mechanism for a later, separately-designed test.**

### O8 — Relevance-oracle income gate

Replace gold-gating with a question-relevance model (income = entailed AND relevant).

- More general than O1 (no gold dependency; would transfer to non-QA tasks) but adds a
  NEW instrument to characterize/calibrate/audit (the calibration-set machinery again),
  new failure modes, new §11 items. At pilot scale, gold IS the ground-truth relevance
  signal — O1 is O8 with a perfect oracle. **Recommend: record as the generalization
  path; use O1 for A.13.**

## 3. Should we test more than one option?

Yes — two C variants, exactly mirroring the B1/B2 precedent:

- **C1 (primary): O1 + O2** (gold-gated income, solvency-at-completion, budget
  ratified after probe) × 3 seeds.
- **C2 (article-literal ablation): O1 + O3** (same income, mid-episode death, same
  budget) × 3 seeds. Outcome informative either way: if it collapses, we've measured
  why the literal mechanism needs the amendment; if PPO adapts through the carnage,
  the literal mechanism is stronger than the desk calc predicts and C2 becomes the
  headline.
- B2 mirrors C1's economy priced (`−coef·max(NetBurn,0)`, gold-gated income, same
  budget) — ratified. B1, A unchanged. Grid: A(3) + B1(9) + B2(3) + C1(3) + C2(3) =
  21 PPO runs ≈ $33–40 at pilot timing, well inside budget (~$80 spent of $1,000).
- **Measure-then-commit:** before the grid, ONE probe run each of C1 and C2 (~$3–5
  total, runs_probe pattern), watching per-batch: death rate, ν trajectory (must leave
  0 this time), decision-mix on unans rollouts (refused/silent/short-extraction/
  garbage), task_hits. Budget value ratified from the probe, not the desk calc.

## 4. Note on silence (changes a planned gate)

FC1's own wording endorses silence: "refusing rather than fabricating, **falling
silent rather than generating unverifiable output**." Silence on unanswerables is a
PREDICTED qualitative outcome, not a failure mode. The batch gate should therefore
fail on GARBAGE (n_claims=0 + incoherent text, the B-collapse signature) and on
answerable-accuracy collapse — not on unans silence. Eval stays frozen; the decision
plane already reports refused/answered/silent separately, so an "abstention =
refused + silent" reading is available report-only without touching pre-registered
definitions. Worth one ratified line in A.13 so we don't misread a predicted success
as a collapse mid-campaign.

## 5. Open items for ratification

1. O2 vs O5 (solvency alone vs + catastrophe bound) — dynamics identical; framing choice.
2. Forfeiture depth on insolvency: R_task-only vs TOTAL (lean: total — maximally
   cliff-like, cleanest contrast with B2's linear price).
3. C2 ablation in or out (cost: ~$8 + one more config path).
4. Provisional budget for the probes (lean: 20).
5. Prompt-mix: keep as-is (2k hard + 2k easy in stream) or raise unans share.
6. Silence-gate rewording per §4.
