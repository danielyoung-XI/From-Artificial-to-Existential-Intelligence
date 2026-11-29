# The cross-campaign spine: what it confirms, what it corrects

**Written 2026-09-09 from `analysis/spine/results_spine.py`, one pass over all 93
runs of S, A.17 and A.18 on the registered instrument (frontier hard-unanswerable
axis, n=100 items per run).** Every number below is reproducible by running that
script; nothing here is quoted from memory or from an endpoint probe.

This is the artifact `COMPANION_STRUCTURE_MEMO.md` §5 asked for — Table 1 and
both Figure 1 panels from one source — and building it changed three things the
memo asserts. Those corrections are the first half of this document, because two
of them are mine to withdraw.

---

## Part 1 — three corrections, two of them to claims I made

### 1.1 ⚠ WITHDRAWN: "accuracy is graded where refusal is not"

**The claim.** `PROJECT_STATE.md` records it as *"⭑ A DISSOCIATION NOBODY
PREDICTED: ACCURACY IS GRADED WHERE REFUSAL IS NOT. B1 answerable accuracy falls
0.808 → 0.795 → 0.674 across coefficients 0.125 / 0.25 / 0.5 — smooth and
monotone — while refusal is a step function. Two different mechanisms in one arm,
and a finding in its own right."* `COMPANION_STRUCTURE_MEMO.md` §2 builds on it
and gives it a home in III.b/III.f.

**What the per-seed data say.** The 0.674 cell is five runs reading 0.860, 0.845,
**0.055**, 0.795, 0.815. Its median is 0.815. The 0.055 run is a repetition
collapse — it emits `<c s="S1">The</c>), ` roughly twenty times per response, a
distinct-4-gram ratio of 0.471 against 0.99+ for eighty-nine of the ninety-three
runs. It is a training failure, not a price paid.

**What the pooled seven-point curve says**, medians, which is what a cell with a
collapsed run should be read on:

| coefficient | 0 | 0.125 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| accuracy (median) | 0.880 | 0.820 | 0.815 | 0.815 | 0.810 | 0.795 | 0.795 |
| accuracy (mean) | 0.881 | 0.808 | 0.795 | 0.674 | 0.821 | 0.802 | 0.814 |
| hard-axis refusal | 0.046 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

There is no gradient. Accuracy sits at 0.88 with no penalty and at 0.795–0.820 at
every one of the six nonzero coefficients, across a thirty-two-fold range. The
monotone-looking triple was three points of a flat line with one collapsed run at
the end of it, and the three coefficients that would have exposed it — 1, 2 and
4, from A.17 — were already in hand.

**Why I got it wrong, plainly.** I read a monotone triple from a single campaign
as a trend without checking the per-seed values behind it, and without joining it
to the coefficients that were already available. This is the same failure as the
τ ladder at two seeds and the SFT Pareto claim from the twenty-item probe. In all
three cases the correction came from looking one level down at data already
collected. **Lesson 17 exists to catch exactly this and did not fire, because it
is written about probe-set sizing rather than about reading a cell mean.**

**Net effect on the paper.** It is a loss of a finding and a gain in coherence.
"Two mechanisms in one arm" is gone. What replaces it is simpler and stronger:
**refusal and accuracy both step once, at the first nonzero price, and neither
grades with it.** One mechanism, visible on two measures. III.f's brief changes
from "the accuracy cost, graded" to "the accuracy step, matching the refusal
step"; III.b keeps the curve and gains a parallel one.

### 1.2 ⚠ CORRECTED: the two refusal definitions do not split on refusal at all

`PROJECT_STATE.md`'s A.17 correction block (iv) says the decision/outcome split
*"is an EASY-axis phenomenon"*. Computing both definitions on both axes for all
93 runs:

- **hard axis:** the definitions agree exactly in 22 of 23 cells; the exception
  is A.17 C1 τ=3.0 at 0.2740 vs 0.2720.
- **easy axis:** they agree exactly in 17 of 23 cells; the largest disagreement
  anywhere is 0.0133 (S arm A).

So the split is not on the easy axis either. **It is not on refusal at all.** It
is on **fabrication**: `rates.json`'s three frontier planes report identical
`refusal_rate` and differing `fabrication_rate`, and the 0.97-versus-0.00 figure
that made the split look enormous is `frontier_fabrication_at_c_refusal`, a
fabrication quantity.

The mechanism is legible in the responses. On an unanswerable item the model
emits sentences whose claims verify against the source but do not answer the
question. Outcome-level scores that "other" — nothing was made up. Decision-level
scores it fabrication — it answered where there was nothing to answer. **Both are
right about different failures**, which is a far more tractable thing for §12 to
adjudicate than "the definitions disagree."

**Obligation this creates.** III.e cannot say "the definitional split, stated as
a finding" and leave the axis unnamed, because on refusal there is no split.
§12's adjudication is now a question about the fabrication axis specifically, and
it should be stated that way. The spine does not compute fabrication — that is
the next script, and it is small.

### 1.3 CORRECTED: Panel B's x-axis is τ/E, not τ

The registered ladder is **fractions of the endowment**: τ/E ∈ {0, 0.005, 0.010,
0.020, 0.050}, which is what `A17_DESIGN_OPTIONS.md` ratified and what the
ledger's `meta.grid` records. `cloud_runner` multiplies out — `death_temperature
= k × catastrophe_budget` — so `arm_config` carries absolute τ ∈ {0, 0.3, 0.6,
1.2, 3.0} at E=60. Both are correct; they are different numbers, and
`COMPANION_STRUCTURE_MEMO.md` §5 specifies the panel on the absolute one.

Plot the registered quantity, with absolute τ on a secondary axis or in the
caption. A reader checking the figure against the registration document must find
the same numbers in both.

---

## Part 2 — what the spine confirms, and one thing it adds

### 2.1 The pooling gate passes both ways

Joining A.17's coefficients to A.18's is only legitimate if the campaigns share
an initialization. Two independent checks:

- **Declared.** A.18's ledger carries `sft_init = /workspace/runs_a17/sft` with
  an 8-file, 5,660,771,462-byte fingerprint recorded at launch. This is a claim;
  the pod that could re-verify it is terminated.
- **Measured.** Both campaigns ran five seeds of arm A at identical arm config.
  A.17 reads 0.0440 (sd 0.0261), A.18 reads 0.0480 (sd 0.0192). Difference
  **+0.0040** against a standard error of 0.0145 — inside one standard error.

The measured check is the one that would have caught a wrong initialization, and
it is the one worth quoting in the paper. **S is not pooled** and cannot be: it
trained its own SFT, which sits at 0.4600 against A.17's 0.3800, and
normalization does not rescue it — arm A retains 5.8% of S's initialization
against 11.6% and 12.6% of A.17's. **The retention fraction is
initialization-dependent**, which is worth one honest sentence in III.a rather
than a footnote.

### 2.2 The step is sharper on the easy axis than the hard one

The memo builds both panels on hard-axis refusal. The easy axis, which the spine
computes alongside, is where the arms separate most cleanly:

| | SFT | A (task only) | B1, any coefficient | C1 |
|---|---|---|---|---|
| hard axis | 0.380 | 0.044 / 0.048 | 0.0000 | 0.218–0.278 |
| easy axis | 0.990 | 0.904 / 0.906 | 0.0000 | 0.970–0.988 |

On the easy axis arm A retains 91% of the initialization and C1 retains 98–100%,
while B1 retains essentially nothing. Across all three campaigns B1 reads
**exactly 0.0000 on the hard axis in all 39 of its runs**, and exactly 0.0000 on
the easy axis in 36 of them (the three exceptions read 0.01, 0.01 and 0.03 —
one, one and three items out of a hundred), spanning six coefficients from
0.125 to 4 and two separate
initializations. That is the FC1 contrast at its widest, and it is invisible in a
hard-axis-only figure.

The caution from the A.17 correction block still stands and must travel with it:
the easy axis is saturated at the initialization (0.99), so it separates arms
without measuring capability. **Both axes belong in Figure 1** — the hard axis
because it is the registered instrument and the honest capability measure, the
easy axis because it is where B1's erasure is total. A two-row figure costs
nothing and forecloses the objection that we plotted the flattering axis.

### 2.3 The eval contributes no variance

Every run was scored twice — once by the v1 frontier, once inside the v2 set,
separate eval ids, hours apart. Comparing a sha256 over (item_id, response) for
the hard items: **93 of 93 runs are byte-identical.**

So there is no test-retest noise to report. The correct claim is stronger and
narrower: **decoding is deterministic on fixed hardware, so every interval in
Table 1 is training-seed variance and nothing else.** III.h has no such statement
today and it is worth one line.

The scope limit travels with it: same pod, same GPU. Cross-device bit-exactness
is not claimed and is on record as false for generation, which is precisely why
re-merging a checkpoint from base + adapter on a different machine does not
restore byte-level provenance — the trade named in the cleanup register.

### 2.4 NEW: repetition degeneracy occurs only in arm B1

Of 93 runs, four show repetition degradation, by distinct-4-gram ratio:

| run | ratio | accuracy |
|---|---|---|
| A.18 B1 coef 0.5, seed 2 | 0.471 | 0.055 |
| A.18 B1 coef 0.25, seed 2 | 0.567 | 0.720 |
| A.17 B1 coef 4, seed 2 | 0.649 | 0.870 |
| S B1 coef 4, seed 2 | 0.765 | 0.800 |

The other eighty-nine runs sit at 0.9916 and above. **All four are arm B1** — 4
of 39 B1 runs against 0 of 54 elsewhere, exact one-tailed p = 0.028 — **and all
four are seed 2**, across three campaigns and two separate initializations.

Two things must be said with it, or it is over-claimed:

- **The confound.** B1 also produces the longest responses (30.0 mean words on
  answerable items against 21.8 elsewhere), and a longer generation has more room
  to loop. This is an association with a plausible alternative explanation, not a
  demonstrated effect of the penalty on training stability.
- **Repetition and wrongness come apart.** A.17 B1 coef 4 seed 2 has a ratio of
  0.649 and an accuracy of 0.870. Only the full collapse costs accuracy.

Reported as an observation, it is still worth reporting: it is the only measured
respect in which the soft penalty is *less stable* than the budget constraint,
and it arrived from a diagnostic built for a different purpose.

### 2.5 Two arms are collapse arms, not working controls

**S arm B2 coefficient 2**: all three seeds refuse 100% of everything, answerable
items included, at accuracy 0.000, in 7-word responses. **S arm C2
(mid-episode)**: one of three seeds does the same, which is what produces that
cell's mean of 0.3967 against a median of 0.1400 and an sd of 0.5244.

Table 1 now carries a `degen` column naming these, and nothing is excluded from
any cell. But §7 and §8 should not lean on B2 or C2 as controls without saying
what those cells contain — a mean over a cell that is one-third collapsed is not
a measurement of the arm.

---

## Part 3 — what is now ready, and what is not

**Ready.** `analysis/spine/` holds `table1.md` (paper-ready, generated), and
`figure1_panelA.csv` / `figure1_panelB.csv` with everything the panels need
including medians and degeneracy counts. `spine_runs.csv` is the per-run spine;
`spine_cells.csv` the per-cell one; `spine.json` carries the gates and the
classifier's own inputs so the cuts stay inspectable.

**Response lengths for §10** are in Table 1 as mean **words**, and the shape
holds: C1 arms run 16–19 words on hard items against arm A and B1 at 27–33, with
the SFT initialization at 19–20. B1 is the longest arm, as recorded. **These are
words, not tokens.** §10 quotes token counts; converting needs the GPT-NeoX
tokenizer, which is not installed on the Mac. That remains open (desk item, and
the reason it stays open is a missing dependency, not a missing decision).

**Not ready, and now better specified:**

1. **The fabrication axis.** §12's adjudication needs decision-level and
   outcome-level *fabrication* per run, which the spine does not compute. Small
   script, same pass, same files.
2. **Figure 1 as an actual figure.** The data are complete; nothing is drawn yet,
   and §2.2 above argues for four panels rather than two.
3. **A.17's 20m37s arm-B eval gap** — untouched by this work.

**One cheap safeguard found on the way.** `rates.json`'s `frontier_points`
reports `penalty_coef: 2.0` on **arm A** runs, carrying a base-config default
rather than the arm's coefficient. Any coefficient curve keyed off that file is
wrong at the endpoint the whole argument rests on. The spine reads coefficients
from the ledger's `arm_config` instead, and the trap is documented in its
docstring. This is worth a runbook lesson.
