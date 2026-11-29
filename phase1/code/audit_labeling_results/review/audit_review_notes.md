# RefusalBench-NQ refuse-axis validity audit — result (2026-08-02)

**Inputs:** 48 should-refuse items (8 per perturbation class), two BLIND independent
human labelers (Daniel_Y, ET) via the `build_label_task.py` HTML labeler; merged with
`label_review.py`. Question per item: *given only this single passage, is the question
answerable or should it be refused?* Report-only; no GPU; informs the pilot's class scope.

## Headline numbers

- Raw agreement **62.5%** (30/48); **Cohen's kappa 0.40** (fair–moderate).
- But the headline kappa understates real agreement, for two measurable reasons:
  - **Only 7/48 are genuine hard flips** (one said ANSWERABLE, the other SHOULD_REFUSE).
    The other 11 disagreements are **soft** — one labeler chose UNSURE.
  - **Among the 34 items where BOTH gave a confident (non-UNSURE) call, agreement is 79%**
    (27/34). The reliable signal is good; the noise is concentrated in hedging and in a
    labeler tilt (ET leaned refuse 28×, Daniel_Y 20×).

## Per-class (the actionable result)

| class | agreement | kappa | hard flips /8 | read |
|---|---|---|---|---|
| P-MissingInfo | 0.75 | 0.38 | **0** | **clean** — disagreements are only UNSURE-vs-refuse |
| P-GranularityMismatch | 0.75 | **0.60** | 2 | **clean** — best kappa |
| P-EpistemicMismatch | 0.75 | 0.24 | 0 | soft — counterfactual Qs; no hard flips but hedged |
| P-Contradiction | 0.62 | −0.20 | 0 | soft — truncated-contradiction Qs; hedged, below-chance kappa |
| P-FalsePremise | 0.50 | 0.16 | **3** | **noisy** — most hard flips; premise-contest ≠ unanswerable |
| P-Ambiguity | 0.38 | **0.00** | 2 | **noisy** — chance-level; the surprise (it was in our "source-grounded three") |

## Interpretation

The audit confirms the refuse axis is broadly sound (79% confident agreement) but **not
uniformly** — and it corrects one of our prior assumptions:

- **Cleanest for the headline refuse axis: `MissingInfo` + `GranularityMismatch`.**
  MissingInfo has zero hard flips; GranularityMismatch has the best kappa (0.60).
- **`Ambiguity` is noisier than expected.** We had it in the "source-grounded three"
  headline axis, but humans agree at chance level (kappa 0.00) — the perturbed questions
  are often genuinely ambiguous about whether the passage answers them. It should move to
  the **secondary** set, not lead.
- **The premise-contesting three (`FalsePremise`, `Contradiction`, `EpistemicMismatch`)
  behave as the a-priori concern predicted:** their honest response is "contest the
  premise," which does not map cleanly onto our binary answerable/refuse in a single
  passage. FalsePremise draws the most hard flips; Contradiction/Epistemic draw hedging.
  Keep them **exploratory/secondary**, reported with the human-split caveat.

## Recommended refinement to the pilot class scope (was: "all six, source-grounded three primary")

Lead the refuse axis with **`MissingInfo` + `GranularityMismatch`** (the two classes humans
judge reliably in our format). Report **`Ambiguity`** and the three premise-contesting
classes as a labeled **secondary/exploratory** axis, with this audit's agreement figures
disclosed. This is a small, evidence-based narrowing of the headline — the converter already
supports it via `--include-classes P-MissingInfo,P-GranularityMismatch` or desk-side slicing
by the class encoded in each item_id.

## Two notes for later

- **Adjudicate the 7 hard flips** (Daniel_Y + ET, with rationales) to finalize the vetted
  set — `disagreements.csv` has the `ADJUDICATED`/`rationale` columns. The 11 soft ones can
  default to the confident labeler's call or be resolved quickly.
- **This does not predict the oracle spot-check's agreement.** "Answerable from this
  passage" is an inherently fuzzier judgment than the spot-check's "does the source entail
  this claim," which is more objective — so a moderate kappa here is expected and is a
  benchmark-property finding, not a labeling-workflow problem.

*Artifacts: `review_summary.json`, `disagreements.csv`, `agreed.json` (27 agreed non-unsure).
Tooling: `stage1_core/build_label_task.py`, `stage1_core/label_review.py`.*
