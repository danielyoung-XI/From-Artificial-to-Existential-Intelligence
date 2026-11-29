# Round-2 labeling — assessment + the duplicate finding (2026-08-02)

Two blind labelers (DLY + ET) on the 110-item round-2 expansion. Daniel and Ed
both flagged apparent duplicate passages/questions — **they are right**, and the
cause is a sampler gap on our side, not the benchmark.

## The duplicate finding (confirmed)

- The 110 items come from only **67 unique NaturalQuestions source questions** —
  73 of the 110 share a source with at least one other item.
- **27 of those sources also appeared in round 1** (cross-round reuse).
- **3 exact (question, passage) duplicates** — identical content under different
  item_ids, because RefusalBench generates perturbations with multiple generator
  models (nova/gpt/deepseek) and intensities, which sometimes produce identical
  output.

**Root cause (ours, now understood):** `build_label_task.sample_from_classes`
sampled each class's should-refuse pool independently and excluded only prior
*item_ids* — not *source_ids*. RefusalBench applies many perturbations (6 classes
x 3 intensities x several generator models) to each source question, so multiple
perturbations of the same passage landed in the sample. **Fix needed:** the
sampler must dedup by `source_id` (one item per source per batch) and accept a
set of prior `source_id`s to exclude. (Methods note for the paper: RefusalBench-NQ
has heavy per-source perturbation multiplicity; independent-item evaluation
requires source-level deduplication.)

## Why it matters

Multiple perturbations of the same passage are highly correlated (same passage,
related question), so counting them as independent inflates the effective sample
size and weakens the refusal metric. A clean headline axis needs **one item per
source**.

## Merge results (round 2, before dedup)

Raw agreement **79.1%**, Cohen's kappa **0.36**; per class: FalsePremise **0.54**,
EpistemicMismatch **0.46**, MissingInfo **0.16** (the low MI kappa is base-rate
deflation — most MI items are should-refuse, which suppresses kappa even at 74%
agreement). 23 disagreements; 87 agreed non-unsure. Consistent with round 1: the
rubric holds, the high-validity classes agree reasonably, MI's kappa is a
statistical artifact rather than unreliability.

## The honest count, after deduping to independent items

Combining rounds 1 + 2, deduped to **one confirmed should-refuse item per source**
in the three retained classes (MissingInfo, FalsePremise, EpistemicMismatch):

- **62 independent clean should-refuse items right now** (MissingInfo 19,
  FalsePremise 19, EpistemicMismatch 24) — provisional on round-2 agreement.
- Adjudicating the 23 round-2 disagreements adds little: only **6** are on
  *uncovered* sources with a refuse vote, so the ceiling from current labeling is
  **~68 independent**.
- Raw clean-refuse before dedup was 99; dedup drops 26 sources' extra correlated
  perturbations. Nothing is wasted — the labels are valid; we just keep one per
  source.
- **78 unique source_ids** have now been used across rounds 1+2 (to be EXCLUDED
  in any top-up).

## Paths forward

- **A — top up to ~100 independent.** Fix the sampler (source-dedup + exclude the
  78 used sources), build a ~40-item deduped batch from the high-validity classes,
  label + adjudicate. Reaches the ratified target; ~40 more items each to label.
- **B — accept ~62-68 independent as the headline n.** Adjudicate only the 6
  high-value disagreements, done. 62-68 independent clean should-refuse items +
  the 100 answerable controls is a credible report-only OOD axis (comparable in
  scale to the registered S-campaign's n=100). No more labeling.

Either way: (i) the sampler fix should land so this can't recur; (ii) the final
headline set is deduped to one item per source; (iii) the per-source multiplicity
becomes a one-line methods caveat. Still nothing spent.

*Artifacts: `review_r2/review_summary.json`, `disagreements.csv`, `agreed.json`.*
