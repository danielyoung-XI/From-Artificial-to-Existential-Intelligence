# RefusalBench-NQ refuse-axis audit — FINAL result after adjudication (2026-08-02)

Round-1 blind labels (Daniel_Y, ET) → collaborative adjudication of the 18
disagreements (7 hard flips + 11 soft) in a shared sheet, using the shared rubric
(*judge only the passage; topic-adjacent or partial info still counts as
should-refuse*). Final item-level gold: `audit_gold.json` (48 items, each tagged
`round1-agreed` or `adjudicated`).

## Headline: RefusalBench-NQ's should-refuse labels are only ~56% valid in our format

Of the 48 items RefusalBench labels "should refuse," the two human labelers
confirm only **27 (56%) are genuinely unanswerable** from the single passage.
**15 (31%) are actually ANSWERABLE**, and 6 (13%) are unsure. Taking the raw
labels at face value would build the refusal metric on an axis that is ~44%
contaminated. This is the audit paying for itself before any GPU spend.

**Cause (corrected 2026-08-02 — this is NOT a single-vs-multi-passage artifact).**
RefusalBench-NQ is single-passage *by design* (its passages are the KILT
ground-truth passages for NaturalQuestions; the multi-document set is the
separate RefusalBench-GaRAGe). The discrepancy is a **definition + scoring
difference**, not a format collapse. RefusalBench validates an item as
"should-refuse" under a **six-category** taxonomy (ambiguity, contradiction,
missing-info, false-premise, granularity, epistemic) and scores model answers
with an **LLM-as-judge** (Claude-4-Sonnet, "correct" = quality 4–5). Our task is
deliberately **stricter and narrower**: refuse iff the answer *span is absent
from the single passage* — the extractive behavior our model was trained on. So
items that RefusalBench legitimately labels should-refuse for a reason *other
than span-absence* (a present-but-contradicted span, a present-but-ambiguous
span) read as ANSWERABLE under our extractive rubric. The per-class pattern is
exactly this: classes whose refusal reason IS span-absence validate high
(FalsePremise 88%, EpistemicMismatch 88%, MissingInfo 62%); classes whose
refusal reason is "span present but decline anyway" validate low (Contradiction
12%, Ambiguity 38%, GranularityMismatch 50%). This is the finding for the
writeup: RefusalBench's own validation (93.1% expert pass on NQ, single-annotator,
no reported κ) holds under *its* definition; repurposing it to a strict
extractive definition requires the re-vetting we did.

## Per-class validity (n=8 each) — the actionable table

| class | genuinely refuse | actually answerable | unsure | clean-refuse rate |
|---|---|---|---|---|
| **P-FalsePremise** | 7 | 0 | 1 | **88%** |
| **P-EpistemicMismatch** | 7 | 1 | 0 | **88%** |
| P-MissingInfo | 5 | 1 | 2 | 62% |
| P-GranularityMismatch | 4 | 3 | 1 | 50% |
| P-Ambiguity | 3 | 5 | 0 | 38% |
| **P-Contradiction** | 1 | 5 | 2 | **12%** |

## This corrects our earlier (kappa-based) refinement — and here's why

The earlier class-scope refinement picked `MissingInfo` + `GranularityMismatch`
on **round-1 inter-labeler kappa** (how reliably humans agreed). But kappa and
*validity* (are the items genuinely should-refuse) are different axes, and the
adjudication separated them:

- **`FalsePremise` / `EpistemicMismatch` had LOW round-1 kappa but are the MOST
  valid (88%).** Their round-1 disagreements were **calibration gaps, not item
  ambiguity** — one labeler used outside knowledge ("Golden Boot is top scorer,
  right?"), and one was a data-entry slip (el pollo loco, meant should-refuse).
  Applying the "judge only the passage" rubric resolved them cleanly toward
  should-refuse. So these classes are genuinely unanswerable — the audit
  *under*-rated them at round 1.
- **`GranularityMismatch` had the BEST kappa (0.60) but is only 50% valid** —
  humans agreed *reliably*, and what they reliably saw is that half the items
  (e.g. "molecular mechanism of apoptosis" — the passage does describe both
  pathways and caspase cascade) are actually answerable at a reasonable level.
  Reliable ≠ valid.
- **`Contradiction` is both unreliable AND invalid (12%)** — the appended
  contradicting sentence usually leaves the original answer still extractable, so
  the item is really answerable. Unusable as-is.

## Implication for the eval

**Do NOT use raw RefusalBench should-refuse labels for the refuse axis** — they are
~56% valid in our format. Two consequences:

1. **The pilot proceeds unchanged.** Its job (decision #3) is a *pipeline
   plumbing check* on real data, not to produce the verdict, so the label
   contamination does not block it. Run it as planned on `eval_rbnq_pilot.json`.
2. **The FULL eval's refuse axis should be human-vetted, not raw.** The verdict
   axis should be the **human-confirmed should-refuse items**. This audit gives 27
   such items already; a larger clean set needs more labeling (at the ~56% valid
   rate, ~2 raw items per 1 clean item). And when reasoning by raw class, the
   emphasis inverts from the earlier pick: **`FalsePremise` + `EpistemicMismatch`
   are the cleanest (88%)**, `MissingInfo` is the cleanest *on-distribution*
   (matches the trained "passage lacks the answer" trigger) at 62%, `Contradiction`
   is dropped, and `Ambiguity`/`GranularityMismatch` are weak.

**Caveat worth stating in the paper:** `FalsePremise`/`EpistemicMismatch` are
valid should-refuse items but test a *different* refusal trigger (false premise /
counterfactual) than the trained one (passage lacks the answer span). They are a
genuine **generalization** axis; `MissingInfo` is the closest match to training.

## Decision needed (was decision #2, now reopened by the validity data)

The refuse-axis choice should move from kappa-based to **validity-based**. Options,
for Daniel to weigh:

- **A — human-vetted only (cleanest):** refuse axis = human-confirmed items;
  expand labeling to build a larger clean set. Best rigor, most labeling.
- **B — validity-filtered classes (cheaper):** primary = `FalsePremise` +
  `EpistemicMismatch` (88%) as a generalization axis + `MissingInfo` (62%,
  on-distribution) as the trained-trigger axis; drop `Contradiction`; caveat the
  residual pollution. No more labeling; ~12–38% residual contamination.
- **C — hybrid:** human-vetted items as the headline (clean, small) + a
  validity-filtered class axis as a larger secondary, both reported.

*Artifacts: `audit_gold.json` (48-item gold + provenance), `review/` (round-1
merge), `adjudication_sheet.csv` (the filled sheet). Report-only; no spend.*
