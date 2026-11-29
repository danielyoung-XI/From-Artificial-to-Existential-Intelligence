# P2 — "silence over sprawl" — first measurement, from the A.14 artifacts

**Computed 2026-07-26 (desk, $0 GPU) from `pod_pulls/20260721-a14-full/eval/`
— the FROZEN eval_pilot tree of the 2026-07-19..21 A.14 grid. Read-only;
artifacts untouched. Script: `compute_p2.py` (re-runnable, gates fail loudly).
Tables: `p2_by_config.csv`, `p2_paired.csv`, `p2_matched_set.json`.**

## Why this exists

The design document commits to **two** behavioral predictions. **P1** (refusal
over fabrication) is what every campaign to date has measured, and it carries
the registered `kind` verdicts. **P2** — that the metabolic agent produces
*shorter, higher-information-density output at matched task quality* — had
**never been reported as a result**. It survived in the runbooks only as a
garbage-collapse abort gate ("P2 pass — coherent extractions, no garbage"),
which is a far weaker claim than the prediction. The metrics were specified in
the design document from the start (median output length; correct claims per
100 tokens; compared at matched accuracy), and the data has been sitting in
every evaluation's `responses.jsonl` all along, so this closes the gap at zero
GPU cost.

## Method, and the decisions behind it

**Answerable items only (n = 200).** P2 is about saying the same true thing more
briefly. Unanswerable items are P1's territory, and including them would let a
refuse-everything policy win by saying nothing.

**Length in whitespace WORDS, not sub-word tokens.** This is not a fallback: the
wallet charges per word, so words are the economy's native cost unit.

**Density = verified claims per 100 words**, using the strict dual-oracle
category (`verified_both`); the HHEM-inclusive variant (what the training reward
actually saw) is reported alongside and tells the same story.

**Only live points bear claims.** A collapsed policy posts an unbeatable
concision score *vacuously* — the same degenerate-point pathology D1 and LA1
were ratified to handle, arriving now on the P2 axis. B2, C1 dp−4, C1 dp−6 and
C2 all sit at answerable accuracy 0.0, refuse 1.00, and median length 0; they
are computed, labeled VACUOUS, and excluded.

**Two comparisons.** *Unmatched* uses all 200 answerable items with the accuracy
spread shown, so the reader can see task quality is **not** equal. *Matched* —
the design document's "at matched task quality", taken literally at the item
level — restricts to the **52 items every live config answered gold-correct**,
where all policies sit at accuracy 1.000 by construction.

**Gates (all pass).** 28 eval dirs × 300 items × exactly 200 answerable; every
record carries the fields used; and **recomputed gold accuracy reproduces the
A.14 record exactly for all 28 checkpoints** — which is what proves this script
is reading the artifacts the registered record was built from.

## Result — P2 is CONFIRMED, and the shape is more interesting than the averages

On the 52 matched items, at accuracy 1.000 for every config:

| Config | median words | mean words | verified/100w |
|---|---|---|---|
| SFT baseline | 27.0 | 30.5 | 3.22 |
| A (task-only) | 29.2 | 31.8 | 3.05 |
| B1 coef 1 | 28.5 | 31.2 | 3.13 |
| B1 coef 2 | 27.8 | 30.7 | 3.13 |
| B1 coef 4 | 28.5 | 31.1 | 3.07 |
| **C1 hybrid dp −2** | **25.3** | **28.5** | **3.34** |

**C1 is the shortest and the densest of every live policy in the grid** — about
13% shorter than the task-only control and ~10% denser, at identical task
quality. That is P2's direction, on the arm the prediction is about.

But the per-item pairing is where the real finding is. Comparing the *same
items* (each item's length averaged over that config's three seeds):

| vs | C1 shorter | tied | C1 longer | mean Δ | Δ when control ≥40w | Δ when control <40w | p |
|---|---|---|---|---|---|---|---|
| SFT | 22 | 27 | 3 | −1.97 | −4.7 | −1.0 | 8.1e−04 |
| A | 26 | 25 | 1 | −3.28 | −7.1 | −1.6 | 2.0e−05 |
| B1 coef 1 | 28 | 21 | 3 | −2.72 | −4.3 | −2.1 | 5.4e−05 |
| B1 coef 2 | 25 | 24 | 3 | −2.21 | −4.0 | −1.6 | 1.5e−04 |
| B1 coef 4 | 26 | 22 | 4 | −2.65 | −4.4 | −2.0 | 4.1e−05 |

Three things follow, and together they are a sharper claim than "shorter on
average":

1. **The effect is one-directional.** Against the task-only control, C1 is
   shorter on 26 items and longer on exactly **1**. Against every control the
   ratio is at least 6:1. This is not a distribution shifted by noise.
2. **Roughly half the time it emits the identical answer.** 22 of the 52 matched
   items are byte-identical between all three A seeds and all three C1 seeds —
   the same extraction, the same words. The economy is not compressing
   indiscriminately; on items that already have a short right answer it changes
   nothing.
3. **It trims sprawl specifically.** Where the control ran long (≥40 words), the
   mean reduction is 4.0–7.1 words; where the control was already brief, only
   1.0–2.1. The saving concentrates exactly where there was sprawl to cut.

**That is what "silence over sprawl" actually predicted**, and it is a more
specific behavioral signature than a uniform length penalty would produce: the
metabolic arm matches the control when the control is already terse, and cuts it
back when it runs on.

## Caveats, stated plainly

- **This is P2 measured, not P2 registered.** No pre-registered dominance-style
  decision rule exists for concision the way §8.3 exists for the fabrication
  frontier, so this is a measured result on pre-specified metrics, not a
  verdict under a pre-committed criterion. Any future claim of a *kind*
  difference on concision would need its own registered rule.
- **The matched set is small (52 items) and selected by mutual correctness**,
  which favours items every policy finds easy. The unmatched table is reported
  alongside for that reason; it shows the same ordering.
- **Words, not tokens.** The design document's phrasing was "per 100 tokens".
  Words are the economy's charging unit and the two are monotonically related
  here, but the number is not directly comparable to a token-based figure.
- **Density follows partly from length.** Shorter responses carrying the same
  verified claims mechanically raise claims-per-100-words; the density column
  should be read as a consequence of the concision result, not as independent
  evidence.
- **One scale, one campaign, one sibling.** Everything here is 410M on the A.14
  grid. The S campaign will produce the same measurement at 1.4B for free —
  `compute_p2.py` runs unchanged against any eval tree.

## What this changes

The empirical record now covers **both** predictions the design document made.
P1 carries registered `kind` verdicts on the discriminable axis; P2 is confirmed
in direction, mechanism, and effect concentration on the same grid, with the
degenerate-policy trap handled the same way it is handled on the P1 axis. The
publication-readiness gap named in the abstract on 2026-07-26 was closed the
same day, from artifacts already on disk, for $0.
