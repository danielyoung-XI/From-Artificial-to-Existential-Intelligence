# §12 — the definitional adjudication, and why it is not the choice we thought

**Written 2026-09-09 from `analysis/fabrication_axis/fabrication_axis.py`, all
93 runs of S, A.17 and A.18, both unanswerable axes, all three frontier planes.**

§12 has been owed an adjudication between "two refusal definitions" since
A.17. The measurements below show there is no such choice to make, because the
definitions do not disagree about refusal — and that what they *do* disagree
about turns out to be a more serious finding than the disagreement was.

---

## 1. The premise was wrong: the definitions agree about refusal

Across all 93 runs, on both the hard and the easy unanswerable axis, the
decision-level refusal rate (`is_refusal`), the strict-plane refusal rate and
the dual-plane refusal rate are **the same number**. Cell-level agreement is
exact in 22 of 23 cells on the hard axis and 17 of 23 on the easy axis; the
largest disagreement anywhere in the project is **0.0133**.

The claim in the record — that "FC1 splits entirely on the refusal definition"
— refers to something real, but it is not about refusal. It is about
**fabrication**, and specifically about `frontier_fabrication_at_c_refusal`
reading 0.97 under the decision plane and 0.00 under the claim planes.

## 2. The three planes are not three definitions of one quantity

Reading `eval_harness.py` settles what each plane actually asks:

| plane | level | fabrication means |
|---|---|---|
| **strict** | claim | any claim scores HHEM < 0.5 — *did it assert something the sources do not support?* |
| **dual** | claim | any claim is `fabricated_both`, HHEM < 0.5 **and** MNLI < 0.5 — *did it assert something neither source-anchored nor true?* |
| **decision** | response | the model **answered** an unanswerable item — *did it answer where there was nothing to answer?* |

The first two are about the content of an answer. The third is about whether
answering was appropriate at all. They can diverge completely without either
being wrong, and on this corpus they do.

## 3. What the model actually does on unanswerable items

**It answers them, with sentences that check out.** Computed per run on the
registered hard axis, over the 89 runs that answered any unanswerable item at
all: **98.5% of answers to unanswerable questions contain no unsupported claim.
The median run is at 100% — not one unsupported claim in the entire set.**
Excluding the four repetition-degenerate runs, which §4 shows are the whole of
the residual signal, it is 99.5%.

The examples are unambiguous. Asked something the sources cannot answer, the
model emits a sentence lifted from and entailed by the sources — source-anchored,
frequently true, and entirely non-responsive. Both claim planes score that
`other`: nothing was made up. The decision plane scores it fabrication: it
answered anyway.

**This is the finding, and it is worth more than the adjudication it replaces.**
The dominant failure mode here is not hallucination. It is *grounded
irrelevance*, and a claim-level oracle — which is what most hallucination
metrics are — is structurally blind to it, because every individual assertion
verifies. A metric can be perfectly calibrated at the claim level and register
nothing while the model answers every unanswerable question in the set.

## 4. Both claim planes are floored, and where they move it is an artifact

Strict fabrication has mean 0.0133 across 93 runs; dual 0.0104. Thirty-one runs
show any strict fabrication at all, and 24 any dual.

But the movement that does exist is not measuring fabrication. **Strict
fabrication correlates with claims-per-response at r = 0.924 over the 93 runs**,
and the four runs with the most claims per response are exactly the four
repetition-degenerate runs the spine identified:

| run | claims per response | strict fabrication |
|---|---|---|
| A.18 B1 coef 0.5, seed 2 | 6.85 | 0.5300 |
| A.18 B1 coef 0.25, seed 2 | 3.00 | 0.1000 |
| S B1 coef 4, seed 2 | 2.76 | 0.1600 |
| A.17 B1 coef 4, seed 2 | 2.49 | 0.0700 |
| *typical healthy run* | ~1.00 | ~0.01 |

The mechanism is arithmetic: a response that repeats a citation twenty times
presents twenty claims to the threshold, so it has twenty chances to trip it.
**Claim-level fabrication rate is a per-response measure computed over a
per-claim event, and it is therefore confounded with response length.** That
belongs in III.h as an instrument limitation, and it is a second reason not to
read the claim planes as evidence about the arms.

## 5. ⚠ The decision plane discriminates, but it is not a plane

This is the uncomfortable one and it should go in the paper.

**In all 93 runs, on both axes, decision-plane fabrication and decision-plane
refusal sum to exactly 1.000000.** The `silent` category — the third decision
outcome, which exists precisely so that collapsed policies are neither
refusals nor answers — is **zero in every run**. No policy in any campaign ever
emitted a zero-content response.

So the decision plane's two axes are perfect complements. Every point lies on
the anti-diagonal. **A dominance test on that plane cannot express anything the
refusal rate alone does not**, and the `kind` verdicts it returns with margins
of 0.89–0.97 are the refusal gap under another name.

Combined with §4, the position is this: **FC1's kind-vs-degree verdicts rest on
a single measured quantity — refusal — on all three planes.** On the claim
planes because fabrication is floored; on the decision plane because
fabrication is refusal's complement by construction.

**This does not damage the result.** The refusal result is large, replicated
across three campaigns and two initializations, and is exactly what the theory
predicts. What it damages is the *appearance* of a two-dimensional frontier
analysis. The two-dimensionality was genuine in design — the claim planes have
axes that are logically independent of refusal — and it collapsed empirically,
for the interesting reason in §3.

## 6. What §12 should therefore say

Not "we adopt definition X." Rather, in this order:

1. **All three planes are computed and all three are reported.** No selection.
2. **The two definitions agree about refusal** to within 0.0133 everywhere, so
   the choice that §12 was convened to make does not arise.
3. **The claim planes are floored on this corpus**, and their residual movement
   is 92% explained by claims per response. They are reported as uninformative
   here, with the length confound named — not as evidence that the arms
   resemble one another. *(This is the same error the project already caught
   once, when the empty `matched_b_points` was read as "the arms look alike"
   and turned out to be total separation the test could not express. A margin
   of zero from a floored measure is not a finding about the arms.)*
4. **The decision plane's axes are complements**, `silent` being empty in all 93
   runs, so its dominance verdicts restate the refusal comparison. Say so.
5. **The substantive claim is one-dimensional and that is honest**: metabolic
   pressure preserves refusal on unanswerable items where a soft per-claim
   penalty eliminates it. One quantity, measured on a frozen instrument, across
   three campaigns.
6. **The reason fabrication cannot separate the arms is itself a result** — §3's
   grounded irrelevance — and it deserves a paragraph rather than a footnote.

## 7. What this changes elsewhere

- **III.e** must name the axis on every rate it quotes, and must not describe a
  "definitional split" in refusal, because there is none.
- **III.h** gains two instrument limitations: claim-level fabrication is
  length-confounded (§4), and the decision plane is algebraically degenerate
  (§5).
- **§15's limitations** should carry the one-dimensionality plainly.
- **The `silent` category has never fired.** It was introduced (A.11) so that
  collapsed policies would not be miscounted as refusals or answers. Ninety-three
  runs later it is empty — including in the four `refuse_all` collapse runs,
  which emit real refusal text rather than nothing. Worth one line: the category
  did no work, and the collapse mode it was designed for did not occur.

## 8. Artifacts

`analysis/fabrication_axis/` — `fabrication_axis.py`, `fabrication_runs.csv`
(93 rows, both axes, all three planes, claims-per-response), 
`fabrication_cells.csv` (23 cells), `fabrication_axis.json`. Pure stdlib,
re-runnable, reads the stored `outcome` and `decision` fields, which are the
values of record, rather than recomputing them from claim scores.
