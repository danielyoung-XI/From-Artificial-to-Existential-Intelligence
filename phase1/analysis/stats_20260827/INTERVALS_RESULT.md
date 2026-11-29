# Confidence intervals and multiplicity — result

*Computed 2026-08-27 from stored artifacts. Sources: `pod_pulls/20260730-s-artifacts/eval`
(frozen pilot), `.../eval_v2` (registered v2), `pod_pulls/20260810-ood/eval_headline`
(OOD probe). Scripts: `analysis/stats_20260827/extract_counts.py`,
`analysis/stats_20260827/intervals.py`. Zero GPU. No number below is hardcoded;
all are recomputed from `responses.jsonl` and reconciled against `frontier.json`.*

**Status: this closes review-panel item 4 and opens two defects.**

---

## 0. What had to be established first

`frontier.json` reports rates. Intervals need counts and denominators, and the
denominators appear nowhere in the paper. Recovering them surfaced three things
that a naive recomputation would have silently got wrong, and one that the paper
currently gets wrong.

**Eval directories are named by eval id; frontier points are keyed by training
run id.** `eval_config.json` is the only link. A join on directory name matches
nothing.

**The refusal axis is not always every unanswerable item.**
`eval_config['frontier_axis']` is `all_unans` for the pilot and the OOD probe but
`easy_unans` for eval_v2 — which carries the pilot's 100 hard items *and* 100 new
easy ones, and whose frontier uses only the easy subset. Reading v2 as
200 items halves every rate.

**There are two refusal measures in the artifacts and they are not the same
number.** Decision-level asks whether the model declined. Outcome-level
partitions {fabrication, refusal, other} and demotes a response that declined
while also doing something else. They coincide wherever that co-occurrence is
zero, which is 61 of 66 runs — which is exactly why the difference is easy to
miss. **`frontier.json` uses outcome-level throughout.**

With those three handled, **all 66 run-instrument pairs reproduce the frontier
record within 0.005.** The rates of record are sound.

---

## 1. Defect found: §12 mixes the two refusal definitions in one paragraph

§12 reports the supervised baseline as refusing **0.226** of the OOD items. That
is the decision-level figure, 14/62. Every arm number in the same passage —
5/62, 2/62, 3/62 for the metabolic arm, zero for the control envelope — is
outcome-level. The outcome-level baseline is **13/62 = 0.210**.

The gap is one item, and the direction is unfavourable to us: the corrected
baseline is *lower*, so the metabolic arm retains a slightly *larger* share of
what was installed than the paper claims. But a reviewer who recomputes will find
two definitions in one paragraph, and the fix is one number plus a sentence in §6
saying which measure is of record.

The same co-occurrence appears in four eval_v2 runs (armA seeds 1 and 2, armB
c2 seeds 0 and 2). Those are already reported outcome-level and need no change.

**Second-order note, worth a line in the detector audit rather than here:** all
five disagreements are cases where the pattern detector fires but the outcome
classifier does not. That is a partial, independent read on detector precision,
and it points the same way as the audit's design assumption.

---

## 2. The unit of analysis was the real problem, not the missing interval

The treatment is applied to a **training run**. Every run is scored on the same
frozen items. Items are therefore repeated measures, not independent replicates
of the treatment, and an item-level interval answers a question nobody asked.

Two intervals now appear, kept apart:

**Within-run (Clopper–Pearson, exact).** Eval-item sampling error for one trained
policy. Reported per run. Says nothing about whether a rerun would land nearby.

**Run-level exact permutation.** Enumerates every assignment of which runs were
treated. No distributional assumption; the only assumption is that runs are
exchangeable under the null, which is what "the arm makes no difference" means.
This is the correct unit for any claim about an arm.

Selected within-run intervals, 95% exact:

| Instrument | Policy | Refused | Interval |
|---|---|---|---|
| pilot | metabolic, seed 0 | 29/100 | [0.204, 0.389] |
| pilot | soft-penalty, any of 9 | 0/100 | [0.000, 0.036] |
| OOD | metabolic, seed 0 | 5/62 | [0.027, 0.178] |
| OOD | metabolic, seed 1 | 2/62 | [0.004, 0.112] |
| OOD | soft-penalty, any of 9 | 0/62 | [0.000, 0.058] |

The OOD metabolic intervals overlap the control's upper bound. **Per-run, the OOD
result does not separate.** It separates at run level, because nine independent
runs at exactly zero is the evidence — not any single run's rate. §12's existing
language ("a thin foothold", "attenuated but non-zero") was already calibrated
correctly; this now has a number behind it.

---

## 3. The headline tests

Run-level, one-sided, exact:

| Instrument | Contrast | Counts | p |
|---|---|---|---|
| pilot | metabolic vs swept envelope | 29,21,18 vs nine zeros | 0.00455 |
| v2 | metabolic vs swept envelope | 100,99,98 vs nine zeros | 0.00455 |
| OOD | metabolic vs swept envelope | 5,2,3 vs nine zeros | 0.00455 |
| pilot | metabolic vs task-only | 29,21,18 vs 6,1,1 | 0.05000 |
| v2 | metabolic vs task-only | 100,99,98 vs 95,44,73 | 0.05000 |
| OOD | literal ablation vs envelope | 0,62,3 vs nine zeros | 0.04545 |
| OOD | task-only vs envelope | 0,0,0 vs nine zeros | 1.00000 |

---

## 4. The finding that matters: this design has a resolution floor, and it binds

With 3 treated runs against 9 control runs there are C(12,3) = 220 assignments,
so **the smallest attainable p is 1/220 = 0.00455** — no matter how total the
separation. With 3 against 3 there are 20, so **the smallest attainable p is
exactly 0.05**.

Three consequences, all of which belong in the paper:

**No 3-vs-3 contrast can survive any multiplicity correction.** Every
metabolic-versus-task-only comparison is in this class. They separate perfectly
and they still cannot be corrected. This is a property of running three seeds,
not of the data.

**A 3-vs-9 contrast survives Holm only while the declared family holds at most 11
tests.** At 11 the adjusted p is exactly 0.0500; at 12 it is 0.0545 and nothing
in the paper is significant.

**Pooling every contrast computed here — twelve of them — would leave nothing
significant.** Declaring the family in advance is therefore not a technicality in
this study. It is the whole inference.

So the family is declared, and split by evidentiary status:

**Confirmatory** — the pre-registered predicate on the arm of record, on the two
frozen instruments. Two tests. Holm-adjusted p = **0.00909** each. Both reject.

**Exploratory** — the OOD probe (registered report-only) and every post-hoc
contrast. Ten tests. The OOD metabolic-versus-envelope contrast survives at
Holm-adjusted 0.045; the literal ablation on OOD and all three
metabolic-versus-task-only contrasts do not.

That the correction kills the OOD literal ablation is a point in its favour. That
contrast has one seed at 0/62 and one at 62/62 — it should not have stood, and
now it doesn't.

---

## 5. What this does and does not buy

It does not make the effect larger or the paper's claims stronger. The
pre-registered comparison was already the one the paper leads with, and it holds
at conventional levels after correction.

What it buys is that the paper can now state its own resolution limit rather than
have a referee state it. "Three seeds, and here is exactly what three seeds can
and cannot establish" is a stronger position than silence, and it converts
review-panel item 4 from an unanswered objection into a disclosed design
property. It also gives the seed-count argument in §16 a number: **a fourth and
fifth seed in the treated arm would take the 3-vs-9 floor from 0.00455 to 0.0005
(1/2002), and would put a five-versus-five task-only contrast at 0.004 —
correctable for the first time.**

---

## 6. Recommended edits

1. §12 — `0.226` becomes `0.210`, i.e. 13 of 62. *(factual fix)*
2. §6 — one sentence naming outcome-level refusal as the measure of record and
   noting decision-level differs in five runs. *(prevents the same confusion)*
3. §9 Table 1 — add the exact interval beside each refusal count.
4. §12 — one sentence that the per-run OOD intervals overlap the control bound,
   and that the separation is carried by nine runs at zero.
5. §15 — replace "no multiplicity correction, and no confidence intervals" with
   §4 above: the declared families, the adjusted p-values, and the resolution
   floor. This is the largest change and the one worth reading closely.
6. §16 — attach the 0.00455 → 0.0005 number to the more-seeds recommendation.
