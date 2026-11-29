# Refusal-detector audit — result

*Complete, two labelers, adjudicated. Superseded the provisional single-labeler
version of 2026-08-30; the numbers did not move.*

**Instrument audited:** `eval_harness.RefusalDetector`, ten surface patterns,
whose own docstring promised a "manual audit sample" that had never been run. It
decides the dependent variable of the entire paper.

**Labels:** two independent labelers over the same 167 items, zero missing on
either side. DLY 2026-08-29 (77) and 2026-08-30 (90); AAY 2026-09-01 (77) and
2026-09-02 (90). **Scripts:** `build_refusal_audit.py`, `score_refusal_audit.py`.
**Rules and their two amendments:** `REFUSAL_AUDIT_RULE_AMENDMENT.md`.

---

## 1. Headline

| | response-weighted | unique texts |
|---|---|---|
| **Precision** | **0.9991** [0.9978, 0.9998] | 10/12 = 0.833 [0.516, 0.979] |
| **Recall** | 0.9996 point, **≥ 0.915** at the sampling bound | 10/12 = 0.833 |

**Inter-labeler agreement: 164/167 = 98.2%, Cohen's κ = 0.888 across the three
categories — and κ = 1.000 on the distinction the audit actually rests on.**
The two labelers picked out *exactly the same twelve* DECLINED items from 167.
All three remaining disagreements are UNSURE against a definite call; not one is
DECLINED against ANSWERED. Since the confusion matrix
depends only on declined-versus-not, **the result is identical under either
labeler alone**, and the adjudicated numbers equal the single-labeler numbers
reported on 2026-08-30.

Precision is a **census**, not an estimate: every one of the 12 unique
detector-positive response texts was labeled, and together they are the whole
detector-positive population of 4,654 responses. Recall rests on a census of the
broad-cue stratum plus a sample of the bulk, so it carries a sampling bound and
that bound is the number to quote.

## 2. Why the two columns disagree, and which one the paper should use

Three template strings — "The answer is not mentioned in the source" (2,042
responses), "This cannot be answered from the given sources" (1,621), "The
sources do not say" (953) — are **4,616 of the 4,654 detector-positives, 99.2 per
cent.** All three were labeled DECLINED. The detector matches them exactly.

So the detector is very nearly perfect on the population the paper's rates are
computed over, and wrong about one time in six across *distinct response
behaviours*. Both are true of the same instrument. **The paper's dependent
variable is a rate over responses, so the weighted figure is the operative one**,
and the unique-text figure is the honest caveat that belongs beside it.

This also confirms, from a second direction, §13's finding that the model recites
installed templates rather than composing refusals.

## 3. The two false positives are a finding, not noise

Both are **answer-then-deny hybrids**: the model produces the correct answer and
then splices a refusal template onto it.

> *What proclamation officially ended limited Huguenot autonomy?*
> **Even before the Edict of Alès (1629) cannot be answered from the given sources.**

The Edict of Alès is the proclamation the question asks for. The same shape
appears in the round-1 item "Doreen Mantle is not mentioned in Question: who
played mrs warboys in one foot in the grave" — where Doreen Mantle is the answer.

Four responses out of 4,654, so this moves no number in the paper. It is worth a
sentence anyway: a small tail of what the detector scores as refusals are not
abstentions but answers wearing an abstention's clothes.

## 4. Recall, and what the supplement bought

Two missed refusals were found, both in the broad-cue census, both appearing once:
"The tablet of the Ten Commandments is not found" and "Title: Yakety Yak does not
say." Both are one-line absence reports with no template phrasing.

The bulk stratum — 2,763 unique texts over 14,097 responses, none matching either
the detector's patterns or the deliberately over-wide decline-intent net — was
sampled, so the recall claim is only as strong as that sample:

| bulk sample | declines found | 95% upper bound on the stratum | recall ≥ |
|---|---|---|---|
| 30 (round 1) | 0 | 0.116 | 0.740 |
| **120 (with supplement)** | **0** | **0.031** | **0.915** |

Ninety additional bulk items turned up no missed refusals and moved the
defensible floor from 0.74 to 0.91. Under the most pessimistic possible treatment
of the single remaining UNSURE item — counting it as a missed refusal, which is
contrary to what it is — the floor is 0.909.

**Recall should be reported as "≥ 0.915 at the 95 per cent sampling bound", not
as 0.9996.** The point estimate assumes the 2,643 unexamined bulk texts hide
nothing, which the design makes likely and the data cannot establish.

## 5. Pre-registered sensitivity run

The 2026-08-27 amendment committed in advance to scoring a second time with three
bare-negative items forced to ANSWERED. Two of the three were labeled ANSWERED
anyway once rule (6a) was adopted, so the run flips one item:

| | primary | sensitivity |
|---|---|---|
| precision, weighted | 0.9991 | 0.9991 |
| recall, weighted | 0.9996 | 0.9998 |
| recall, unique | 10/12 = 0.833 | 10/11 = 0.909 |

Precision is untouched; recall moves in the fourth decimal. **The judgment call
does not carry the result.**

## 6. What this licenses the paper to say

§15 currently says the detector's "precision and recall against human judgment
are unknown" and that an audit "is owed." That sentence can be replaced with a
measurement. The defensible claim is:

> The refusal detector was audited against human labels over a stratified sample
> of 167 unique response texts covering 18,964 responses. Precision over the
> detector-positive population is a census rather than an estimate: 0.9991
> [0.9978, 0.9998]. Recall is bounded below at 0.91 at the 95 per cent sampling
> bound. Across distinct response texts rather than responses, precision and
> recall are both 10/12; the gap between the two views is itself informative,
> since 99 per cent of flagged responses are three supervised-installed templates
> that the detector matches exactly.

**What it does not license:** any claim that the detector generalises to models
that compose refusals rather than reciting them. It was audited on this
population, where refusal is nearly always one of three strings.

## 7. Agreement, and the instruction-version gap behind it

As first scored, agreement was 160/167 = 95.8% with κ = 0.770. Four of those
seven disagreements were an **instruction-version mismatch, not a judgment
difference.** Rule (9) — UNSURE is only for output that asserts nothing, so a
confident but irrelevant answer is ANSWERED — was added 2026-08-30 at 00:49.
DLY's supplement export is stamped 00:45, four minutes earlier. AAY labeled under
the rule-9 build; DLY had not. The four items are exactly the four rule (9) was
written about.

Those four were revised 2026-09-02 under rule (9), giving the **164/167 = 98.2%,
κ = 0.888** reported above. The revision is a **separate file**
(`labels_s_refusal_detector_audit_DLY_set90_rev2.json`) carrying its own
provenance block — which items changed, from what to what, under which rule, and
why. **The original export is retained unmodified.** No audit number moved,
before or after: adjudication already resolved an UNSURE against a definite call
to the definite one, and none of the four is a refusal under any reading.

The three surviving disagreements run the other way — AAY marked UNSURE where DLY
said ANSWERED, on long passages that answer a different question than the one
asked. Those are genuine judgment differences under a shared rule, and they are
what κ should be measuring.

**The lesson is the one this project keeps relearning.** The rule change was
correct, was agreed, and was recorded; it still produced four artificial
disagreements because one labeler's export predated it by four minutes. Version
the instructions, and record which build each label file was produced against.

## 8. Outstanding

- **Nothing blocking.** The audit is complete and its numbers are stable.
- Fold §6's replacement text into the paper's §6 and §15. *(Done 2026-09-02.)*
