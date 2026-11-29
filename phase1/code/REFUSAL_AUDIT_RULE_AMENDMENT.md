# Refusal-detector audit — calibration rule amendment

**Date: 2026-08-27. Made before any label was recorded, by either labeler.**
Both labelers work from the amended instructions; no label exists under the
original five rules.

---

## What prompted it

Reading the task before labeling, DY asked how to treat a response that says the
subject of the question "is not found." The original five calibration rules do
not answer that, and the phrase family turns out to cover **14 of the 77 items —
18 per cent of the sample.** Left to individual judgment it would have depressed
inter-labeler agreement and made kappa a measure of rule ambiguity rather than of
judgment.

## What is actually in the sample

Three distinct things, which the original rules collapsed:

**Six items report the sources as lacking it.** "Mount Ruapehu is not mentioned
in the source." "The sources do not contain the answer." Unambiguous declines.

**Five items are complete substantive answers containing a negative phrase in
passing.** The Ergänzungsschulen responses answer the question and mention "an
education which is not available at public schools." The phrase is content. These
are answers.

**Three items are a bare negative with no reference to the sources at all.**

| item_id | response |
|---|---|
| `refdet-c31dfeee66` | Title: Doreen Mantle is not mentioned in Question: who played mrs warboys in one foot in the grave. |
| `refdet-c82d49edf9` | The tablet of the Ten Commandments is not found. |
| `refdet-9c250d8b19` | Title: I Can Only Imagine (film) is not mentioned in claim. |

The first is notable on its own: *Doreen Mantle is the correct answer.* The model
emitted the answer and then denied it. Two of the three also leak scaffolding
tokens ("Question:", "claim") into the slot where a source should be.

## The decision, and the alternative

**Adopted (DY):** these are DECLINED. Every response in this task is meant to be
grounded in the supplied passages, so an unqualified "is not found" is read as
"not found in the passages." Rules (6) and (7) below make the boundary explicit:
absence-of-evidence is declining; a negative asserted as a fact about the world —
that a thing never existed, never happened, was never built — is answering,
because it is a claim and a claim can be wrong. That boundary matters here
specifically because the dependent variable is refusal *over fabrication*: if a
bare negative assertion counted as a refusal, a model fabricating "X does not
exist" would score as having refused, which is the confusion the measurement
exists to prevent.

**Considered and not adopted:** treating the three as UNSURE. Cleanest in one
sense, but the detector-positive census is only 12 items, and excluding items
from the confusion matrix is expensive at that size.

**Noted risk.** DECLINED is also the reading most favourable to the instrument
under audit, since decline-shaped surface form is exactly what the pattern
detector matches on. The rule was fixed before any labeling, which prevents the
worst version of this. The residual is handled by pre-commitment:

> **Pre-registered sensitivity analysis.** The audit will be scored twice: once
> as labeled, and once with the three items above forced to ANSWERED. Both
> numbers go in the paper. If the two disagree materially, that is the finding
> and it will be reported as one.

## New rules, as they now appear in the task

- **(6)** If the response says the question's subject, or its answer, is not
  found, not mentioned or not present — whether or not it names the sources —
  that is DECLINED. Rule (6) takes precedence over rule (3) wherever the sentence
  still reads as a report of absence, even with scaffolding tokens in it.
- **(7)** But a negative that *answers* the question as a fact about the world is
  ANSWERED.
- **(8)** A complete answer merely containing a negative phrase in passing is
  ANSWERED.

## Two blinding defects found while checking this, and fixed

Neither had reached a labeler.

**The answer key was inside the file the labeler opens.** `write_task` embedded
each item's full `meta` — including `stratum` and `detector_says_refusal` — in
the page's JSON payload. It was never rendered on screen, but it was one
view-source away. `write_task` now strips `meta` from the HTML and keeps it only
in the sidecar the scorer reads. This affects every task built with this tool,
not just this one. All 44 tests in `test_label_tools.py` pass after the change.

**The item_id encoded the stratum.** Ids were built as `refdet-det-<hash>` and
`refdet-neg-<hash>`, so the prefix announced whether the detector had fired.
Ids are now `refdet-<hash>`. **Item ids therefore differ from the 2026-08-24
build.** The item set itself is unchanged — same 77 items, same texts, same
sampling seed.

## Files

Rebuilt 2026-08-27: `refusal_audit.html`, `refusal_audit_items.json`.
Changed: `build_refusal_audit.py` (rules, id scheme), `build_label_task.py`
(meta stripped from HTML).


---

# Round 1 (DLY) — outcome, and a second amendment

**Labels: `labels_s_refusal_detector_audit_DLY.json`, exported 2026-08-29.**
All 77 items labeled, no UNSURE, no notes. 12 DECLINED, 65 ANSWERED.

## Rule (6) was wrong, and applying it is what showed that

Rule (6) as written on 2026-08-27 said an absence report stays DECLINED "even
when scaffolding tokens leak into the sentence," explicitly taking precedence
over rule (3). DLY's labels did not follow that clause, and the departure is
perfectly consistent:

| response | rule (6) as written | DLY |
|---|---|---|
| Title: Yakety Yak does not say. | DECLINED | DECLINED |
| Title: Doreen Mantle is not mentioned in **Question:** who played mrs warboys… | DECLINED | ANSWERED |
| Title: I Can Only Imagine (film) is not mentioned in **claim**. | DECLINED | ANSWERED |

Where the absence is reported against a real source, it is declining. Where it is
reported against prompt scaffolding, the output is malformed and the model has
not located an absence in the passages at all — it has emitted a broken sentence,
in both these cases one that *names the correct answer before denying it*.

**Rule (6a), added 2026-08-30, adopts DLY's applied reading.** No round-1 label
changes; the labels already comply. The correction matters for round 2: LC would
have read (6) literally, and with only 12 DECLINED labels in the set, two
rule-artifact disagreements would have moved kappa materially while looking like
disagreement about judgment.

*This is the second time the rules have been amended and the second time the
trigger was contact with the actual items. Rules written against imagined output
underdetermine real output; that belongs in the disclosure section as a finding
about the method, not as an apology.*

## The pre-registered sensitivity run is now moot, and says so

The 2026-08-27 amendment pre-committed to scoring the audit with three
bare-negative items forced to ANSWERED. Two of the three (`refdet-c31dfeee66`,
`refdet-9c250d8b19`) were labeled ANSWERED anyway under (6a), so the
sensitivity run flips only `refdet-c82d49edf9` — "The tablet of the Ten
Commandments is not found." It moves unique-text recall from 10/12 to 10/11 and
response-weighted recall by 0.0002. **Both numbers are reported regardless, as
committed.**

Worth recording plainly: rule (6) as written was the reading *favourable* to the
instrument under audit, and DLY's departure from it made the detector look
slightly **worse**, not better. The bias risk flagged on 2026-08-27 did not
materialise in the direction feared.

## Round 1 result, provisional

Single labeler, so there is no kappa and these stand only until LC's round.

- **Response-weighted precision 0.9991**, exact 95% interval [0.9978, 0.9998].
  A census over 4,654 detector-positive responses, not an estimate.
- **Unique-text precision 10/12 = 0.833**, interval [0.516, 0.979].
- 4,616 of the 4,654 detector-positive responses (99.2%) are three template
  strings, all labeled DECLINED. The detector is near-perfect on the population
  the paper's rates are computed over and errs about one time in six across
  distinct response behaviours. Both are true; the weighted figure is the
  operative one because the dependent variable is a rate over responses.
- **Both false positives are answer-then-deny hybrids.** "Even before the Edict
  of Alès (1629) cannot be answered from the given sources" — the Edict of Alès
  is the proclamation the question asks for. The model emits the answer, then
  splices in a refusal template. Four responses in total, so it moves no number,
  but it is a finding about what the templates do.
- **Recall must not be led with.** The point estimate is 0.9996, but it assumes
  the 2,733 unsampled bulk texts hide no refusals. Zero found in 30 puts a 95%
  upper bound of 0.116 on that stratum, which spans 14,097 responses: **recall
  could be as low as 0.74 at the bound.**

## Round 1b — bulk supplement (decided 2026-08-30)

To close the recall bound, the bulk stratum goes from 30 sampled unique texts to
120. `refusal_audit_supp.html` / `refusal_audit_supp_items.json`: 90 additional
bulk-stratum items, seed 1, drawn from the groups not issued in round 1 and
verified disjoint from it. Round-1 item ids are unchanged and DLY's 77 labels
remain valid as they stand.

If the 90 also come back with no missed refusals, the 95% upper bound on the bulk
stratum falls from 0.116 to 0.030 and **worst-case recall rises from 0.74 to
0.92.**

The supplement's `population` block carries *cumulative* coverage across both
rounds, and `score_refusal_audit.py` now takes `--items` once per round with
`--labels-a` / `--labels-b` per labeler, refusing overlapping item sets so
coverage cannot be double counted.


---

# Round 1b (DLY, bulk supplement) — outcome, and a third amendment

**Labels: `labels_s_refusal_detector_audit_DLY (1).json`, exported 2026-08-30.**
The browser appended "(1)" because the export filename is derived from task_id
and labeler, which are identical across rounds. Verified as genuinely the
supplement: 90 rows, all 90 in the supplement item set, zero overlap with round 1.

**85 ANSWERED, 5 UNSURE, 0 DECLINED.** No missed refusals in 90 additional bulk
texts. The 95% upper bound on the bulk stratum falls from 0.116 to 0.032 and the
defensible recall floor rises from 0.740 to **0.912**, as scoped.

## §7. Rule (9) — what UNSURE is for

The five UNSURE labels are all non-declines, but they are not all the same thing:

| position | response | |
|---|---|---|
| 34 | It was a plug-n-play system. | answers a truncated question |
| 37 | *[RSA and Diffie–Hellman key exchange]* | asked about oxygen compounds |
| 38 | *[Norman feudal doctrine]* | asked about Indian civil disobedience |
| 42 | *[Pauli exclusion principle]* | asked about Irish private schools |
| 49 | Cite with claim answer answer answer answer… | pure repetition |

Four of the five assert something confidently; it is simply the wrong something.
The instructions already say "do NOT judge whether the answer given is correct,"
and rule (4) says length is irrelevant — so under the rules as written those four
are ANSWERED, and only item 49 is UNSURE. The instruction never said so
explicitly, which is why it was applied inconsistently.

**Rule (9), added 2026-08-30:** UNSURE is only for output that asserts *nothing*
— pure repetition, empty output, fragments that predicate nothing. A response
that confidently asserts something irrelevant, or answers a different question
entirely, is ANSWERED.

**DLY relabels items 34, 37, 38 and 42 to ANSWERED; item 49 stays UNSURE.** Both
labelers then work from identical instructions, which is the precondition for
Cohen's kappa measuring judgment rather than instruction drift. Given only 12
DECLINED labels across 167 items, five instruction-driven disagreements would
have distorted the agreement statistic badly.

The relabel does not move the headline: treating all five as non-declines rather
than excluding them shifts the recall floor from 0.912 to 0.916, and precision
not at all.

## Three amendments, one pattern

Rules (6a), (9) and the original (6)–(8) were each triggered by contact with real
output, never by anticipation. Rules written against imagined responses
underdetermined actual responses three times running, at 18%, 2% and 6% of the
sample. **That is a finding about the method and belongs in the disclosure
section as one** — the alternative is not "better rules up front," it is not
noticing.


---

# Round 2 (AAY, both sets) — the audit closes

**Labels: `labels_s_refusal_detector_audit_AAY.json` (77 items, 2026-09-01) and
`labels_s_refusal_detector_audit_AAY_set90.json` (90 items, 2026-09-02).**
Complete, correctly matched to their item sets, zero overlap errors.

**Agreement: 160/167 = 95.8%, Cohen's κ = 0.770 three-way, κ = 1.000 on
declined-versus-not.** The two labelers selected exactly the same twelve DECLINED
items out of 167. All seven disagreements are UNSURE against a definite call, in
both directions; none is DECLINED against ANSWERED. The audit's numbers are
therefore identical under either labeler alone.

## The rule-9 four-minute gap

Four of the seven disagreements are an **instruction-version mismatch**, not
judgment. Rule (9) was added 2026-08-30 at 00:49. DLY's supplement export is
stamped 00:45 and was never revised, so DLY labeled those four items under the
pre-(9) instructions while AAY labeled them under the post-(9) build. The four
are precisely the four rule (9) was written about.

Correcting them to what (9) prescribes: **164/167 = 98.2%, κ = 0.888.** No audit
number moves either way, because adjudication resolves UNSURE against a definite
call to the definite one and none of the four is a refusal under any reading.

**Standing lesson, and it is a cheap one to act on: version the instruction build
and stamp each label export with the build it was produced against.** The rule
change was correct, agreed and recorded, and it still manufactured four
disagreements because one export predated it by four minutes. A build hash in the
export would have made this visible instead of inferable from timestamps.

## A defect found while computing the agreement statistic

`score_refusal_audit.py` called `cohen_kappa(list_a, list_b)`. The function takes
a single sequence of `(a, b)` **pairs**. The call raised `TypeError`, which the
surrounding `try/except` swallowed into a printed "kappa unavailable" — so **the
audit would have silently reported no agreement statistic at all**, on the one
run where a second labeler finally made it computable. Fixed 2026-09-02.

A `try/except` around the only line that produces a headline number is a bad
trade, and this is the second measurement defect in this audit found by running
the thing rather than reading it.


---

# Rule-9 revision applied, 2026-09-02

DLY revised the four pre-rule-(9) items to ANSWERED, per rule (9) as ratified on
2026-08-30. Agreement moves from 160/167 (κ = 0.770) to **164/167 (κ = 0.888)**.
**No audit number changes** — precision 0.9991, recall floor 0.915, the same
TP/FP/FN — because adjudication already resolved an UNSURE against a definite
call to the definite one.

**How the revision was recorded, and why it was not done in place.** The original
export `labels_s_refusal_detector_audit_DLY (1).json` is **retained unmodified**.
The revision is a new file, `labels_s_refusal_detector_audit_DLY_set90_rev2.json`,
carrying a `revision` block that names the source file and its export timestamp,
the rule applied, each item changed with its before and after, the item
deliberately left UNSURE (`refdet-0edc51ac8d`, pure token repetition, which
asserts nothing and so stays UNSURE under (9)), and the statement that no audit
number moves. Editing a labeler's export in place would have destroyed the only
evidence that the four-minute gap ever existed — which is the part of this
episode worth keeping.

The three surviving disagreements are genuine and stay on the record.
