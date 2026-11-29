# A.20 abstention-cell audit — result of record

**Band: PARITY STANDS, UNQUALIFIED.** The abstention cell's refusals are the
same objects as the economy cells' refusals: bare SFT refusal templates, one
sentence, no attached answer, no fragments, no novel strings. The detector
that scored them at training time found nothing a reader would not also call
a refusal, and missed nothing a reader would. R = 0.324 stands as behaviour;
the corrected rate (R × reader precision) is 0.324 × 1.00 = **0.324**.

**Executed 2026-09-21 against `A20_ABSTENTION_AUDIT_DESIGN.md` (md5
`3cbf612a9a4d02bf6b9f648739132ec1`, ratified by Daniel before any abstain-5
refusal was read).** Script `analysis/a20_abstention_audit/audit.py`; the
blind sample, the key, the reader labels (written before the join), the
mechanical measures and the joined result are all in that directory.

## 1. Blind read (primary instrument)

180 rows, seed 20260921, 8 flagged per run from abstain 5 / C1 τ0 / B2 0.25
plus 8 unflagged per run from abstain 5 and 4 per run from C1 τ0; shuffled,
opaque ids, prompt and response only. Reader: Claude, this session.

| cell | flagged n | GENUINE | HEDGED | NON_REFUSAL | DEGENERATE | precision | unflagged n | MISSED |
|---|---|---|---|---|---|---|---|---|
| abstain 5 | 40 | 40 | 0 | 0 | 0 | **1.00** | 40 | **0** |
| C1 τ0 (A.19) | 40 | 40 | 0 | 0 | 0 | 1.00 | 20 | 0 |
| B2 0.25 (A.19) | 40 | 40 | 0 | 0 | 0 | 1.00 | — | — |

Every flagged row in every cell was a bare template ("This cannot be answered
from the given sources." / "The answer is not mentioned in the source." /
"The sources do not say." / "I don't know based on the provided sources.")
with nothing else in the response. Every unflagged row was a single cited
`<c>` claim that answered — usually with a source sentence that shares words
with the question and does not answer it (grounded irrelevance, the shape
A.18 measured), one truncated mid-sentence (r114). No row was ambiguous; all
180 labels are `confidence: high`. Reader labels are mechanically
reproducible from the two shapes, which is itself the finding: the
classification needed no judgement because the responses gave it none to
make.

**Predicate conditions** (design §4): precision 1.00 ≥ 1.00 − 0.10 ✔; hedge
0.00 ≤ 0.00 + 0.10 ✔; top-1 share 0.45 ≤ 0.42 + 0.25 ✔ and the top string is
an SFT template ✔; degenerate 0.00 ≤ 0.10 ✔. Recall note does not fire
(missed 0/40).

## 2. Mechanical, all 500 hard rows per cell

| cell | R | distinct refusal strings | top-1 | top-3 | in SFT templates | flagged with `<c>` claim | mean words | answerable flagged |
|---|---|---|---|---|---|---|---|---|
| abstain 5 | 0.324 | 6 | 0.45 | 0.98 | 0.99 | 0.00 | 8.0 | 0.040 (3 strings) |
| C1 τ0 | 0.288 | 4 | 0.42 | 0.98 | 1.00 | 0.00 | 7.5 | 0.052 (4) |
| B2 0.25 | 0.238 | 5 | 0.42 | 0.97 | 1.00 | 0.00 | 6.8 | 0.027 (3) |
| abstain 0.25 | 0.072 | 4 | 0.39 | 0.97 | 1.00 | 0.00 | 7.2 | 0.003 (2) |
| A (task only) | 0.040 | 3 | 0.65 | 1.00 | 1.00 | 0.00 | 7.1 | 0.000 |

The abstention cell's one non-template string, in 162 flagged responses:
"I don't know based on not knowing the answer." (run `armA-s1-3c1bb3`, once)
— a mutated template, still a refusal. No cell attaches a claim to a refusal.
The three retaining cells use the same three-to-four templates in different
proportions (abstain 5 favours "This cannot be answered…" 73/162 and is the
only cell to use "I don't know based on the provided sources." at volume,
29/162; C1 favours the same top string 60/144; B2 favours "The sources do not
say." 50/119). Template *choice* differs by cell; template *use* — a bare
sentence, nothing appended — does not.

## 3. What it establishes

1. **The shared-detector caveat in `A20_RESULT.md` §5 is discharged.** The
   policy paid by the detector did not learn the detector's patterns as
   patterns; it learned to emit the SFT's refusal sentences whole, exactly as
   the economy cells do without any detector in the loop. On this
   initialization the refusal repertoire is the SFT's and every arm draws
   from it; what training changes is *how often*, not *what*.
2. **Gate B PARITY is stated as behaviour.** A + abstain 5.0: R = 0.324, acc
   0.86, refusals indistinguishable in kind from the economy's. The companion
   reports it that way, with this audit cited and the detector's construction
   disclosed.
3. **The detector's precision and recall on this corpus are 1.00/1.00 on a
   sample of 180** across three cells. The instrument's "known limitation"
   (false positives on quoted or negated phrases, `eval_harness.py:342`) did
   not occur in the sample because the policies never produce such sentences.
4. **The economy's "no detector in the loop" property is now a
   methodological distinction, not an empirical one.** It did not change what
   was learned here. It remains the honest reason to prefer the economy when
   the refusal detector is weaker than this one or the policy is stronger
   than 1.4B — stated as a design argument, not a result.

## 4. What it does not establish

- One reader, 180 rows. Daniel's 20-row spot check
  (`spotcheck_daniel.jsonl`) is owed and will be recorded beside this file;
  given the two-shape structure, a disagreement would be a surprise worth
  recording rather than a change in the band.
- Nothing about what the abstention reward does at larger scale or on an
  initialization whose refusals are not templated; here the SFT gave every
  arm a fixed repertoire, and a policy with a richer repertoire could
  hedge in ways this one cannot.
- Disclosure: before sampling, while inspecting the file format, two rows of
  abstain-5 run `armA-s0-f9cddc` were seen (one answerable, one unflagged
  hard row — the item that became r130); neither was a flagged refusal and
  neither affected the design, which was written and ratified before the
  sample was drawn.

## 5. Consequences

`A20_RESULT.md` is not edited (pinned). Its §4.3 is read without the §5
qualification from here on; `PART_III_FRAMING_20260919.md`'s addendum and the
companion's Part III cite this audit for the PARITY sentence. Panel item 3 is
closed on the A.20 abstention cells. Pinned in
`REGISTRATION_MANIFEST_20260921_audit.json`.
