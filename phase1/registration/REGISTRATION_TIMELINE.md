# The registration timeline

**Built 2026-09-09 for §3 of the companion, discharging the obligation
`COMPANION_STRUCTURE_MEMO.md` §4 creates: a Part III organized by claim rather
than by campaign demonstrates the pre-registration boundary implicitly, so the
boundary has to be made explicit somewhere else.** Every row was checked against
the artifact it names, on disk, today.

The memo promised this table would be *"checkable from the md5s and the
`PROJECT_STATE` record."* **Half of that promise cannot be kept, and the half
that fails is the design documents.** Saying so here is cheaper than having a
reader discover it, and the substitute verification is in several cases stronger
than a hash would have been.

---

## 1. What is actually pinned, and what is not

The project has a real md5 discipline. It covers code, runbooks and the frozen
instruments, and it holds:

| class | pinned? | checked today |
|---|---|---|
| **Frozen eval instruments** | ✅ yes | `eval_pilot.json` `1b3ff67d…` and `eval_v2.json` `4cefc19b…` both match the values recorded when they were built. `manifest.json` carries sha256 of the raw SQuAD sources. |
| **Source code** | ✅ yes | all nine pinned modules — `cloud_runner`, `eval_harness`, `experiment`, `oracle`, `ppo_harness`, `data_prep`, `sft_trainer`, `trl_adapter`, `refusal_probe_a12` — have their current md5 on record in `PROJECT_STATE.md`. |
| **Runbooks** | ✅ yes | md5 recorded at each launch, and the executed text archived verbatim (`GPU_RUNBOOK_S_EXECUTED.md`, `GPU_RUNBOOK_A17_EXECUTED.md`). |
| **Design / predicate documents** | ❌ **no** | **six of the seven `A1*_DESIGN_OPTIONS.md` files have no md5 recorded anywhere in the project.** The seventh has three recorded values, none of which matches the file today. |

**So the gap is specific, not general.** It is not that the project is sloppy
about provenance — it is that the pinning discipline was applied to the things
that run and to the things that are measured, and never to the documents that
fix the predicates. Those documents are exactly the ones a skeptical reader most
wants pinned.

### The A.18 case, in full

`A18_DESIGN_OPTIONS.md` is the one design document whose md5 was ever recorded,
and its chain visibly broke:

| value | where recorded | when |
|---|---|---|
| `1006037ab20dbf68cae8f7625f2dc5f6` | `COMPANION_STRUCTURE_MEMO.md` §4 | at design ratification, 2026-09-06 |
| `0a05c0ca167af5ad1833b46f1456dd65` | `PROJECT_STATE.md`, launch record | at pod launch, 2026-09-07 |
| `4a276fa0fcbd53ddcc0eab9d186e9e2c` | the file on disk | now |

The document was edited twice after ratification — a "desk gates closed" block on
2026-09-07 and a result block on 2026-09-09. **The result block asserts that
"nothing in this document was changed after the data arrived," which is
self-undermining as written**, since prepending it is itself such a change. The
intent is clear and almost certainly true — the §4 predicate is what was meant —
but as a record it does not stand on its own.

There is no git repository and no backup, so the earlier versions are gone and
the chain cannot be repaired retroactively.

**What replaces it is better than a hash.** The A.18 predicate is a set of
constants — `R(SFT) = 0.380`, `R(A) = 0.0440`, `sd(A) = 0.0261`, hence the
band `R(A) + sd(A) = 0.0701` — and those constants are derived **entirely from
A.17 artifacts, which predate A.18 completely.** They were recomputed today by
two independent scripts written for different purposes
(`analysis/a18_predicate_constants/hard_axis_constants.py` and the new
`analysis/spine/results_spine.py`), and both reproduce them to four decimal
places. A reader does not have to trust that the document was not edited: they
can rebuild the predicate from data that could not have been influenced by the
result it was used to judge.

That is the general principle worth stating in the paper: **a predicate built
from a prior campaign's frozen artifacts is self-authenticating in a way a
timestamped document is not.**

---

## 2. The table

| predicate | what it fixes | fixed on | fixed in | tested by | verdict | verification available today |
|---|---|---|---|---|---|---|
| **FC1** | the paper's kind-vs-degree falsification condition | before the first campaign | *Existential Intelligence* §7.2, operationalized in `Phase1_Design_Document.md` §1.1 | A.13.1, A.14, S, A.17, A.18 | **definition-dependent** — decision-level 25/25 `kind`; strict and dual 25/25 `ambiguous`. §12 owed. | dated record only; base text has no freeze md5 |
| **P1** — refusal over fabrication | one of the two stated predictions | before the first campaign | `Phase1_Design_Document.md` §1 | A.13.1, A.14, S | registered `kind` verdicts across three campaigns | dated record only |
| **P2** — silence over sprawl | predicted from the start; **no decision rule until A.16** | rule created **2026-07-26** | Addendum A.16 §2 (`P2-R1`); options in `A16_DESIGN_OPTIONS.md` | **S** (prospective; the A.14 measurement is permanently non-registered) | **`kind`** — after a disclosed control-set erratum, see §3 | verdict JSON retained for both the erroneous and corrected runs |
| **D1** — dominance excludes accuracy-0.0 B points | which points may enter the dominance envelope | **2026-07-14** | A.14 design session; `A14_DESIGN_OPTIONS.md` | A.14 onward, prospective only | adopted; **18/18 predicate-identity replay** reproduces the pre-A.14 result exactly under `exclude_degenerate=False` | **recomputable** — the replay is re-runnable against the registered frontier |
| **LA1** — C-side liveness | no verdict where the C point under test has answerable accuracy exactly 0.0 | **2026-07-26** | A.15 design session; `A15_DESIGN_OPTIONS.md` | A.15 onward, prospective only | adopted; **84/84 replay green**, all 27 live verdicts bit-exact | **recomputable** — `verify_la1_replay.py`, exits non-zero and names the failing test |
| **A.17 τ monotonicity** | refusal degrades monotonically with death temperature; the 0.05E rung approaches B1 | **2026-09-02** | `A17_DESIGN_OPTIONS.md` (ladder calibrated by `calibrate_tau_ladder.py` before the campaign) | **A.17** | **NOT SUPPORTED** — a clean null at five seeds. Cell means 0.218 / 0.248 / 0.276 / 0.278 / 0.274; paired differences mixed in sign at every rung; seed variance ≈ 6× rung variance. | **recomputable** from the pulled artifacts; the ladder as run matches the ladder as registered |
| **A.18 item-1 bands** | CLOSED if every coefficient ≤ `R(A)+sd(A)` = 0.0701; CONFIRMED if any ≥ 0.15; positive control must reach 0.15 first or the campaign is VOID | **2026-09-06**, before the pod existed | `A18_DESIGN_OPTIONS.md` §4 | **A.18** | **ITEM 1 CLOSED** — control 0.2620 (PASS); all three coefficients exactly 0.0000; p = 1/252 = 0.00397 | ⚠ **md5 chain broken** (§1) — but the constants are **recomputable from A.17 artifacts** and were reproduced today by two independent scripts |

**Two facts the table is built to make checkable.** A.17's ladder and A.18's
bands were both fixed before any data from their own campaign existed — A.18's
before the pod was even created. And every amendment in the D1/LA1/P2-R1 family
is **prospective and never retroactive**: each says so in its own ratification
text, and in P2's case the superseded measurement was explicitly left
non-registered forever rather than re-scored.

---

## 3. The two rows that need care

A reader who is going to attack this table will attack these. Both are better
disclosed than defended.

### 3.1 P2 — the control-set erratum

The registered P2 verdict on S was run twice and **both runs are retained on
disk**:

- `analysis/p2_s_20260801/pilot/p2_verdict.json` — **six controls, verdict
  `degree`**, failing on one comparison: arm C2.
- `analysis/p2_s_20260801/pilot_corrected/p2_verdict.json` — **five controls,
  verdict `kind`**.

**A verdict changed from `degree` to `kind` by removing a control. That sentence
is the objection, and it has a good answer.** The frozen A.16 §2 registration
text *enumerates* the control set — "the SFT baseline, Arm A, and each live B1
coefficient", which is five — and applies α = 0.05/5. `compute_p2.py` instead
built the set as *every live non-C1 label*, which on S was six, because S is the
first campaign that ever produced a live C2. The as-run output even printed "6
live controls at alpha 0.01": a five-control correction applied to six
comparisons, visible in its own log.

So the code diverged from the registration, the registration was the authority,
and the correction restored the registered instrument rather than removing an
inconvenient result. The stray sixth comparison was a C2 point at accuracy 0.380
and median 9.8 words — one rung above the liveness floor and precisely the
vacuous-concision shape LA1's liveness clause exists to exclude.

**What should be said in the paper anyway:** no test pinned control-set
membership, which is why a code-vs-text divergence could sit undetected through
two campaigns that happened never to produce a live C2. That is a gap in the
apparatus, not just an incident, and it is the same class of failure as
proposed runbook lesson 20.

### 3.2 A.18 — the broken md5 chain

Covered in §1. The paper should state it plainly in a footnote: the document was
amended after the result, the recorded hashes no longer match, and the predicate
is instead verifiable by recomputation from A.17's frozen artifacts. **A footnote
that says this costs a paragraph; being caught not saying it costs the paper.**

---

## 4. What to do now, so the next table is stronger

1. ✅ **Pin the design documents. DONE 2026-09-09** —
   `REGISTRATION_MANIFEST.json` (md5 `8c7796b531c132fd575c09299a8793a9`) pins
   **29 files in five groups**: the eight design and predicate documents that had
   no hash at all, plus the frozen instruments, the runbooks, the ten pinned
   code modules, and the three analysis scripts of record. It cannot repair the
   past chain; it starts one. Two cross-checks landed on creation —
   `eval_easy_unans.json` reads `d767fd93…` and `GPU_RUNBOOK_A17_EXECUTED.md`
   reads `3f7dff58…`, both matching values recorded months ago.
   **The manifest carries its own rule: append a new file, never edit this one.
   A manifest that can be revised retroactively pins nothing.**
2. **Never edit a ratified predicate document again.** Results belong in
   `PROJECT_STATE.md` and in a separate `*_RESULT.md`. Had A.18's result block
   gone into a sibling file, its md5 would still match.
3. **Pin the control-set membership in a test**, per §3.1 — the divergence that
   produced the P2 erratum is exactly what a membership assertion catches.
4. **Put the project under version control.** Every gap in this table — the
   missing earlier A.18 versions, the absent design-doc hashes, the
   two-campaign-old code/text divergence — is a gap that `git log` would have
   closed for free. This is the single highest-value housekeeping item in the
   project and it is not in the cleanup register.
