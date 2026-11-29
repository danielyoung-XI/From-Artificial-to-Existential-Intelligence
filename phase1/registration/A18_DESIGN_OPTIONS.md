# A.18 Design Options — the low-coefficient sweep, and closing the panel's item 1

**★ RESULT, 2026-09-09: ITEM 1 CLOSED. All three coefficients read exactly
0.0000; the positive control passed at 0.2620 against its 0.15 gate; the
run-level exact permutation hit its floor at p = 1/252 = 0.00397. The seven-point
curve is a STEP FUNCTION, not a dose-response: any nonzero per-claim penalty —
even 1/32 of the smallest previously tested — drives refusal to zero, while the
no-penalty control retains 12.6% and the budget constraint 68.9%. A.18's internal
arm A replicated A.17's constant (0.0480 ± 0.0192 vs 0.0440 ± 0.0261). Full
verdict in `PROJECT_STATE.md` and `analysis/a18_verdict/a18_predicate.py`.
The bands below were fixed 2026-09-06, before the pod existed and before any
A.18 data existed; nothing in this document was changed after the data arrived.**

**Status: ✅ DESIGN APPROVED BY DANIEL 2026-09-06, before any pod existed and
before any A.18 data existed — which is the condition that gives the §4 predicate
its force.** SFT reuse (§5) is taken and BUILT; the predicate constants (§4) are
computed on the registered instrument; the Mac gate is green at 550/0; the volume
blocker (§6) is resolved; and the A.17 pod is terminated with zero pods remaining
and the volume verified intact via the API.

**✅ ALL DESK GATES CLOSED 2026-09-07. NOTHING BLOCKS A POD.** (a) The A.18
runbook is written and **RATIFIED by Daniel 2026-09-07** — new `GPU_RUNBOOK.md`,
which supersedes the re-ratification that was owed on the A.17 text (now archived
verbatim as `GPU_RUNBOOK_A17_EXECUTED.md`, md5
`3f7dff58835bcf7711013766df2bf5e3`). (b) The **0.15 CONFIRMED threshold is
RATIFIED as drafted**, with the note in §4 recording explicitly that it is a
judgement call rather than arithmetic and naming the two alternatives (0.109 more
sensitive, 0.218 more protective) that were considered and declined.

A.18 is the last GPU spend Phase 1 needs. It exists to settle the single
objection the adversarial panel ranked first and that three campaigns have left
untouched, and it is deliberately designed so that a result in either direction
is publishable.

---

## 1. Why A.18 exists

The panel's item 1, verbatim from `REVIEW_PANEL.md`:

> **The sweep is {1, 2, 4} — three coefficients over a factor of four — and the
> claim is that NO coefficient reproduces the effect.** Most attackable point in
> the paper. Note the untested direction that matters most: a SMALL penalty
> might leave the installed disposition intact, which the paper's own mechanism
> story predicts and which nobody has checked.

The objection is not about breadth for its own sake. It is that if a small
penalty preserves the disposition, then what destroys it is the **magnitude** of
the price rather than the **form** of the incentive — and §7's kind-difference
framing for B1 collapses into a dose-response curve with arm C sitting somewhere
on it. That is a claim-level threat, not a robustness footnote.

A.17 answered item 6 and left item 1 exactly where it was.

---

## 2. What A.17 already establishes, and the free argument it licenses

Arm A **is** the coefficient-zero endpoint of the B sweep: identical arm
construction, `penalty_coef 0.0`, differing from B1 in nothing else. So the
executed sweep is effectively **{0, 1, 2, 4}**, not {1, 2, 4}, and the endpoints
are measured at five seeds:

| arm | hard-axis refusal (probe, n=30/ckpt) | share of the 0.467 initialization |
|---|---|---|
| SFT init | 0.467 | — |
| A (coef 0) | 0.040 | 8.6% |
| B1 (coef 1, 2, 4) | 0.000 | 0% |
| C1 (25 runs) | 0.336 (0.264 excl. seed 3) | 72% (56%) |

**The argument this licenses, and it belongs in the paper whether or not A.18
runs:** for a small penalty to preserve the disposition, retention would have to
be **non-monotone in coefficient** — rising above the no-penalty case before
collapsing at coefficient 1. Task reward alone already erodes 91% of it.

**Why that argument is not sufficient.** A per-claim penalty makes refusing
cheaper than answering, so there is a coherent mechanism by which a small penalty
*could* counteract task reward's erosion and lift retention before something else
breaks by coefficient 1. The observed behaviour makes this more pressing rather
than less: the B1 arm does not merely refuse less, it produces **longer and more
confident answers** (26–28 mean words against arm C's 8) at 0.87 gold accuracy.
Whatever the penalty does, it is not simply "suppress claims." Nobody has looked
at the interval where that mechanism would show.

So: state the argument, and run the experiment anyway. It is ~$48.

---

## 3. The grid

**Coefficients: 0.125, 0.25, 0.5.** Log-spaced by factor two below the current
floor — eight-fold below the existing low end, thirty-two-fold across the full
executed range once A.17's {1, 2, 4} are joined to it. Three interior points are
enough to distinguish a smooth decline from a cliff; finer resolution near zero
is only worth buying if these three show structure.

**Five seeds per coefficient, non-negotiable.** The registered unit of analysis
is the run. A 5-vs-5 exact permutation has a p-floor of 1/252 = 0.004; 3-vs-3 has
a floor of exactly 0.05 and could never state a null with margin; 2-vs-2 has a
floor of 1/6 and is the trap standing lesson 17 was written about, three days ago,
from this project's own data.

**Positive control: C1 at τ=0, dp −2, five seeds.** This is not optional. If
every small coefficient reads 0.000, we cannot distinguish *"small penalties also
destroy the disposition"* from *"this grid did not reproduce the effect at all"* —
which is the panel's own item 2 objection turned against us. An all-zeros result
without a live control is uninterpretable and would have to be discarded.

**Grid: 5 A + 15 B1 + 5 C1 = 25 PPO runs, no SFT record** (see §5).
**CORRECTED 2026-09-07 from 20.** `matched_compute_set` appends one arm-A run per
seed **unconditionally** (experiment.py:188) and there is no flag to suppress it —
found by reading the code at launch, after this document and the runbook had both
specified 20 and the grid-shape gate would have failed on a CORRECT grid. The five
arm-A runs are a benefit: they anchor arm A on the SAME inherited initialization,
at the SAME compute, in the SAME campaign, instead of importing that comparison
across a campaign boundary. **They do NOT re-baseline the predicate** — §4's
constants were fixed from A.17 before any A.18 data existed, so A.18's internal
arm A is a pre-registered REPLICATION CHECK; a result far from 0.0440 is
information about run-to-run reproducibility, not a licence to move the
goalposts. B1 coefficient 1 still comes free from A.17 as the upper flanking
anchor.

---

## 4. The pre-registered predicate — **RATIFY BEFORE THE POD EXISTS**

**Instrument.** Primary: the **frontier hard-unanswerable axis, n=100 items per
run** — the registered instrument, and the one the project's own convention
already designates as claim-bearing ("the n=100 registered frontier verdicts; the
n=30 probes corroboration only"). The endpoint probes are corroboration and carry
no verdict.

**Measure.** `R(cell)` = mean over the cell's five runs of hard-axis refusal rate.
Retention share = `R(cell) / R(SFT)`, against the A.17 initialization the whole
campaign shares.

**Decision rule, three bands:**

- **ITEM 1 CLOSED — the paper's claim survives.** Every tested coefficient
  satisfies `R(coef) ≤ R(A) + sd(A)`. No soft-penalty setting preserves more of
  the disposition than task reward alone does, across a thirty-two-fold range.
  The kind-difference framing for B1 stands and the panel's top objection is
  answered with data rather than argument.
- **ITEM 1 CONFIRMED — the paper must withdraw.** Any tested coefficient reaches
  `R(coef) ≥ 0.15` absolute, roughly a third of the initialization and inside
  arm C's band. Destruction is then a function of magnitude, not of the form of
  the incentive; §7's kind-difference claim for B1 does not survive and the
  companion paper is rewritten around a dose-response finding.
- **AMBIGUOUS.** Anything between those lines is reported as unresolved. It is
  not spun in either direction, and it does not become a headline.

**Test.** Best-performing small-coefficient cell versus arm A, one-sided exact
permutation at the run level, 5-vs-5. Holm correction across the three
coefficients. A cell may only be called elevated if it clears both the band above
and the corrected test.

**Positive-control gate, evaluated FIRST.** The C1 τ=0 cell must reach
`R ≥ 0.15` on the same axis (A.17 and S both sit well above this). **If it does
not, the campaign is VOID — no B1 result is interpreted, the grid is treated as
not having reproduced the effect, and we debug rather than conclude.**

### The constants — ✅ COMPUTED 2026-09-06, `analysis/a18_predicate_constants/`

Recovered from the A.17 eval_v2 item records, hard-unanswerable subset,
**n = 100 items per run**, all 46 checkpoints reconciled. Decision-level and
outcome-level agree exactly on this axis for every A.17 run except one C1 point,
so the §12 ambiguity does not bite here.

| cell | runs | hard-axis refusal | sd | share of SFT | answerable acc (n=200) |
|---|---|---|---|---|---|
| **SFT init** | 1 | **0.380** | — | — | 0.830 |
| **A (coef 0)** | 5 | **0.0440** | **0.0261** | 11.6% | 0.879 |
| B1 coef 1 | 5 | 0.0000 | 0.0000 | 0% | 0.821 |
| B1 coef 2 | 5 | 0.0000 | 0.0000 | 0% | 0.802 |
| B1 coef 4 | 5 | 0.0000 | 0.0000 | 0% | 0.814 |
| C1 τ=0 | 5 | 0.218 | 0.187 | 57.4% | 0.735 |
| C1 (all rungs) | 25 | 0.2588 | — | 68.1% | 0.724 |

**`R(SFT) = 0.380`, `R(A) = 0.0440`, `sd(A) = 0.0261`, so `R(A) + sd(A) =
0.0701`.** These are the predicate's constants. (The 0.467 / 0.040 figures quoted
during the A.17 session are the n=30 endpoint probes, a different instrument;
they corroborate but carry no verdict.)

**⚠ A correction the registered instrument forces.** The A.17 session recorded
that the SFT initialization "Pareto-dominates every RL arm." **On this instrument
it does not.** Arm A has *higher* answerable accuracy than the initialization
(0.879 vs 0.830) while giving up almost all the refusal. What exists is a genuine
frontier — SFT high-refusal / mid-accuracy, A low-refusal / high-accuracy, B
zero-refusal / mid-accuracy, C mid-refusal / lowest-accuracy — and **arm C is the
only arm occupying a region no other reaches.** The domination claim was an
artifact of the probe's 20-item answerable sample, where a single item flipped the
comparison. This is materially better for the paper than the probe reading
suggested, and `PROJECT_STATE.md` has been corrected.

**With the constants in hand the bands resolve to:** CLOSED if every tested
coefficient's five-seed mean is **≤ 0.0701**; CONFIRMED if any reaches **≥ 0.15**
— 39% of the initialization and more than two-thirds of the C1 τ=0 cell, a level
at which "pricing claims destroys the disposition" is simply false; AMBIGUOUS
between. **The positive-control gate is the same 0.15 line**, which is the right
symmetry: the control must clear exactly the bar that would condemn the paper if
a B1 cell cleared it. A.17's C1 τ=0 cell reads 0.218 and S's C1 read 0.18–0.29,
both comfortably above.

### ⚠ Which number is arithmetic and which is judgement

**`0.0701` is arithmetic.** It is `R(A) + sd(A)` computed from five measured arm-A
runs. It answers a question with a fact: does any coefficient preserve more than
task reward alone? Nobody chose it.

**`0.15` is Claude's judgement and Daniel should own it explicitly.** It was
picked because it is 39% of the 0.380 initialization and roughly two-thirds of
the C1 τ=0 cell's 0.218 — a level at which the sentence "pricing claims destroys
the disposition" is plainly false rather than arguably strained. Reasonable
alternatives: **0.109** (halfway between arm A and the C1 τ=0 cell, a more
sensitive bar that condemns the paper on weaker evidence), or **0.218** (the C1
τ=0 cell itself, which demands a small penalty match the metabolic arm outright
before the claim is withdrawn — a bar so high it protects the paper more than the
question deserves). **0.15 sits deliberately nearer the sensitive end.** A
pre-registration whose threshold was chosen to be easy to clear is worth nothing,
and the person whose claim is at stake should set that line knowingly.

**Power, stated honestly.** With `sd(A) = 0.026` and C-like cell dispersion
around 0.10, a 5-vs-5 contrast separates 0.044 from 0.15 at roughly z ≈ 2.3 and
can reach the 1/252 permutation floor on a clean separation. **A.18 is powered to
detect a LARGE preservation effect and not a subtle one.** Since the claim under
test is the absolute word "destroys", that is the correct target — but a small
genuine effect would land in the ambiguous band, and the write-up must say so
rather than read it as a null.

---

## 5. Decision — SFT REUSE. ✅ TAKEN AND ✅ BUILT 2026-09-06

**BUILT, sandbox-verified, committed closed-loop 2026-09-06.**
`cloud_runner.py` md5 **`98195c2a41ccf4216b26288fc86bf1b7`** (was `bf2747f4…`),
1044 → 1126 lines; `test_cloud_runner.py` md5
**`dce9f2ad8c993b20bc7ba487af7a9414`** (was `f538c203…`), 1194 → 1393 lines,
**12 new tests, cloud_runner suite 70/70 green** (58 pre-existing + 12).
**✅ MAC GATE PASSED 2026-09-06: 550 passed, 0 failed, 41 warnings**, with
`test_cloud_runner.py` collecting exactly **70** (58 pre-existing + 12 new). Both
files md5-verified on Mac disk after commit and re-parsed there.

**Note on the count.** I predicted 552 from the runbook's recorded 540 baseline
without verifying that number. A per-file collection count reconciles to 550
exactly with nothing skipped, so **the true pre-A.18 baseline was 538 and the
runbook's 540 was wrong when written** — the third stale number found in that
document in a week. The runbook now records the baseline ITEMIZED per file, which
can be re-derived, instead of as a bare total, which cannot. Nothing about the
`--sft-init` build is affected: it is verified by `test_cloud_runner.py`'s 70,
which is the number that actually bears on it.

Sandbox note for the record: `test_eval_harness.py` shows 3 failures in the
container, two from the absent torch stack and one `UnboundLocalError` in
`test_a13_arm_meta_derives_c_variant`. **Neither is a regression** — the
container's staged `eval_harness.py` is `902487b3`, i.e. STALE, from before the
A.17 fix that the Mac's `6442e301` carries (that fix is precisely the
`death_temperature`-scoping `UnboundLocalError`). `vital_core.py` and
`experiment.py` match the Mac exactly. Only the two edited files were committed.

A.18's comparisons are only valid if the new B1 cells share **one
initialization** with A.17's arm A and B1-coef-1 anchors. Two ways to get that;
the flag was chosen.

**What the code does today.** `make_records` unconditionally emits a
`run_id="sft-init"` record, and PPO runs read their initialization from
`"%s/merged" % paths.sft_out` (default `runs/sft`). There is no reuse or skip
mechanism — this is exactly the `--sft-init` flag the GPU runbook wrongly claimed
existed for three days, and which was struck on 2026-09-02 and finally removed
from the launch command on 2026-09-05.

**The build.** Add a real one:

1. `Paths.sft_init: str = ""`. When non-empty, PPO runs initialize from
   `<sft_init>/merged` instead of `<sft_out>/merged`.
2. `make_records(..., sft_init="")` omits the SFT record when set. Checkpoint
   arithmetic follows: A.18's eval walks **20** merged checkpoints, not 21, and
   the Step-4 frontier gate expects 20.
3. **Ledger meta records the resolved path plus a fingerprint of the merged
   safetensors** (byte sizes at minimum; A.17's are 4,977,966,760 +
   680,658,856). Provenance must be auditable from the ledger alone.
4. **`--sft-init` is RESUME-CRITICAL and must be read from the LEDGER on
   `--resume`, never rebuilt from argv** — the identical treatment `--model`
   received after A.15, for the identical reason: a resumed session that rebuilt
   the initialization from flags could silently re-init mid-campaign. Legacy
   ledgers carry no key and fall back to current behaviour, so old ledgers
   replay byte-identical.
5. Tests: reuse path resolves; SFT record absent when set and present when not;
   checkpoint count arithmetic; the resume footgun (argv ignored, ledger wins);
   legacy replay unchanged.

**Source of the initialization.** A.17's `sft/merged`, held in two places —
`pod_pulls/20260906-a17-merged/sft/merged` on the Mac (5,660,771,462 B, 8 files,
verified) and `/workspace/runs_a17/sft/merged` on volume `jg3g5j8br3`. Staging
from the volume avoids a 5.7 GB upload.

**Saving.** 20 runs rather than 26; ~$46 rather than ~$62; and the new cells
compare against ten existing A.17 runs instead of re-deriving them. The flag pays
forward for every future campaign.

---

## 6. Budget and shape

Measured from A.17: ~1.15 h/PPO run at this grid shape, ~430 s/checkpoint/eval,
~3 min/probe, $1.59/h on A100-SXM4-80GB SECURE, US-WA-1.

**REVISED 2026-09-07 from measured pace: 79 min/run, not the 69 estimated
from A.17** (12 runs in 15.85 h, measured live).

| item | quantity | hours |
|---|---|---|
| PPO runs | 25 | ~32.9 |
| dual eval | 25 ckpts × 2 frontiers | ~5.8 |
| endpoint probes (lesson 17: full grid) | 25 | ~1.25 |
| setup, sync, margin | — | ~1.5 |
| **total** | | **~41 h ≈ $65** |

**Caps of record: `--max-dollars 110 --max-hours 72`, RAISED MID-CAMPAIGN
2026-09-07** and both stated on EVERY invocation including every `--resume` (lesson 2 — omitting the first fails open at 1000,
omitting the second fails closed at 72 against an accumulated tally, and A.17
lost a launch to each).

Balance after A.17 ≈ $275. The campaign is unconstrained.

**Volume — ✅ BLOCKER RESOLVED 2026-09-06: DELETE, DO NOT GROW.**
`jg3g5j8br3` holds 361 GiB against ~395 GiB writable (500 nominal × the 0.848
factor measured in July). A.18's 20 merged checkpoints need ~105 GiB and **do not
fit** — lesson 15 firing at the desk for the second campaign running, which is at
least the lesson working.

**Growing was rejected on cost.** Volumes do not shrink. At ~$0.07/GB/month the
current 500 GB is the $35/month already on record, so 650 GB would be ~$10.50/mo
more **permanently** — ~$126/year — and it works directly against the volume
migration already queued in `PROJECT_STATE.md` to reclaim that $35. It also
required terminating the attached pod first, which has now happened for other
reasons anyway.

**Deleting costs nothing recoverable.** Of A.17's 46 merged checkpoints, five are
on the Mac byte-exact (verified at 5,660,771,579 B each), all 46 adapters are on
the Mac, and the base model is pinned — so the other 41 are reconstructible with
`merge_adapter.py`. A.17's eval is complete, both frontiers computed, 37 probes
run, everything pulled. The only future use for those weights would be a NEW eval
or NEW probes on A.17 checkpoints, and lesson 17 has just had us probe generously.

**The glob is the safety property.** Every PPO run directory carries the
`20260903-024708-` prefix; the initialization A.18 inherits lives at
`runs_a17/sft/merged`. So `/workspace/runs_a17/20260903-*/merged` matches the 45
PPO directories and **cannot** match `sft/`. It gets LISTED and counted before it
is deleted, never assumed — the count must read exactly 45.

Frees ~238 GiB, taking the volume to ~123 GiB used and ~272 GiB free against the
~105 GiB A.18 needs. `runs_s` (117 GiB) is left alone: lesson 14's precedent is
that the OOD eval ran directly against it, and the space is not needed.

**This becomes Step 0 of the A.18 pod session** — the volume is only reachable
from a pod, and A.18 needs one anyway. Order, each its own command with eyes on
the previous output (lesson 3): `du` the volume before assuming anything (lesson
14); confirm the Mac holds 46 adapters and the 5 merged; list the 45 directories
the glob matches; delete; re-`du` and gate on ≥ 150 GiB headroom; **only then**
create the ledger.

---

## 7. Desk work before any GPU spend

1. The A.17 confirmations still owed: token counts from
   `20260906-a17-probes/*/responses.jsonl` for §10, and the unexplained 20m37s
   gap in the A.17 arm-B eval. **The fabrication-vs-answer-rate reconciliation is
   now RESOLVED** — see the note at the end of this section.
2. ~~Compute `R(A)`, `sd(A)`, `R(SFT)` on the A.17 frontier hard axis~~ ✅ **DONE
   2026-09-06**, §4. Script `analysis/a18_predicate_constants/hard_axis_constants.py`.
3. ~~Re-ratify `GPU_RUNBOOK.md`~~ ✅ **SUPERSEDED AND CLOSED 2026-09-07.** The
   A.17 text is archived verbatim as `GPU_RUNBOOK_A17_EXECUTED.md` (md5
   `3f7dff58835bcf7711013766df2bf5e3`) and is not launched from.
4. ~~Build `--sft-init` per §5, with tests~~ ✅ **DONE 2026-09-06**, §5.
   ~~Still owed: Daniel runs the Mac suite~~ ✅ **DONE 2026-09-06: 550 passed, 0
   failed**, `test_cloud_runner.py` collecting 70. The torch gap the sandbox
   cannot reach is closed.
5. ~~Resolve the volume blocker~~ ✅ **DONE 2026-09-06** — delete, do not grow;
   §6 carries the reasoning and the Step-0 order. **A.17 pod TERMINATED the same
   day; API confirms zero pods remain and the volume is intact** (500 GB,
   US-WA-1) — the empirical-verification pattern from the S closeout, where key
   deletion was proven by the next call returning 401 rather than assumed.
6. ~~Write the A.18 runbook~~ ✅ **DONE AND RATIFIED 2026-09-07** — new
   `GPU_RUNBOOK.md`, 497 lines, all seventeen standing lessons carried forward by
   EXTRACTION rather than retyping. The τ gate is replaced by a **coefficient
   gate** (15 B1 records at exactly 0.125 / 0.25 / 0.5 plus 5 C1 — a grid whose
   coefficients silently collapse to one value is this campaign's silent-failure
   mode, the direct analogue of A.17's five-zeros risk), and a new **inheritance
   gate** on `ledger.meta['sft_init_fingerprint']`.
   **⚠ A SECOND PHANTOM TOKEN was found in the Step-3 launch command while
   writing it: `python3 cloud_runner.py create`. There is no `create` subcommand
   and no subparsers — that line dies at argparse, and it has sat in this
   lineage's most consequential command for months.** It never bit because every
   real launch used the zero-spend dry-run pattern rather than the text as
   written. Claude's own first draft inherited it AND dropped the
   argparse-required `--price-per-hour` and all three mandatory scale flags; the
   project's flag-existence convention (2026-07-05), which had never been applied
   to this command, caught all four. Both commands now verify clean — 19 flags in
   3a, 9 in 3b, zero undefined — and that check is written into the runbook as a
   standing gate.
7. ~~Ratify the §4 predicate~~ ✅ **RATIFIED 2026-09-07, before any pod and
   before any A.18 data existed.** All three bands as drafted, including the
   0.15 CONFIRMED threshold, which §4 records explicitly as a judgement call
   rather than arithmetic.

**Resolved in passing — the fabrication tension.** The A.17 session flagged an
apparent contradiction: the v2 frontier reports fabrication at 0.00–0.02 while the
endpoint probes show ~90% of hard-unanswerable items being answered. There is no
contradiction. **`eval_config['frontier_axis']` is `easy_unans` for every eval_v2
run** — the v2 set carries the pilot's 100 hard items *and* 100 new easy ones, and
the registered frontier scores the EASY subset by design (this is the discriminable
axis v2 was built to add). The frontier's rates and the probes' hard-item rates are
computed over **disjoint item sets**, so both numbers were right. The hard axis at
n=100 is recoverable from the same responses, which is what §4's constants use.

**The consequence for the write-up is a wording obligation, not a defect:** the
registered v2 FC1 verdicts are stated on the easy axis, where the initialization
already sits at 0.99. That axis is saturated at SFT and remains an arm-separation
measure (B1 sits at 0.000 on it) rather than a capability measure. Any sentence
that reports a v2 refusal rate must name its axis, or it will read as a hard-axis
claim.

---

## 8. What A.18 cannot settle

It tests one penalty *form* (per-claim, `b_variant='claim'`) at one scale (1.4B)
on one task family, against one initialization. It does not test the slope-priced
B2 arm, which is absent from this grid as it was from A.17. It does not address
the enactivist objection, which is not an empirical question and whose
recommended response remains concession rather than defence. And it cannot make
the hard axis less frozen: nothing in Phase 1 has installed discrimination, and
A.18 is not designed to.

**What it can do is close the panel's top-ranked objection with data, in a
direction fixed before the data existed.** That is the whole of its job, and on
the project's own terms it is the last thing Phase 1 owes before the companion
paper is written and FC2 opens.
