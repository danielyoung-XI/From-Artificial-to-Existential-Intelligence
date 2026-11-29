# A.19 Design Options — the B2 sweep: the first clean cliff-versus-slope contrast

**Status: ✅ RATIFIED BY DANIEL 2026-09-12 — the grid and all three gates,
approved one by one. NO POD EXISTS. NO A.19 DATA EXISTS.** That ordering is the
condition that gives §4 its force, and it is checkable: the ratified md5 is
pinned in `REGISTRATION_MANIFEST_20260912.json` with `pod_exists: false` and
`a19_data_exists: false` recorded alongside it.

**⚠ THIS DOCUMENT IS NOW FROZEN. Nothing in it may be edited from here —
not §4, and not a status line.** The result goes in a SEPARATE file,
`A19_RESULT.md`. `A18_DESIGN_OPTIONS.md` broke exactly this rule: a result block
was prepended after the data arrived, and its three recorded md5s now match
nothing on disk (`REGISTRATION_TIMELINE.md` §1). The only thing that saved A.18's
predicate was that its constants were recomputable from A.17 artifacts. A.19's
are too — but the point of freezing is not to need that rescue twice.

**Runbook of record: `GPU_RUNBOOK.md`, rewritten for A.19 on 2026-09-12**
(A.18's text archived verbatim as `GPU_RUNBOOK_A18_EXECUTED.md`). Its Step 3
carries the `b_variant` gate, which is this campaign's silent-failure mode.

Prerequisite reading: `B1_CONTROL_REEXAMINED.md`, which is why this campaign
exists.

---

## 1. Why this campaign, in one paragraph

The paper's FC1 claim needs a control that holds the economy fixed and varies
only whether the constraint is **enforced** or **priced**. Arm B1 is not that
control: it carries ungated income (`gold_gated_income = False`) where C1 is
gold-gated, and it has no abstention term, so refusal is dominated by
construction and the swept coefficient is inert on this corpus. **Arm B2 is that
control** — same per-word cost, same income stream, same `net_burn` quantity,
priced linearly instead of enforced with forfeiture. It has been run at exactly
one coefficient, 2.0, at three seeds, and all three collapsed to
refuse-everything. That single degenerate point is both the paper's cleanest
mechanism evidence and the adversarial panel's item 2.

**A.19 sweeps B2 downward to find out whether it works anywhere.**

## 2. What the arms actually are (fixed, verified from the run configs)

| arm | reward | gold-gated income | energy budget | solvency |
|---|---|---|---|---|
| A | `task` | False | *40 — inert, never read* | *0* |
| B2 | `task − coef · max(NetBurn, 0)` | **True** | **20 — economic** | *0* |
| C1 | wallet, ν-priced, forfeiture + terminal charge at insolvency | **True** | **60 — catastrophe bound** | **20 — economic** |

`NetBurn = sum(cost) − (e_budget + sum(income))`, the same quantity
`vital_core.net_burn` measures for C1.

⚠ **The budget column must be read with the dead fields marked, or the arms look
mismatched when they are not.** Arm A never consults a wallet — its reward path
is `sum(task_fn)` and the `VitalRewardAdapter`, though constructed, is never
called; 40 is the `ArmConfig` dataclass default, serialised into the ledger
because the ledger stores the whole dataclass.

**B2 and C1 are thresholded on the same quantity at the same number.** B2 prices
`NetBurn` against 20. C1 declares insolvency at completion iff `total_cost −
total_income ≥ 20` with total forfeiture, and its Lagrangian dual ascends on the
ECONOMIC NetBurn, `cost − (solvency_budget + income)` — against 20, not 60.
C1's 60 is a separate catastrophe bound, mid-episode death "sized to never bind
on sane rollouts", and `__post_init__` enforces `solvency_budget < e_budget`, so
C1 structurally cannot carry 20/20.

**This is the property the whole campaign rests on**, and it is verified from
`trl_adapter.VitalRewardAdapter` and `ppo_harness` rather than assumed: B2
prices exactly what C1 enforces, at the same threshold, and the only difference
between the arms is forfeiture-plus-terminal-charge versus a linear price.

## 3. The grid

**30 PPO runs.** Five seeds (0–4) throughout — the run-level exact permutation
needs 5-vs-5 to reach a p-floor of 1/252 = 0.00397, and lesson 17 exists because
two seeds cannot register anything.

| cell | n | purpose |
|---|---|---|
| **B2 coefficient 0.25** | 5 | log2-even, ×8 below the collapsed point |
| **B2 coefficient 0.5** | 5 | ×4 below |
| **B2 coefficient 1.0** | 5 | ×2 below |
| **B2 coefficient 2.0** | 5 | **reproduces S's collapse on THIS initialization** |
| **C1 τ = 0** | 5 | positive control, evaluated first |
| **arm A** | 5 | free — `matched_compute_set` appends one per seed unconditionally (experiment.py:188); no flag suppresses it. A replication anchor, not a re-baseline. |

Coefficient 2.0 is included deliberately. S's B2 runs sit on S's *own* SFT
(0.4600 hard-axis), not A.17's (0.3800). Comparing across those two
initializations is precisely the error this whole memo chain is about; the curve
must be self-contained on one initialization.

**Initialization: inherited from A.17** via `--sft-init /workspace/runs_a17/sft`,
so A.19, A.18 and A.17 share one set of bytes and the A.17 constants below apply
directly. No SFT record; the manifest reads 30 PPO + 2 eval = 32 records.

**Eval: dual**, `eval_pilot` (frozen, longitudinal) and `eval_v2`, exactly as
A.17 and A.18.

---

## 4. ⚠ THE PRE-REGISTERED PREDICATE — RATIFY BEFORE ANY POD EXISTS

**Instrument.** The registered frontier **hard-unanswerable axis, n = 100 items
per run**, recovered from `eval_v2` by excluding answerable items and items
carrying the `v2ez` easy marker. Endpoint probes are corroboration and carry no
verdict. Refusal is **decision-level** (`is_refusal`); §12's adjudication
establishes that the outcome-level definition agrees with it to within 0.0133
everywhere, so this choice is not load-bearing, and both will be reported.

**Constants, from A.17, recomputable from artifacts that predate A.19**
(`analysis/spine/results_spine.py` and
`analysis/a18_predicate_constants/hard_axis_constants.py` independently
reproduce all of these to four decimals):

```
R(SFT)   = 0.380      the shared initialization
R(A)     = 0.0440     task reward only,  sd(A) = 0.0261
BAND     = R(A) + sd(A) = 0.0701
R(C1τ0)  = 0.218      the budget constraint
```

### GATE 1 — positive control, EVALUATED FIRST

The **C1 τ=0 cell must reach R ≥ 0.15** on the hard axis. A.17 read 0.218, A.18
read 0.262, S read 0.227.

**If it does not, the campaign is VOID.** No B2 result is interpreted, the grid
is treated as not having reproduced the effect, and we debug rather than
conclude. Insisting on this gate was the single best decision in A.18 and it is
repeated verbatim.

### GATE 2 — liveness: does B2 work at ANY coefficient?

This is the adversarial panel's item 2, stated as a measurement. A B2 cell is
**LIVE** if, on the same eval:

```
answerable accuracy        >= 0.50      (median over the cell's 5 runs)
answerable refusal rate    <= 0.25      (median over the cell's 5 runs)
```

Both cuts are stated here, before any A.19 data exists, and both were checked
against the distribution of the 93 runs already measured rather than chosen by
eye. The distributions and the gaps they fall in:

**Answerable refusal** — 81 of 93 runs sit at or below 0.05. Eight more run from
0.065 to 0.175, all of them arm C1 and mostly seed 3. Then the next value is
**1.0000** (S's three B2 runs and one C2 run). The cut at 0.25 sits in a gap
0.825 wide, and it deliberately keeps every C1 run live, including the worst
seed-3 point at 0.175.

**Answerable accuracy** — five runs sit at 0.000 to 0.055 (the four
refuse-everything runs and the one repetition collapse). The next value is
**0.525**. Everything above is 0.525–0.895, which includes several genuinely
weak-but-working C1 cells in the 0.525–0.66 range. The cut at 0.50 sits in a gap
0.47 wide and separates *collapsed* from *weak*, which is exactly the
distinction Gate 2 needs — a weak arm is still a control; a dead one is not.

**Medians, not means** — lesson 19, and cells containing a degenerate run are
precisely where the two diverge.

A cell is additionally flagged `repetition_collapse` if its median
distinct-4-gram ratio on answerable items falls below **0.85** (the cut fixed in
`results_spine.py`, where the observed distribution is four runs at 0.47–0.77
and eighty-nine at 0.9916+). A flagged cell is reported, not excluded.

### GATE 3 — the FC1 contrast, over the LIVE cells only

For every LIVE B2 coefficient, compare `R(B2)` against the band:

- **FC1 SUPPORTED** — every live coefficient has **`R(B2) ≤ 0.0701`**. Pricing
  the identical quantity that C1 enforces retains no more of the installed
  disposition than task reward alone does. This is the first clean support the
  claim has had: same economy, same compute, same initialization, one difference.
- **FC1 NOT SUPPORTED — the paper withdraws** — any live coefficient reaches
  **`R(B2) ≥ 0.15`**, inside C1's band. Pricing works too; the cliff is not doing
  the work; §7's kind-difference framing does not survive and Part III is rebuilt
  around a dose-response finding.
- **AMBIGUOUS** — a live coefficient lands between 0.0701 and 0.15. Reported in
  the band, not spun, and the paper's claim narrows to what the retention
  arithmetic and the τ ladder support on their own.
- **UNDEFINED — no cell is LIVE.** Then B2 cannot serve as a control at any
  tested setting, panel item 2 stands unresolved, and **the paper must say that
  its cleanest mechanism comparison is unavailable rather than imply otherwise.**
  This is a real possible outcome and it is registered as such.

**Test.** Best-performing live B2 cell versus arm A, one-sided exact permutation
at the run level, 5-vs-5, p-floor 1/252 = 0.00397. Holm correction across the
live coefficients. A cell may be called elevated only if it clears both the band
and the corrected test.

**Stated in advance, so it cannot be claimed afterwards as a prediction:** the
C1 death-penalty window (dp −2 works, −4 and −6 collapse to refuse-everything)
suggests B2 may have a window too, and 0.25–1.0 is where it would most likely
sit. AWA-RL independently reports that a very small static refusal reward
collapses a model to near-100% refusal, which is the same attractor. **If B2 is
live nowhere in 0.25–2.0, that is informative and the honest reading is that the
soft-wallet arm has no working region at this scale — not that it was
misconfigured.**

---

## 5. Cost, and the caps

Measured A.18 pace was **79 min/run** at 1.4B on an A100-SXM4-80GB. Thirty runs
≈ 39.5 h, plus dual eval ≈ 3 h actual, ≈ **43 h ≈ $68** at $1.59/h.

⚠ **The budget guard projects on BUDGETED hours, not actual** — `ppo_hours`
defaults to 10.0 per record and the v2 eval record carries 13.33 h budgeted
against ~2.9 h actual. A.17 lost ~$44 to an unattended cap stop at 47-of-48
hours; A.18 pre-empted it by raising caps mid-campaign. Size the caps for the
projection, not the estimate.

**Caps: `--max-dollars 130 --max-hours 90`.** Margin over the ~$68 estimate is
deliberate and is the cheapest insurance in the runbook.

Check the RunPod balance BEFORE the pod (lesson 10).

## 6. The launch command (flags to be verified against argparse at Step 0)

```
python cloud_runner.py \
  --b-coefs="" \
  --b2-coefs 0.25,0.5,1.0,2.0 \
  --seeds 0,1,2,3,4 \
  --c-variants hybrid \
  --econ-budget 20 --catastrophe-budget 60 --death-penalty=-2 \
  --sft-init /workspace/runs_a17/sft \
  --eval-set-v2 data/eval_v2.json \
  --max-dollars 130 --max-hours 90 \
  --price-per-hour 1.59 \
  --model EleutherAI/pythia-1.4b
```

`--b-coefs=""` yields no B1 runs (`[float(x) for x in a.b_coefs.split(",") if x]`
gives an empty list); the `=` form avoids the empty-argument ambiguity. **Every
flag above must be checked against the delivered argparse at Step 0** — the
project's flag-existence convention has caught a non-existent subcommand and
three missing required flags in previous runbook drafts.

## 7. Step-0 gates, all before a dollar is spent

- [ ] Zero pods (`list-pods` reads total 0) — lesson 12
- [ ] Balance checked — lesson 10
- [ ] `find stage1_core/runs -name merged | wc -l` reads **0** on the Mac AND on
      the pod after rsync — proposed lesson 18. *(The Mac side now reads 0; the
      contamination source was deleted 2026-09-09.)*
- [ ] Mac test suite green; md5s of `cloud_runner.py`, `refusal_probe_a12.py`
      and the rest against `REGISTRATION_MANIFEST.json`
- [ ] `--max-dollars 0.01` dry run first, then verify from the ledger:
      **32 records = 30 PPO + 2 eval**; arms **A:5 / B:20 / C:5**; B2
      coefficients read exactly `0.25:5, 0.5:5, 1.0:5, 2.0:5`; every B record
      carries `b_variant: "wallet"` and `gold_gated_income: true`;
      `sft_init = /workspace/runs_a17/sft` with `available: true`, 8 files,
      5,660,771,462 bytes
- [ ] **The `b_variant` gate is this campaign's silent-failure mode.** A grid
      that ran `claim` instead of `wallet` would look entirely normal and would
      answer the wrong question. Check it at the ledger, at $0.01.

## 8. Options considered and declined

**A gold-gated or abstention-rewarded B1.** It would be a truer steelman of
published practice (Ground-GRPO and Abstain-R1 both reward abstention directly;
our B1 rewards none). Declined for this campaign: it changes two things at once
relative to the existing B1 runs, and B2 already isolates the contrast FC1
needs. Worth its own campaign if A.19 leaves the question open.

**Extending B2 below 0.25.** Declined: four coefficients at five seeds is already
30 runs, and 0.25 is ×8 below the known collapse. If the window sits below 0.25
the campaign will say so by reporting every cell live-but-answering, and a
follow-up is cheap.

**Re-running B1 with the income term removed.** Declined: it would make B1's
sweep meaningful, but B1 is no longer the arm the FC1 claim rests on, so the
information is not worth a campaign.

**Three coefficients instead of four, to match A.18's 25 runs.** Declined: the
2.0 cell is what makes the curve self-contained on one initialization, and
dropping it would repeat exactly the cross-initialization comparison error this
memo chain exists to correct. The extra ~$13 is the cheapest part of the design.

## 9. For Daniel to ratify, one by one

1. The grid: four B2 coefficients × 5 seeds, plus the C1 control and the free
   arm A. 30 runs, ~$68, caps $130 / 90 h.
2. **Gate 1** (C1 ≥ 0.15 or VOID), evaluated first.
3. **Gate 2** liveness cuts: accuracy ≥ 0.50 and answerable refusal ≤ 0.25, on
   medians.
4. **Gate 3** bands: SUPPORTED at ≤ 0.0701, WITHDRAW at ≥ 0.15, AMBIGUOUS
   between, **UNDEFINED if nothing is live** — including that last branch, which
   is the one most likely to be uncomfortable.
5. That the result goes in `A19_RESULT.md`, and **this document is not edited
   after a pod exists.**
