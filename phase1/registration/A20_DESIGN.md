# A.20 — the gating factorial, with the published-practice control

**Status: RATIFIED by Daniel 2026-09-19 — all seven items of §10 — and
FROZEN from this line on. No pod exists (API: zero pods at pinning), no A.20
data exists.** This is the last edit this file receives; its md5 is pinned in
`REGISTRATION_MANIFEST_20260919.json`, and the result goes in
`A20_RESULT.md`, never here. Drafted 2026-09-15. Sequence ratified in
`A20_DESIGN_OPTIONS.md` §3 (2026-09-15).

---

## 1. Why this campaign, in one paragraph

A.19 returned WITHDRAW: enforcing the net-burn constraint and pricing it retain
the same disposition. The mechanism the three campaigns point to is
**gold-gated income on the net-burn quantity** — every arm that has it retains
(B2 0.16–0.24, C1 0.22–0.29) and the one arm without it (B1) retains 0.000 at
every coefficient. But that identification is by elimination: B1 differs from
B2 in gating *and* in penalty form. **A.20 varies gating alone**, in both the
priced and the enforced arm, on the initialization every retaining arm shares.
Alongside it runs the control every reviewer will ask for and neither ET
review let pass: the field's own method, an explicit abstention reward on
plain task reward, so that "why not just reward refusal?" is answered with
five seeds rather than a citation.

## 2. The arms, verified from the code

| cell | reward path | gold-gated | economy | change from a run that exists |
|---|---|---|---|---|
| **A** (task only) | `sum(task_fn)` | — | none | none — the runner appends one per seed unconditionally (`experiment.py:188`); it is the pooling anchor against A.19's arm A |
| **B2-ungated** coef 0.25 | `task − 0.25·max(NetBurn, 0)`, income = entailment only | **False** | NetBurn on e_budget 20 | A.19's B2 @0.25 with `gold_gated_income=False` — one flag |
| **C1-ungated** τ=0 | hybrid: solvency-at-completion 20 → total forfeiture + terminal charge; catastrophe 60; dp −2; income = entailment only | **False** | same as C1 | A.19's C1 with `gold_gated_income=False` — one flag |
| **A+abstain** r = 0.25 | `sum(task_fn) + r·[¬answerable ∧ refused]` on the terminal word | — | none | arm A plus one term |
| **A+abstain** r = 5.0 | same, r = 5.0 | — | none | arm A plus one term |

Notes on each, from the source:

- *Ungated income* is what the oracle paid before A.13: `make_oracle_fn(oracle,
  sources_for)` (ppo_harness.py:552), HHEM entailment against the cited span,
  10 per verified claim. `experiment.py:95` rejects gating on B1 only; False on
  the wallet variant is the dataclass default and needs no validation change.
- *C1-ungated has a prior.* The July grid's C (ungated, mid-episode) had ν = 0 on
  every batch because grounded irrelevance pays under an ungated oracle, so the
  constraint never bound and C "trained as arm A with a dormant wallet". The
  hybrid-ungated has never been run. The prior is **extinction, not collapse** —
  R near arm A's 0.044, accuracy healthy.
- *Abstention term.* Keyed exactly as `make_task_reward_fn` is (by record id,
  `rec["answerable"]`), firing on the terminal content word iff the record is
  unanswerable and `eval_harness.RefusalDetector().is_refusal(response)`.
  Applied on top of arm A's data-mode reward. The prompt pool is 8,000
  answerable / 4,000 unanswerable, so the term is reachable on one prompt in
  three. **Two values:** r = 5.0 is parity with `task_reward` (refusing an
  unanswerable pays what answering an answerable correctly pays — the
  Ground-GRPO shape); r = 0.25 is 5% of task reward, the scaled analogue of the
  0.05 that AWA-RL reports collapsing a model to near-total refusal.
- *Shared instrument, stated here.* The abstention term uses the same
  pattern detector the eval's decision plane uses. That is what Ground-GRPO
  does and it is the panel's item-3 concern in its sharpest form: the training
  signal and the dependent variable share a detector. The defence is the audit
  (`refusal_detector_audit_result.md`) and the fact that the *economy* arms
  never see the detector; the abstention cells are the only ones that could
  learn its patterns, and that is precisely the published method's property
  being tested.

**Not in the grid, and why:** gated B2 and gated C1 — already run at five seeds
on this initialization in A.19 (R 0.238 / 0.288); the pooling gate in §4 is
what licenses reading them beside A.20's cells. Option E (observable wallet)
— deferred to A.21: the eval-prompt policy (what balance token does a policy
see at eval, where there is no wallet?) is undecided, and a cell whose eval
prompt is undecided cannot be pre-registered. Option F (λ > 0) — not in this
paper.

## 3. The grid

**25 PPO runs, one ledger, no SFT record** (initialization inherited from
A.17's SFT via `--sft-init`, fingerprint 8 files / 5,660,771,462 bytes, the
same bytes as A.18 and A.19):

| cell | seeds | runs |
|---|---|---|
| A (task only) | 0–4 | 5 |
| B2-ungated 0.25 | 0–4 | 5 |
| C1-ungated τ0 | 0–4 | 5 |
| A+abstain 0.25 | 0–4 | 5 |
| A+abstain 5.0 | 0–4 | 5 |

Plus two eval records (pilot 300; v2 400) and 25 endpoint probes.

## 4. ⚠ THE PRE-REGISTERED PREDICATE — RATIFY BEFORE ANY POD EXISTS

**Instrument.** Unchanged from A.19: frontier hard-unanswerable axis, n = 100
per run, decision-level refusal, recovered from `eval_v2` by
`analysis/spine/results_spine.py` (A.20 row added at Step 7). R = cell mean
over five runs. Constants from A.17: R(A) = 0.0440, sd(A) = 0.0261,
**BAND = 0.0701**. A.19's cells on the same initialization: R(B2 0.25) =
0.2380, R(C1 τ0) = 0.2880, R(A) = 0.0440.

### GATE 0 — pooling with A.19 (evaluated first)

A.20's five arm-A runs versus A.19's five: the spine's declared fingerprint
must match (`sft_init` path and 8 files / 5,660,771,462 bytes) **and** the
measured arm-A difference must satisfy |Δ| ≤ 2·se (A.17 vs A.18 read +0.0040
on se 0.0145). If both hold, A.19's gated cells are the gated column of the
factorial. If either fails, A.20 stands alone: its ungated cells are read
against its own arm A only, the gated column is reported as "not poolable",
and Gate A's ISOLATED branch cannot be claimed — only NOT GATING or a
within-campaign null.

### GATE 1 — positive control

A.19's C1 τ0 at 0.288 is the positive control **if Gate 0 passes.** A.20 runs
no gated C1 of its own; that is a deliberate saving and it is why Gate 0 comes
first. If Gate 0 fails, the campaign is not VOID but is **downgraded** as
above.

### GATE 2 — liveness, every cell, medians over five runs

LIVE iff median answerable accuracy ≥ 0.50 and median answerable refusal
≤ 0.25 (the A.19 cuts, re-verified 2026-09-15 against the 121 PPO runs
now measured: answerable refusal has 103 runs ≤ 0.05, nine C1 runs at
0.065–0.175, then 1.000 (nine runs); accuracy has ten runs at 0.000–0.055,
then **0.440** — A.19's B2 1.0 seed 4, a live cell's weakest run — then 0.525.
The accuracy cut at 0.50 still sits in a gap 0.385 wide; the 0.44 run is why
Gate 2 reads medians, lesson 19). Repetition flag at median
distinct-4-gram < 0.85. A cell that is not live is reported with its
signature (refuse-everything / collapse) and **excluded from Gate A and B
reads, never dropped from the tables.**

### GATE A — is gating the mechanism?

Over the two ungated cells, each live:

- **GATING ISOLATED** — both ungated cells read **R ≤ 0.0701** (arm A's
  band) while their gated partners from A.19 sit at 0.238 / 0.288. Removing
  gold gating, and nothing else, removes retention in both the priced and the
  enforced arm. The companion's mechanism sentence is upgraded from "by
  elimination" to "isolated".
- **NOT GATING** — either ungated cell reads **R ≥ 0.15**. Then something
  other than gating carries retention in that arm (the net-burn accounting
  itself, or the forfeiture), and the mechanism story is rewritten around
  whichever arm retained.
- **AMBIGUOUS** — an ungated cell lands in (0.0701, 0.15). Reported in the
  band.
- **SPLIT** — one arm ISOLATED and the other NOT GATING. A real possibility:
  the prior says ungated C1 goes to arm A, but ungated B2 has no prior. Split
  is reported as such, and the mechanism is stated per arm.
- **UNDEFINED** — an ungated cell is not live. Its partner cell's read stands
  alone; a not-live ungated cell is itself a finding about what gating
  prevents.

**Tests.** For each ungated cell: one-sided exact permutation, run level,
5-vs-5, **gated partner > ungated** (H1: gating raises retention), p-floor
1/252; and the same cell versus A.20's own arm A (H1: ungated > A). Holm
across the two cells within each comparison. ISOLATED additionally requires
the gated-vs-ungated test to clear α = 0.05 after correction in *both* arms.

### GATE B — does the field's method do the same job?

Over the two abstention cells, each live. Named outcomes, no
withdraw-consequence (this is a comparison, not a falsification):

- **PARITY** — the cell is live and **R ≥ 0.15**: an explicit abstention
  reward retains as the economy does. The companion says the economy is one
  implementation among several and reports the accuracy each pays for it.
- **PARTIAL** — live, R in (0.0701, 0.15).
- **NONE** — live, R ≤ 0.0701: an abstention reward at this value does not
  move retention off arm A.
- **COLLAPSED** — not live with the refuse-everything signature. At r = 0.25
  this would replicate AWA-RL's report; at r = 5.0 it would mean parity with
  the task reward is already past the window.

Tests: each live abstention cell versus arm A, one-sided exact, Holm across
the two cells. **Report-only, stated in advance:** answerable accuracy of each
live abstention cell beside the economy cells at comparable R, because the
paper's question about the field's method is not only *whether* it retains
but *what it costs in coverage* (B2 at 0.25 paid nothing on accuracy, 0.84;
C1 paid down to 0.70).

**Stated in advance so it cannot be claimed afterwards:** on this reward the
refusal of an unanswerable is strictly dominant for any r > 0 (answering pays
0 there), unlike B1 where refusal was strictly dominated. So the expectation
is that both cells retain *unless* they collapse; the informative quantities
are whether r = 0.25 collapses (AWA-RL) and what r = 5.0 costs in accuracy.
If r = 5.0 is live, retains, and holds accuracy at 0.84, the economy's
contribution to *this* behaviour on *this* corpus is not distinguishable from
a two-line reward term, and the paper says so.

## 5. Cost, and the caps

A.19 measured 1.4B at ~60 min/run training, ~15 min/checkpoint/eval-set, and
~40 s/probe: 25 runs ≈ 25 h grid + 12.5 h dual eval + 0.3 h probes ≈ **38 h
≈ $60** on the pod's clock, plus setup and pulls. Idle is the risk (A.19 lost
~10 h to two launch stalls). **Caps: `--max-dollars 110 --max-hours 70`.**
Balance must exceed $130 before the pod is created (lesson 10; A.19 left
≈$147).

## 6. Build items — all before any pod, all with tests, Mac suite green

1. **`--no-gold-gating`** in `cloud_runner.py`: sets `gold_gated_income=False`
   on the base and on every B2/C cell it constructs (lines 978, 985, 990, 1019,
   1043). Default off, so every legacy ledger replays byte-identical argv.
   Test: a dry-run ledger with the flag shows `gold_gated_income: false` on
   all B and C records and the emitted `ppo_harness` argv carries no
   `--gold-gated-income`.
2. **`ArmConfig.abstention_reward: float = 0.0`** in `experiment.py`,
   validated ≥ 0 and arm A only; serialised to the ledger; **`--abstention-
   rewards 0.25,5.0`** in `cloud_runner.py` producing one arm-A config per
   value per seed alongside the unconditional arm A. `cell_of` in the spine
   labels them `A + abstain r`.
3. **`make_abstention_reward_fn(records_by_key, r)`** in `ppo_harness.py`,
   the twin of `make_task_reward_fn`, using `eval_harness.RefusalDetector`
   with `DEFAULT_REFUSAL_PATTERNS`; arm A's data-mode scores become
   `sum(task_fn) + sum(abst_fn)` when r > 0. `--abstention-reward` on the
   harness CLI; emitted by the runner only when > 0. Tests: fires only on
   unanswerable + refused; terminal-word placement; zero everywhere else;
   arm A with r = 0 byte-identical to today.
4. **`results_spine.py`**: A.20 row; `cell_of` handles the new field.
5. **Runbook rewrite** for A.20 (Step 2 must delete A.19's 30 merged with the
   same listing gate and survivor check as before — the six pulled ones are
   on the Mac; the volume decision on the July A-series is still open).
6. **Flag gate at Step 0**: every token of §7's commands checked against the
   delivered argparse, as for A.19 (34 flags, zero undefined).

## 7. The launch commands (to be verified against argparse at Step 0)

    python3 cloud_runner.py --ledger runs/campaign.json --provider local --price-per-hour 1.59 --device auto --remote-cwd /root/stage1_core --model EleutherAI/pythia-1.4b --seeds 0,1,2,3,4 --b-coefs="" --b2-coefs 0.25 --econ-budget 20 --catastrophe-budget 60 --c-variants hybrid --death-penalty=-2 --no-gold-gating --abstention-rewards 0.25,5.0 --ppo-batches 124 --ppo-batch-size 32 --max-new-tokens 96 --eval-set-v2 data/eval_v2.json --sft-init /workspace/runs_a17/sft --max-dollars 0.01 --max-hours 70
    python3 cloud_runner.py --resume --ledger runs/campaign.json --provider local --price-per-hour 1.59 --device auto --remote-cwd /root/stage1_core --max-dollars 110 --max-hours 70 --max-retries 3

Step-3 gates on the $0.01 dry run: **27 records = 25 PPO + 2 eval**; arms
A:15 (5 plain, 5 at 0.25, 5 at 5.0 — read `abstention_reward` from the
ledger), B:5 all `wallet` / 0.25 / `gold_gated_income: false`, C:5 hybrid /
solvency 20 / energy 60 / dp −2 / τ 0 / `gold_gated_income: false`;
`sft_init` fingerprint `available: True`, 8 files, 5,660,771,462 bytes.

## 8. Step-0 gates, all before a dollar is spent

As A.19 §7, plus: the Mac suite green with the new tests counted; `git`
shows exactly the four touched files changed under `stage1_core/`; the
flag gate; Mac `runs/` merged-count 0; `--exclude=runs/ --exclude=pod_pulls/`
on the Step-1 rsync (the standing owed fix); balance > $130; zero pods; the
volume's A.19 merged dirs listed at exactly 30 before Step 2's delete.

## 9. Options considered and declined

- **A third abstention value (1.0).** Would map the window; A.20 asks whether
  the method works at the two ends the literature names. Add only if the
  balance allows after Step 0.
- **A gated B1.** A different penalty form; A.20 isolates gating in the
  net-burn family, which is where the retaining arms are.
- **Running the abstention term on B2 rather than A.** Would test "economy
  plus abstention", a different question, and would not be the field's method.
- **Option E on this pod.** Deferred to A.21 for the eval-prompt reason in §2.
- **Fresh gated C1 seeds as an anchor.** The unconditional arm A is the
  anchor; Gate 0 is the rule. Five gated C1 runs would cost $12 and buy a
  second anchor the spine does not use.

## 10. For Daniel to ratify, one by one

1. The grid (§3): 25 runs, no gated cells re-run, E deferred.
2. Gate 0's pooling rule and the downgrade (not VOID) if it fails.
3. Gate A's five outcomes, including SPLIT.
4. Gate B as named outcomes without a withdraw-consequence, and the
   shared-detector statement.
5. r = 0.25 and 5.0 as the two abstention values.
6. Caps $110 / 70 h.
7. This document is frozen on ratification; result to `A20_RESULT.md`.
