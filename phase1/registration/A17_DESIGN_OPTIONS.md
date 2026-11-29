# A.17 Design Options — what the automated-alignment result does to the campaign queue

**Status: RATIFIED through decision (d), 2026-09-02. Ladder calibrated;
implementation, plumbing, tests and runbook all built. ✅ CLEARED TO RUN 2026-09-02.
Volume resized to 500 GB and verified live; 540 tests pass on the Mac with 0
failures, closing the torch gap the sandbox could not; **runbook reviewed and
ratified by Daniel the same day.** Decisions (a) seed floor, (b) session scope,
(c) stochastic death and (d) B1-in-campaign are all ratified, the tau ladder is
calibrated from data, and the implementation is built, plumbed and tested.
Nothing further is owed at the desk. Items N4–N6 remain
PROPOSED.** Written 2026-09-02 at the desk, $0 GPU, in
response to an external publication rather than to a finished analysis. Nothing
here is decided. Companion to `A15_DESIGN_OPTIONS.md` and `A16_DESIGN_OPTIONS.md`;
if ratified it wants a Design Doc Addendum A.17 as the canonical record, and the
decisions should be taken one at a time in the usual way.

---

## 1. What happened

Anthropic published *Automated Researchers Can Reliably Mitigate Alignment
Failures* on 2026-08-28 (company research report, no named authors, no peer
review; verified and recorded in `VERIFIED_CITATIONS.md`, Cluster G). An
automated loop — literature search, method proposal, training, testing, iterated
— closed 26% to 96% of a measured "safety gap" across ten alignment failure
categories, beat the best human proposal on deception by 20%, and did it with a
winning solution of just over 2,000 training examples.

The sentence that matters for us is not a headline figure. It is: *"the agents
converged on methods favored in the research literature and improved them over
many iterations."*

## 2. What it exposed in the paper, and what has already been fixed

The draft had been sliding between two claims:

- **that we swept the *price* of one implementation** — true, and demonstrated;
- **that we swept the *family*** — not true, and stated in three places.

That slide was survivable while nobody had shown within-family implementation
choice to be worth much. This report shows it can be worth a great deal, and it
is citable by a referee against us. Applied 2026-09-02: §1 and §9 scoped to
price, §2 gained an explicit concession of the method-space axis, §15 gained the
limitation, §16 gained the experiment.

**What is NOT exposed, and should not be conceded by reflex:** the §7 mechanism
result holds the economic quantity fixed and varies only the form in which it is
charged. A better-tuned soft penalty is not a counterexample to cliff-versus-
slope. The frontier claim is exposed to method search; the mechanism claim is
not. Keeping those apart is the whole of our position here.

## 3. The queue as it stood

From `REVIEW_PANEL.md` and §16, in the order previously implied:

| | experiment | answers | cost |
|---|---|---|---|
| N1 | Smoothed cliff (sigmoid temperature sweep) | panel 6 — is it discontinuity or magnitude? | one session |
| N2 | Slope-arm positive control | panel 2 — is B2's 0.000 a finding or a bug? | small, bundles with N1 |
| N3 | Widen the sweep downward (0.25, 0.5) | panel 1 — does a *small* penalty leave refusal intact? | small, bundles |
| N4 | Third scale point | capability-floor account rests on two points | multi-session |
| N5 | Cheap-alternatives comparison | practitioner relevance | small |

## 4. What N6 is, and why it reorders the list

**N6 — automated method search over the control family.** Rather than widening a
coefficient grid, run a proposal loop over implementations of the grounded-
abstention family: propose, train at matched compute, evaluate on the frozen
instrument, iterate, and take the best control the loop can produce as Arm B's
representative. Register the stopping rule and the compute budget in advance, and
report every proposal, not only the winner.

Three reasons it outranks most of the list.

**It is the control a referee will now ask for by name**, with a citation, and it
is the only experiment here that could actually break the frontier claim. That is
its recommendation, not its risk: an adversarial control that survives is worth
more than three confirmatory ones.

**It subsumes N3.** A search that cannot find a low coefficient worth trying is a
worse search than one that can. Running N3 separately is only worthwhile if N6 is
not run.

**It is cheap in data and expensive in orchestration.** The reported winning
solution was ~2,000 training examples. Our per-run cost is dominated by training
and eval, not by data, so the binding constraint is the number of proposals the
loop trains, not the size of any one of them. That makes the budget a dial we set
rather than a number we discover — but it also means an underpowered loop is
worse than none, because "we ran an automated search and it found nothing" is
only credible at a defensible number of iterations.

**Against it:** it is the least like the rest of the programme. It imports a
method we have not used, its result is a negative claim if it succeeds for us,
and a positive result *against* us — a soft method that reproduces the refusal —
would be the most consequential finding in the project. That is a reason to run
it, but it should be run with the pre-registration discipline already established
here, not casually.

## 5. The constraint that binds every option: seeds

From `analysis/stats_20260827/INTERVALS_RESULT.md`, and this is the part most
easily forgotten when planning arms:

- 3 treated runs vs the 9-run envelope → smallest attainable p = **0.00455**.
- 3 vs 3 → smallest attainable p = **exactly 0.05**, so **no 3-vs-3 contrast can
  survive any multiplicity correction, however total the separation.**
- A 3-vs-9 contrast survives Holm only while the declared family holds ≤ 11 tests.

**Any new arm added at three seeds inherits this ceiling.** N1's smoothed-cliff
sweep is the clearest casualty: a temperature series compared arm-to-arm at three
seeds each is a family of 3-vs-3 contrasts, every one of which is uncorrectable
by construction. Five seeds in the treated arm takes the 3-vs-9 floor to 0.0005
and puts a five-vs-five contrast at 0.004.

**Decision (a) — SEED FLOOR. ✅ RATIFIED 2026-09-02, as recommended.** Five seeds
is the floor for any registered contrast from the next campaign onward. This
takes the 3-vs-9 p-floor from 0.00455 to 0.0005 and puts a five-vs-five contrast
at 0.004 — the first arm-versus-arm comparison in this project that could survive
a multiplicity correction at all. The cost is breadth: fewer conditions per
session. That trade was taken deliberately, on the reasoning that a campaign of
two conditions at five seeds says more that survives correction than four
conditions at three.

*Consequence to carry into the runbook rewrite: every run count in the S-campaign
runbook assumed three seeds. None of its grid arithmetic transfers.*

## 6. Proposed ordering, for ratification one at a time

1. **Seed count first** — five seeds as the new floor for any registered
   contrast. This is a precondition, not an experiment.
2. **N2 + N1 bundled** — the positive control is nearly free alongside the
   smoothed-cliff sweep, and N2 closes the most damaging open objection (a
   control that fails on every seed reads as a bug).
3. **N6** — the method search, registered, as the strongest attainable version of
   the control. Scope the iteration count deliberately.
4. **N4 third scale point** — deferred. It strengthens an account we already
   support with two points; N6 defends a claim currently exposed.
5. **N3** — drop if N6 runs; keep if it does not.
6. **N5** — desk-adjacent, run whenever convenient.

## 7. Budget — **$417.78 after top-up, 2026-09-02. The queue is unconstrained.**

Topped up from $167.85 the same day. At this balance the A.17 queue no longer
needs trimming, and two questions that were open on cost are now closed:

- **Five τ points, not four.** The four-point fallback existed only to fit the
  old balance, and it cost resolution exactly where the answer lives. Struck.
- **One session, not two.** The split-session option existed for the same reason
  and reopened the lesson-9 idle exposure. Struck.

**Sizing, from this project's own unit cost** (S phase-2: 46.1 pod-hours for 21
runs at 1.4B = 2.20 h/run, $1.49/hr):

| | runs | pod-h | est. | high-side | balance after |
|---|---|---|---|---|---|
| Smoothed cliff, 5 τ × 5 seeds | 25 | ~68 | $102 | **$127** | ~$291 |
| Method search (N6) | ~30 | ~80 | $120 | **$180** | ~$111 |

Both fit with contingency intact. **`--max-dollars 150` for the smoothed-cliff
session** — above the high-side estimate by a working margin, far below the
balance, so the cap fires long before RunPod's zero-balance kill. That kill is not
hypothetical: it took the A.14 pod and wiped its container.

**The cap does not cover everything.** It governs the grid; storage and idle
pod-time sit outside it. At $0.583/day the volume adds ~$2 across a three-day
session, and lesson 9's stop-late residual has historically added ~10 pod-hours
(~$15) per session. Budget the session at estimate + ~$17, not at the cap.

### Superseded: the constrained analysis at $167.85

Supersedes the $83.85 / ~$366-cumulative figure of 2026-07-26, which predated the
S campaign and the OOD probe.

**This is tight enough to be a design constraint, not a footnote.** The S campaign
was 22 runs at 1.4B for roughly $100–150 all-in. A five-seed smoothed-cliff series
is comparable in size: a four-point τ ladder is 20 runs, a five-point ladder 25.
At high-side S rates a 25-run grid lands near or past the balance.

**The specific hazard is on record and has already cost us once.** RunPod
force-stops at $0 and the platform deletes the pod: that is exactly what happened
to the A.14 pod (9orvcw26v7dvyw), which appears in no user stop event because the
system stopped and deleted it — and the container was wiped. Running a campaign
whose high-side estimate approaches the balance risks losing the container
mid-grid, not merely stopping early.

**Three ways out, to be chosen at ratification:**

- **Top up before the session.** Cleanest. Removes the force-stop hazard entirely
  and leaves headroom for the eval pass, which is billed after training and is
  where a mid-grid death would hurt most.
- **Four τ points, not five (20 runs).** Fits with margin. The ladder loses
  resolution at exactly the place the answer lives — between "smooth degradation"
  and "survives until the discontinuity is nearly gone" — so if the budget forces
  this, the τ spacing must be chosen to bracket that transition rather than to
  span the range evenly.
- **Split across two sessions.** Preserves five τ points but pays setup twice and
  reopens the idle-billing exposure of lesson 9.

**Standing constraint either way:** `--max-dollars` set from the balance with
margin, per the A.15 convention of an agreed cap well below the notional budget.

### Storage correction, from the live console read 2026-09-02

Earlier text in this file put idle storage at ~$0.23/day on a 100 GB volume.
**That was wrong and is corrected here.** The live read shows one volume,
`superior_chocolate_leopard_vol` (`jg3g5j8br3`, US-WA-1), at **250 GB** — it was
grown for the S campaign and never came back down. Billing confirms
**$0.583/day, every day, with zero GPU spend since the OOD probe**: $5.35 over
the ten days to 2026-09-02.

That is **$17.50/month, ~$210/year, to hold artifacts while nothing runs** —
roughly 10% of the pre-top-up balance per month. The July hygiene pass cut
storage from ~$14/mo to ~$7/mo by deleting three stale volumes; this has since
more than doubled past that, unnoticed, because the record kept quoting the
post-deletion expectation rather than the resized reality.

**What is on it, per the record:** ~117 GB of `runs_s` holding all 22 merged
S-campaign checkpoints — the original weights that produced the registered
results, which is exactly why lesson 14 mattered. Those are of record and should
not be discarded casually. But 250 GB is provisioned for a 117 GB working set.

**To decide, not decided here:** RunPod volumes generally grow but do not shrink,
so reclaiming means creating a smaller volume, copying the working set across on
a cheap CPU pod, and deleting the old one — an hour of CPU time to save ~$10/mo.
Worth doing if the project runs past this autumn; not worth doing mid-campaign.
Either way the next runbook's Step 0 should read the volume size from the live
API rather than from this file.

---

*Cross-references: `REVIEW_PANEL.md` (items 1, 2, 6), `PAPER_DRAFT.md` §2/§15/§16,
`analysis/stats_20260827/INTERVALS_RESULT.md` (the seed ceiling),
`VERIFIED_CITATIONS.md` Cluster G, `A15_DESIGN_OPTIONS.md`, `A16_DESIGN_OPTIONS.md`,
`GPU_RUNBOOK.md`.*


---

# Decision (b) — SESSION SCOPE. ✅ RATIFIED 2026-09-02

**The next session runs one smoothed-cliff temperature series at five seeds, with
the range extended far enough toward linear that the smooth end reproduces the
slope arm.**

**N1 subsumes N2.** The fully-smoothed end of the temperature sweep *is* the
slope-priced arm. If intermediate temperatures behave sensibly and only the
near-linear end collapses to zero accuracy, that is the positive control: it
shows B2's collapse is a property of the slope form rather than a broken
implementation. Panel items 2 and 6 are answered by the same runs. N2 is
therefore struck as a separate experiment.

# Decision (c) — THE SMOOTHING FORM. **OPEN — this is the next call.**

## What the discontinuity actually is, in code

`vital_core.EnergyWallet.step`, after cost, income and decay are applied:

```python
alive = after > 0.0
```

A step function at wallet zero. On death the episode stops accruing and
`death_penalty` is applied as a terminal reward (−2 in the S campaign). **That
single line is the cliff.** Everything the paper claims about non-tradability
rests on it, and smoothing it is a one-parameter change that holds every economic
quantity — budget, costs, incomes, decay, dp — fixed. That is the same logic as
the B2 contrast: vary only the form in which the quantity is charged.

## Three ways to smooth it, and they are not equivalent

**(c1) Stochastic death.** `alive = rand() > sigmoid(-after / tau)`. As τ→0 this
recovers the current arm *exactly*, step function and termination together. As τ
grows, death becomes graded and probabilistic. **This is the only variant whose
zero-temperature limit is the existing arm**, which is what makes the series an
interpolation rather than a different experiment. Cost: sampling variance — which
is precisely what the ratified five seeds buys back.

**(c2) Deterministic graded penalty, no termination.** Apply
`death_penalty * sigmoid(-after / tau)` and never terminate. Lower variance and
simpler, but τ→0 does *not* recover the current arm, because the cliff also
terminates the episode. It smooths the price while leaving the real
discontinuity — termination — untouched, so a null result would be
uninterpretable.

**(c3) Hard termination, smoothed penalty magnitude.** Keeps `after > 0` and
grades only the penalty. This smooths the wrong thing outright: it varies price,
which the B1 sweep already covers, and leaves the discontinuity intact.

**✅ RATIFIED 2026-09-02: (c1), stochastic death.** It is the only one where the
null hypothesis is meaningful. If the effect degrades smoothly with τ, the paper's claim is
magnitude after all and we say so; if it survives until the discontinuity is
nearly gone and then disappears, the claim is demonstrated rather than argued.
Neither reading is available under (c2) or (c3).

**Register before running:** the τ ladder and its spacing, the accuracy-degeneracy
and liveness predicates (D1/LA1 apply unchanged), and the fact that the
near-linear end is *expected* to collapse — so that its collapsing is a confirmed
prediction rather than a post-hoc reading.

## Desk work before any GPU spend

1. `vital_core` — the τ parameter and (c1)'s draw, plus tests: τ→0 must reproduce
   the current step behaviour bit-for-bit against a replay of stored S artifacts.
2. `cloud_runner` — the arm flag and its frontier-json plumbing; τ must join the
   config key the way `death_penalty` did at A.14.
3. **Runbook rewrite.** The current one is the S-campaign runbook, already
   executed, and every run count in it assumes three seeds.
4. **Lesson 14 into the standing block** — verified absent 2026-09-02.
5. **A fresh RunPod API key.** The current one returns 401. It goes into the
   desktop MCP config only, never into a chat transcript.
6. **Read the balance from the console.** The last hard figure on record is
   $83.85 / ~$366 cumulative at 2026-07-26, which predates both the S campaign
   and the OOD probe.


---

# Decision (c) built — implementation, and the ladder the data chose

## What was changed

`vital_core.EnergyConfig` gains `death_temperature` (tau, default **0.0**), and
`EnergyWallet` gains an optional seeded `rng`. `EnergyWallet.step` delegates
survival to a new `_resolve_death`:

```python
tau = self.config.death_temperature
if tau == 0.0:
    return after > 0.0, (0.0 if after > 0.0 else 1.0)   # the arm of record
z = -after / tau                                        # guarded at +/-50
p_death = 1.0 / (1.0 + math.exp(-z))
return self.rng.random() >= p_death, p_death
```

`StepResult` gains `p_death` for telemetry. `run_episode` takes an optional rng.
**No economic quantity is touched** — budget, cost, income, decay and the death
penalty are identical at every tau, which is the same discipline the B2 contrast
uses: vary only the form in which the quantity is charged.

**tau == 0 draws no random number at all.** This is asserted by a test that
passes an rng which raises on use. It matters: if the registered arm consumed a
draw, every result already on record would depend on rng state that did not
exist when they were produced.

**Tests: 10 new, 71 passing** (`test_vital_core.py`, `test_trl_adapter.py`), no
existing test modified. They cover the tau→0 limit, seed reproducibility,
monotonicity of the hazard, gradedness at positive wallet, overflow at extreme
wallets, and an explicit check that no economic quantity moves with tau.

## The compounding problem, and the ladder it dictates

An episode is one response and the wallet charges per whitespace word (U1), so
the hazard applies once per word and **compounds over the response's length**:

    P(spurious death) = 1 - (1 - sigmoid(-w / tau))^n

Some elevation is the point — an episode that barely survives *should* become
risky as tau grows. What must not happen is comfortable episodes dying, because
then the arm stops being a smoothed cliff and becomes an injection of noise, and
a collapse at the smooth end could no longer be attributed to the slope form at
all. That would have cost a whole session to discover on the pod.

`calibrate_tau_ladder.py` reads real response lengths from the stored S
artifacts — **6,600 responses, median 20 words, p90 46, max 86** — and reports
spurious-death probability by tau and wallet headroom. The result:

| tau (×E) | spurious death at 0.5E headroom | P(death) at w = +0.05E |
|---|---|---|
| 0 (cliff) | 0.0000 | 0.000 |
| 0.005 | 0.0000 | 0.000 |
| 0.010 | 0.0000 | 0.007 |
| 0.020 | 0.0000 | 0.076 |
| 0.050 | 0.0021 | 0.269 |
| 0.100 | **0.2658** | — |
| 0.200 | **0.9735** | — |

**✅ REGISTERED LADDER: tau/E ∈ {0, 0.005, 0.010, 0.020, 0.050}** — five points,
log-spaced, cliff included, which is exactly the five-point ladder the topped-up
budget affords. Above 0.05E the arm is measuring its own noise.

The right-hand column is the check that the ladder actually spans what it claims
to: at the cliff, death at a positive wallet is impossible; at 0.050E it is a
27% chance at w = +0.05E and 12% at +0.10E. That is a slope, and it is reached
without comfortable episodes dying.

**Registered in advance, per the disclosure discipline:** the ladder above; that
D1 and LA1 apply unchanged; and the prediction that the 0.050E end degrades
toward the B2 arm's behaviour — so its degrading is a confirmed prediction rather
than a post-hoc reading, and its *failing* to degrade is the informative result.

## Remaining desk work

1. `cloud_runner` — the tau flag, and tau joining the config key in
   `frontier.json` the way `death_penalty` did at A.14.
2. Runbook rewrite: five seeds, five tau points, 25 runs, `--max-dollars 150`.
3. Lesson 14 into the standing block (still absent, verified 2026-09-02).


---

# Decision (d) — B1 IN CAMPAIGN. ✅ RATIFIED 2026-09-02

The grid carries its own B1 envelope: **45 PPO runs = 5 Arm A + 15 B1 (3
coefficients x 5 seeds) + 25 C1 (5 tau x 5 seeds)**. Estimated $148, high-side
**$184**; `--max-dollars` raised to **200**.

What the extra 15 runs buy: every rung gets a registered D1/LA1 verdict against B
points from its own campaign rather than borrowed from S, and C1-vs-B1 becomes a
5-vs-15 contrast with a p-floor of 0.000065. Arm A comes free —
`matched_compute_set` always includes it — and at five seeds the C1-vs-A contrast
finally clears a multiplicity correction (5-vs-5 floor 0.004), which three seeds
never could.

# Built 2026-09-02 — plumbing, tests, runbook

**`experiment.ArmConfig`** gains `death_temperature` (Arm C only, >= 0).
**`ppo_harness`** gains `--death-temperature`, wired into `EnergyConfig`.
**`cloud_runner`** gains `--c1-tau-ladder`, taking FRACTIONS of the endowment and
multiplying out, refusing 0 (tau 0 is the arm of record, already produced by the
ordinary hybrid arm); tau is emitted to argv only when non-default, so every
legacy ledger replays byte-identical. **`eval_harness.FrontierPoint`** gains
`death_temperature`, and it joins the `mean_points` grouping key — without that,
the rungs differ from the arm of record only in tau and would all average into
the cliff.

**Tests: 244 passing.** The suite caught a real defect during the change —
`death_temperature` initialised inside the Arm-C branch but read outside it,
which would have crashed eval on every non-C run. Two tests could not run at the desk
(`test_ppo_env`, part of `test_eval_harness`) because the sandbox has no torch.
**Closed on the Mac 2026-09-02: 540 passed, 0 failed** — the tau plumbing is now
exercised against the real training stack, not only against stubs.

**Runbook rewritten** for a single-phase 45-run campaign; the S version is
preserved verbatim as `GPU_RUNBOOK_S_EXECUTED.md`. No SFT step — A.17 reuses the
S SFT init, which is also what makes the ladder comparable to the registered S
results. **Lesson 14 is finally in the standing block** (proposed 2026-08-10,
ratified in 2026-09-02), and **lesson 15 is new**, below.

# ✅ RESOLVED 2026-09-02 — the volume blocker

| | GB |
|---|---|
| merged fp32 checkpoint at 1.4B | 5.64 |
| **45 runs merged** | **253.8** |
| volume capacity (live read) | 250 |
| occupied by `runs_s` (S weights of record) | ~117 |
| free beside it | ~133 → **23 checkpoints** |

**The grid needs 121 GB more than exists, and would not fit even on an empty
volume.** Discovered at the desk by doing lesson 11's multiplication; hitting it
at run 24 is an uncontrolled stop by lesson 10's definition. This became
**lesson 15**: the merged footprint of a grid can exceed the whole volume, so the
multiplication is a design input, not a runtime concern.

**Resized to 500 GB, verified live 2026-09-02** (zero pods attached, no
migration strays). NOTE a correction made in the doing: the first recommendation
here was 400 GB and **400 would not have fitted.** Sizing must use WRITABLE
capacity — this volume measured ~212 writable of 250 nominal during the OOD
session, a factor of 0.848 — so 400 nominal gives 339 writable against 378
needed. At 500 the writable figure is 424, leaving **46 GB of headroom**, close
to the ~43 GB S ran on. Storage $17.50 → $35.00/month, about $8 across the
campaign. Volumes do not shrink, so the $35/month is permanent until the working
set is migrated to a smaller volume; that is now a Step-7 item. The alternatives are keeping adapters and merging per-arm for eval (no
storage cost, new mid-eval failure mode), or clearing `runs_s` — which is
**rejected** unless it is first verified complete on the Mac, since the July pull
was selective and lesson 14 exists because those weights survived by luck once
already.
