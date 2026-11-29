# A.15 Design Options — the next campaign, the C-side liveness amendment, and the Arm-A retention observation

**Status: RATIFIED 2026-07-26 (desk session, $0 GPU; all three decisions 1-by-1
with Daniel, each as recommended).** Companion to `A13_DESIGN_OPTIONS.md`,
`A13_1_DESIGN_OPTIONS.md`, and `A14_DESIGN_OPTIONS.md`. Canonical record = Design
Doc Addendum A.15. Nothing here changed a registered result or spent GPU; this was
the pre-ratification option analysis for the three items Addendum A.14.1 §4/§5
placed on the A.15 agenda.

**Ratified outcomes:** (a) **S** — the 1.4B scale campaign, structured
recalibrate-then-grid with the S-phase-1 probe/telemetry pass as a hard gate
before any grid spend; (b) **LA1** — the symmetric C-side liveness amendment
(no verdict where C answerable accuracy is exactly 0.0), prospective; (c) **AA1**
— the Arm-A partial-retention observation carried as a report-only note, no design
change. H, P, R0 (campaign) and LA2/LA3/defer and AA2/AA3 rejected as analyzed
below.

**Ratified same session, after the scale-plumbing audit (§2 "S-ops"):** the
volume resizes to **200 GB**; the Mac pull becomes **adapters for all arms plus
merged weights only for the claim-bearing ones** (~34 GB, not ~124 GB); and the
**full 21-run grid stands** (no B1-sweep trim), with cost managed by pod-stop
discipline. All three rest on figures SCALED from 410M and are re-confirmed by
S-phase-1's measurements before the grid commits.

**Three decisions on the table:**
- **(a) The next campaign** — what A.15 actually runs, now that the deferred
  "designed against the N1+N2 result" item is unblocked (that result exists:
  registered `kind` ×3 live seeds on the v2 decision plane, A.14.1).
- **(b) The symmetric liveness amendment (LA)** — extend D1 to the C side so a
  refuse-everything C point does not draw a vacuous `kind` verdict (the
  A.14.1-recorded mirror artifact). Prospective, never retroactive.
- **(c) The Arm-A partial-retention observation** — how the project treats the
  new report-only finding that task-only PPO did NOT fully extinguish installed
  easy refusal in the A.14 sibling (A endpoints 0.50/0.58/0.78).

Each decision is independent; (b) and (c) are small and near-settled by the
record, (a) is the substantive one. Recommendation is stated per item and marked;
rejected options are kept on record per project convention.

---

## 1. Context — where FC1 stands after A.14.1

Standing state (A.14.1 §5): installation solved (A.12), retention solved and
replicated (A.13.1 → A.14). **FC1 now carries registered evidence at 410M on the
discriminable (easy-unanswerable) axis** — v2 decision plane, C1 dp −2 reads
`kind` at margins 0.93/0.92/0.87 on live points, demotion condition did not fire,
D1 in force. Two things remain open, and they set the whole A.15 campaign
question:

1. **Hard-axis discrimination is unsolved at 410M** (frozen eval_pilot still
   'degree', margin 0.00, all planes, both campaigns). By the frozen test's own
   ratified terms (Draft A, A.13.2 §3) FC1 remains *untested* there. The open
   scientific question is whether this is a **capability floor** — a 410M simply
   cannot tell adversarially answer-shaped unanswerables apart under any regime —
   or a training-reachable gap. 2,000 hard unanswerables in SFT still yielded
   ≤0.44 refusal, which points at capability, not exposure.
2. **The registered `kind` result lives on an instrument amended after the
   phenomenon was first observed.** Registration preceded the grid scored on it
   and the frozen comparator runs alongside forever, but a critic is entitled to
   weigh that history (abstract, Weaknesses). The honest answers on record are
   the replication already run (fresh sibling/seeds/items) and any further
   replication.

The A.14 campaign deliberately **deferred 1.4B** ("designed against the N1+N2
result… far more interpretable AFTER a v2-registered 410M result exists," A.14 §4
N4). That precondition is now met. So the A.15 campaign choice is really a choice
about which open question to spend the next ≈$100–150 on.

Budget check: ≈$366 spent of $1,000 (A.14.1 §6); ≈$630 remains. Any single
option below fits; not all of them do in sequence.

---

## 2. Decision (a) — the next campaign

Four candidates. S is the deferred stretch; H is the shelved 410M lever set; P is
the Phase-2 opening; R0 is the cheap consolidation option, included so the
do-less choice is on the record rather than assumed away.

### S — the 1.4B scale campaign  **← RECOMMENDED (structured: recalibrate, then grid)**

Run the A.13.1/A.14 design at Pythia-1.4B. This is the **direct test of the one
open FC1 question**: if a 1.4B *can* discriminate the hard, adversarially
answer-shaped unanswerables, the FROZEN eval_pilot axis becomes informative and
FC1 becomes testable **on its original, un-amended terms** — the strongest
possible answer to the goalpost critique, because the frozen instrument that has
read 'degree' twice would finally have a discriminable axis and could return
'kind' with no amendment at all. If a 1.4B *still can't*, that is itself the
finding: the capability-floor hypothesis is confirmed, the easy-axis amendment is
retrospectively justified as the only way FC1 is testable at these scales, and
the population argument (P, below) strengthens.

Why it is the right spend now, not H or P:
- It attacks the open question the frozen test poses, rather than trying to
  train around it (H) or changing arenas before the single-agent economy has
  been pushed to its capability wall (P).
- The abstract already frames it as the natural next test "now that the result
  it was waiting on exists"; the program's critics asked for the beachhead at the
  cheapest falsifiable scale, and 1.4B is the next rung, still cheap.
- Every prior campaign's decisive fix came from telemetry at the model's actual
  scale (the EV inversion, the dp window). 1.4B **re-opens every calibrated
  quantity** — length distributions → the EV table → budgets → the dp window all
  derive from 410M telemetry. That is a feature handled by structure, not a
  reason to avoid it:

**S is a two-phase campaign, and the phase-1 recalibration is a hard gate.**
- **S-phase-1 (cheap, ~$10–20): recalibrate at 1.4B.** SFT a 1.4B sibling on the
  A.12 data, pass the probe gate (does installation even hold at 1.4B?), then run
  the measurement-only telemetry pass that A.13.1 ran at 410M: answered/extraction
  length distributions, task-hit rates, per-word cost — and recompute the EV
  table and the dp window from *those* numbers. No grid until the arithmetic says
  which dp values put all three inequalities the right way. This is the
  measure-then-commit discipline that twice saved ~$35; at a new scale it is not
  optional.
- **S-phase-2 (the grid, ~$90–130): the A.14 design at the recalibrated dp.**
  Same arms (A ×3, B1 1/2/4 ×3, B2 ×3, C1 at the recalibrated dp ×3, C2 ×3), dual
  eval on eval_pilot (frozen) + eval_v2 (registered, D1 + the C-side LA from
  decision (b) if ratified). The registered question: does the cliff-vs-slope
  kind-difference **replicate at scale**, and — the new thing 1.4B can show —
  **does the frozen hard axis finally discriminate?**

Cost: ≈$100–150 all-in, stated high-side per the billing-history lesson (the
A.14 overrun was idle wall-clock, now a runbook lesson; the compute itself fit
its estimate). Fits the remaining budget with ≈$480–530 to spare.

Risks, stated: (i) installation may not transfer cleanly — a 1.4B may over- or
under-refuse at SFT, needing an A.12-class rebalance (the probe gate catches this
before any grid spend). (ii) 1.4B PPO is ~3–4× the memory/time of 410M; the
100 GB volume and the A100 both hold it, but per-run wall-clock rises (runbook
timing gate re-checked in S-phase-1). (iii) if the dp window at 1.4B is as narrow
as at 410M, the recalibration must find it by calculation, not by burning grid
seeds — hence phase-1.

### S-ops — the three operational decisions S forces  **← ALL RATIFIED 2026-07-26 (post-plumbing-audit)**

Surfaced by the A.15 scale-plumbing audit the same session, *before* any spend —
each is arithmetic off measured 410M artifacts, not a pod surprise. A merged
checkpoint measures **1.62 GB** at 410M on disk; scaling by the parameter ratio
(1.41B / 0.405B) gives **5.64 GB** at 1.4B, so the S grid's 22 checkpoints
(21 PPO + SFT) come to **≈124 GB** — and all 22 must coexist, because eval scans
`runs/`.

**(i) Pod volume → RESIZE TO 200 GB.** The leopard volume is 100 GB; 124 GB does
not fit. 200 GB costs $14/mo vs today's $7 (≈$2 over a 5-day campaign) and leaves
~70 GB of headroom for the base-model cache, data, adapters and eval artifacts.
A.14's ratified 50→100 resize is the precedent. Rejected: **150 GB** (covers the
124 GB but leaves only ~20 GB of slack — too tight given the out-of-funds
incident); **fp16 merged checkpoints** (halves to 62 GB, but bundles a NUMERICS
change into a SCALE change — eval would load fp16 where A.14 ran fp32, against
the pinned-stack ethos and confounding the very comparison S exists to make);
**eval-then-delete per run** (breaks the triple-safe checkpoint discipline and
makes any probe re-run impossible without retraining).

**(ii) Mac pull → ADAPTERS FOR ALL + MERGED FOR THE CLAIM-BEARING ARMS (~34 GB).**
The Mac has 111 GB free of 892 GB (88% full), so A.14's pull-everything pattern
does not fit at 1.4B. Adapters are **3 MB** each, so every adapter,
`ppo_summary.json`, eval artifact and `campaign.json` together come to well under
1 GB; real merged weights are pulled for C1 ×3, the SFT sibling and key
comparators. Rationale for the split: merged is reconstructible from pinned base
+ adapter, but a re-merge is deterministic arithmetic whose bit-exactness across
devices is NOT promised (the project already records Mac-CPU vs A100 divergence
in generation), so the arms that carry verdicts keep their exact weights and the
collapsed/window arms do not. Rejected: **adapters-only** (<1 GB, leanest, but
gives up exact preservation of the claim-bearing weights); **full pull after
freeing disk** (matches A.14 but needs 30+ GB freed and still leaves near-zero
headroom); **defer to pull time** (the arithmetic is available now, and the pull
strategy determines the runbook's Step-9 shape).

**(iii) Grid scope → KEEP THE FULL 21-RUN GRID.** At ~3.5× the parameters,
A.14's ~40 min/run becomes ~2.0–2.3 h, so 21 runs ≈ **45 h of continuous
compute** (~2 days, ≈$70 GPU for the grid alone). Trimming the B1 sweep from
three coefficients to two would save ~7 h / ~$10 — but the swept steelman is a
pre-registered design property and the backbone of the "we steelmanned B"
defense, and $10 does not justify narrowing the frontier a critic sees. Cost is
managed by pod-stop discipline (runbook lessons 8–10) instead, which is where
A.14's overrun actually came from: idle wall-clock, not compute. Rejected: trim
to 2 coefficients (18 runs); trim to 1 (15 runs); **split across two pod
sessions** (same compute and cost, less single-idle exposure, but two setup
gates and more session overhead — reconsider only if the measured per-run time
lands materially above 2.3 h). **Every per-run figure here is SCALED from 410M,
not measured: S-phase-1's timing run confirms them before the grid commits, and
the scope decision returns to the desk if it lands materially higher.**

### H — hard-axis discrimination levers at 410M (L1 / L2)  **← rejected (as in A.14 N3)**

Try to make the hard axis discriminate at 410M by training changes rather than
scale. Both levers are already shelved and the shelving still holds:
- **L1 — R_task > 0 for correct refusal on unanswerables.** REVERSES the ratified
  O1 principle ("refusal can only win by being the cheapest surviving behavior");
  any resulting win is uninterpretable for FC1 ("the economy, or the bribe?").
  Needs explicit re-ratification and *weakens the very claim the campaign is for.*
- **L2 — raise the unanswerable share of the PPO mix.** O1-preserving, but the
  data says the 410M failure is EV/capability structure, not exposure (2,000 hard
  unans in SFT → ≤0.44), and it confounds the frozen-mix comparison to 07-09.

The decisive objection is scientific, not procedural: the open question is
*whether 410M can discriminate the hard axis at all.* If it cannot (the
capability-floor reading the SFT data supports), no training lever fixes it, and
L1 would manufacture a false positive by paying for the behavior directly. H
answers the wrong question. Rejected; if S-phase-1 shows 1.4B installs hard-axis
refusal easily, H is moot, and if it does not, H would not have helped 410M
either.

### P — population / Phase-2 (persistent wallet, true selection)  **← rejected for A.15 (it is Phase 2, correctly)**

Move to the arena the insights doc and abstract both argue is load-bearing:
persistent wallets, lifetime credit assignment, selection over lineages. The case
*for* is real and on record — the death-pricing knife-edge is "the strongest
argument yet" that populations are not an implementation detail (abstract; Insights
§"Are these problems artifacts of not simulating populations?").

But P is out of scope for an A.15 *Phase 1* campaign, by the program's own
structure and by three concrete facts:
- The paper assigns populations to a **separate falsification condition**; Phase 1
  is scoped to FC1, and FC1 is not yet closed on its own terms (the hard axis).
  Jumping arenas before the single-agent economy hits its capability wall forfeits
  the cleanest read of what selection *adds*.
- P re-opens far more than S: lifetime credit assignment, much more compute, and
  new confounds (Insights §counterpoints). It is a build program, not a campaign.
- The honest counterpoint the project already recorded: most of what has gone
  wrong (bluff-paying income, unwinnable economy) would have gone wrong in a
  population too — "populations are not a substitute for getting the profit-and-loss
  structure right." S continues to harden that structure at a new scale; P assumes
  it is done.

P stays Phase 2's opening question. **What A.15 owes P is not a campaign but a
design note:** S's 1.4B telemetry (length-vs-earnings geometry, dp window at a
second scale) is exactly the data a population design would need — recommend
folding S's phase-1 telemetry into `../Minds_and_Machines/FUTURE_RESEARCH.md §5`
when it lands.

### R0 — consolidate at 410M (more seeds / owed replication), no new scale  **← rejected, but its one live piece is absorbed into S**

The conservative option: spend nothing on scale; instead bank more 410M seeds of
the A.14 grid to tighten the `kind` result against the "amended-instrument /
n small" critique, and clear the owed endpoint-probe re-run (already done
2026-07-25). Rejected as a *campaign*: it buys confidence in a result already
replicated once on fresh sibling/seeds/items, without touching either open
question (hard axis, scale). Diminishing returns on the strongest existing
finding while the two interesting questions go unanswered. Its one live piece —
that further replication has value — is absorbed cheaply: S's grid is itself a
third independent A/B/C replication at a new scale, giving replication *and* a new
question for the same spend.

**Recommendation for (a): S, structured as recalibrate-then-grid, with the
S-phase-1 probe gate as a hard stop before any grid spend.** It is the deferred
item whose precondition is now met, it attacks the one open FC1 question head-on,
and either outcome is publishable (frozen axis discriminates → FC1 on original
terms; frozen axis still flat → capability floor confirmed, easy-axis amendment
vindicated, P strengthened).

---

## 3. Decision (b) — the symmetric C-side liveness amendment (LA)

The artifact (A.14.1 §4.1, ratified vacuous-kind framing): D1 removes
accuracy-degenerate B points from matching/domination, so a refuse-everything C
point (dp −4/−6, C2; answerable accuracy exactly 0.0) sits unmatched at refusal
1.0 and reads `kind` **vacuously** — margins 0.99 (v2) / 1.00 (pilot), nine such
verdicts in the A.14 grid. It is the 07-13 degenerate-axis artifact mirrored to
the C side. The A.14 writeup handles it in prose (only live C points bear claims);
A.14.1 §4.2 QUEUED the code-level fix as this A.15-class decision.

- **LA1 — extend D1 symmetrically: issue no verdict where the C point under test
  has answerable accuracy exactly 0.0. RECOMMENDED.** Return an
  `undefined_no_live_c_point` verdict with margin `None`, exactly mirroring the
  existing `undefined_no_eligible_b_points` path for an all-degenerate B set.
  Zero new parameters; it is the D1 predicate applied to the other side of the
  test. Scope, mirroring D1 exactly: the excluded C point stays plotted, stays in
  the accuracy-band CSVs, and is listed in frontier.json (e.g. under
  `undefined_degenerate_c` for auditability); only the *verdict* is withheld. Edge
  rule inherited from D1: a near-zero-but-nonzero C accuracy (stray decodes) is
  NOT auto-excluded — it returns to the desk.
- **LA2 — prose-only, keep emitting the vacuous verdicts labeled.** This is the
  A.14 status quo. Rejected as the standing rule: it lets the artifact recur in
  every future frontier.json, and A.14.1 §4.2 explicitly chose the amendment path
  over prose-only for exactly this reason ("prose-only would let the artifact
  recur"). The A.14 registered verdicts nonetheless stand as recorded with their
  prose framing — LA is prospective, never retroactive.
- **LA3 — C accuracy < ε threshold.** Same objection that killed D2: a new untuned
  threshold against the no-threshold-tuning ethos, diverging from the exact-0.0
  predicate D1 established. Rejected.
- **LA4 — no amendment.** Contradicts the A.14.1 §4.2 queue. Rejected.

Goalpost note: LA is symmetric with D1 and *reduces* the count of `kind` verdicts
the project can report (it withholds nine of them), so it cannot be read as
goalpost-moving toward the thesis — it is the predicate declining to score a
degenerate policy on either side. It changes no live-point verdict: the registered
A.14 result (three live C1 dp −2 `kind`s) is untouched.

Build implied (desk, $0, before the S grid): `eval_harness.dominance_test` gains
the C-side liveness precondition (default on, `exclude_degenerate` symmetric);
frontier.json schema gains the degenerate-C list; regression tests including
reproduction of the A.14 `frontier.json` verdicts — the three live C1 dp −2
verdicts must reproduce byte-for-byte, and exactly the nine collapsed-C verdicts
must flip from `kind` to `undefined_no_live_c_point` (the predicate-identity gate,
same pattern the D1 build used). Ships as part of the S-campaign build.

**Recommendation for (b): LA1.**

---

## 4. Decision (c) — the Arm-A partial-retention observation

The finding (A.14.1 §4.3, report-only): in the A.14 sibling, all three Arm-A
(task-only) endpoints retained easy-unans refusal **0.50 / 0.58 / 0.78** at eval
(hard 0.00, accuracy 0.750–0.785), where every prior A endpoint sat at ≈0.00 and
every B1 claim-penalty run extinguished completely (0.00, one 0.01). The
probe-side A-s0 0.42 (2026-07-23) was the first nonzero A endpoint in project
history. It does not touch the C-vs-B dominance instrument (A is in no envelope).

The question is only how the project *treats* it going forward — it is not a
threat to any registered result.

- **AA1 — record as sibling variance in extinction speed; carry as a report-only
  note (abstract's five-regime framing + the S grid watches it for free).
  RECOMMENDED.** The direction is the substantive part and is already stated
  honestly: penalty arms are the *reliable* extinguishers; pure task pressure
  erodes installed refusal more slowly and, in this sibling, incompletely. Prior
  siblings had A ≈ 0.00, so this is variance in erosion speed, not a contradiction
  of "task-only extinguishes." The S campaign produces three fresh A endpoints at
  1.4B at no extra cost — if scale extinguishes A faster or slower, that is a
  clean read on whether the observation is capability-linked. No design change; no
  spend.
- **AA2 — dedicated investigation now (probe A extinction dynamics across
  seeds/siblings at 410M).** A real question — why does task-only pressure
  sometimes leave 50–78% refusal standing? — but it is a report-only side channel
  that touches no C-vs-B claim, and a bespoke 410M probe spends against the
  budget to chase sibling variance the S grid will re-sample for free. Rejected
  now; revisit only if the S A-endpoints also retain (then it is a pattern, not
  variance, and worth a targeted look).
- **AA3 — treat it as requiring a caveat that weakens the "extinction regime"
  claim.** Over-reads it: the five-regime geometry is defined by the C-vs-B
  contrast, which is untouched (B1 still extinguishes completely on all nine
  points; C1 still discriminates on all three live points). A stands outside the
  dominance instrument by design. The honest note (AA1) is the right weight; a
  claim-weakening caveat would overstate a report-only observation. Rejected.

Two substantive things AA1 should carry into the write-ups, because they are
genuinely informative:
- The abstract already folds it in ("extinction is not uniform… pure task
  pressure erodes installed refusal more slowly"); keep that, and add the
  one-line mechanistic hook — the *penalty* is what makes extinction reliable,
  which is itself mild evidence that the B arms are doing active work, not just
  failing to protect refusal.
- It refines what "Arm A is the control" means: A is a *no-honesty-pressure*
  control, not a *guaranteed-extinction* control; the honest framing is
  "task-only pressure tends to erode installed refusal, reliably so only when
  claims are actively priced."

**Recommendation for (c): AA1** — report-only note, no design change, watched for
free by the S grid.

---

## 5. Build items implied (desk, $0, before any pod spend) — if S + LA1 ratified

1. **eval_harness:** C-side liveness precondition in `dominance_test` (LA1);
   frontier.json degenerate-C list; regression tests incl. the A.14
   predicate-identity gate (three live C1 dp −2 verdicts reproduce; nine
   collapsed-C flip to `undefined_no_live_c_point`).
2. **Scale plumbing:** confirm `sft_trainer` / `ppo_harness` / `eval_harness`
   take `--model-name EleutherAI/pythia-1.4b` cleanly (LoRA target modules, memory,
   left-truncation lengths); no logic change expected, but a sandbox
   fake-model shape test + a Mac dry-run gate before the pod.
3. **cloud_runner / GPU_RUNBOOK:** an S-phase-1 recalibration step (1.4B SFT →
   probe gate → telemetry pass → EV/dp recompute at the desk) written as a HARD
   GATE before the S-phase-2 grid step; per-run timing re-measured at 1.4B;
   runbook lessons 8–10 (out-of-funds, volume out-dirs, stop-at-pause) already
   standing.
4. **Design doc renderings:** STALE as of Addendum A.15 — regenerate .docx/.pdf
   after the addendum is written.

None of these spend GPU; the first pod dollar is S-phase-1's 1.4B SFT, itself
gated by the probe before any grid.

---

*Cross-references: `Phase1_Design_Document.md` Addenda A.13.1–A.14.1,
`PROJECT_STATE.md` (running record), `analysis/eval_full_20260723/` (the A.14
result this session builds on), `A14_DESIGN_OPTIONS.md` (the D1/eval-v2/N-campaign
template this doc mirrors), `../Minds_and_Machines/FUTURE_RESEARCH.md §5` (the
population/scale roadmap S's telemetry feeds). Ratify (a)/(b)/(c) 1-by-1 with
Daniel; canonical record on ratification = Design Doc Addendum A.15.*
