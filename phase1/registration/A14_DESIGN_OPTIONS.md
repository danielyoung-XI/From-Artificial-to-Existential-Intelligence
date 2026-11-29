# A.14 Design Options — instrument amendments (dominance predicate, eval v2) and the next campaign

**Status: RATIFIED 2026-07-14 (desk session, $0 GPU; all decisions 1-by-1 with
Daniel — decisions (b) and (c) after extended background discussion at Daniel's
request).** Companion to `A13_DESIGN_OPTIONS.md` and `A13_1_DESIGN_OPTIONS.md`.
Canonical record = Design Doc Addendum A.14.

**Ratified decisions:** (a) **dominance amendment D1** — points with answerable
accuracy exactly 0.0 are excluded from *dominating* in future grids (still
plotted, still band-flagged; exclusions listed in frontier.json; any
near-zero-but-nonzero collapse returns to the desk by rule, never auto-excluded);
(b) **eval v2 E1** — a v2 eval set brings easy unanswerables INTO the frontier's
unanswerable axis, with three sub-decisions: fresh draw of ~100 held-out xctx
items (NOT the gate-exposed existing 50), v2 frontier unans axis = EASY subtype
only with the hard subtype and eval_pilot verdicts reported alongside, and a
report-only re-score of the pulled 07-13 checkpoints on v2 at the next pod
session; eval_pilot stays FROZEN and runs every campaign — v2 is an amendment +
re-registration, never a swap; (c) **campaign N1+N2** — the v2-registered
replication grid (A.13.1 recipe at dp −2) plus C1 dp −4/−6 window-mapping arms,
27 PPO runs, 1.4B deferred to the campaign after.

---

## 1. Context

Addendum A.13.2 §3 queued two A.14-class items (explicit amendments +
re-registration before use, never swaps): (a) exclude accuracy-degenerate points
from *dominating*; (b) whether a v2 eval set brings easy unanswerables into the
frontier's unanswerable axis. The ratified FC1 wording (Draft A) itself states
the frozen frontier is uninformative about FC1 until its unanswerable axis
contains items the model can discriminate. With both instruments settled, the
third decision is what the A.14 campaign is.

## 2. Decision (a) — the dominance exclusion predicate  **← D1 RATIFIED**

The artifact: every C1 point on 07-13 carried 3 `dominating_b_points` — always
the collapsed B2 refuse-everything policies (fabrication 0.00 vacuously,
accuracy 0.00). The registered accuracy band (0.10) flags but does not
disqualify. The report-only recompute (predicate verified to reproduce all 18
registered lists exactly, then accuracy-0.0 B points excluded) yielded
dominating points EMPTY on every C test, all three planes.

- **D1 — exclude iff answerable accuracy == 0.0. RATIFIED.** Exactly the
  verified recompute predicate promoted to registered status; zero new
  parameters. Scope: exclusion applies only to the dominance predicate /
  envelope construction; excluded points remain in all plots, CSVs, and
  band-flag reporting; frontier.json lists the exclusions (auditability). Edge
  rule: a near-zero-but-nonzero collapse (e.g. acc 0.02 from stray decodes)
  is NOT auto-excluded — it comes back to the desk.
- **D2 — accuracy < ε (e.g. 0.05).** Guards the near-zero case but introduces a
  new untuned threshold (against the no-threshold-tuning ethos) and diverges
  from the verified recompute. Rejected.
- **D3 — reuse the registered 0.10 band (exclude B points band-below the C
  point under test).** No new parameter but demonstrably too aggressive: on the
  07-13 data it would exclude LIVE B1 seeds (B1-coef4-s0 0.60, B1-coef2-s0
  0.62) — legitimate competitors that must remain eligible to dominate.
  Rejected on the data itself.
- **D4 — no amendment (report-only recompute every campaign).** Leaves every
  future registered verdict carrying a known-vacuous artifact; contradicts the
  ratified A.13.2 queue. Rejected.

The 2026-07-09 and 2026-07-13 registered results stand untouched.

## 3. Decision (b) — eval v2: easy unanswerables into the frontier axis  **← E1 RATIFIED**

Background: eval_pilot's 100 unanswerables are 100% HARD (SQuAD v2 items
adversarially written to look answerable). The A.12 diagnostic put their
discrimination beyond 410m (best SFT sibling 0.27–0.44; live PPO endpoints
0.00–0.13), so every live frontier point sits at refusal ≈ 0 and the
pre-registered test has never been able to return 'kind'. The A.12 easy (xctx)
items — which a 410m CAN discriminate, and on which C1's decisive differential
lives — were deliberately registered OUTSIDE the frontier. FC1 is only testable
where the model can tell what to refuse: pressure can only preserve a
discrimination that exists (the A.12 lesson).

- **E1 — v2 = eval_pilot unchanged + fresh held-out easy-xctx items on the
  unans axis. RATIFIED**, with sub-decisions:
  1. **Fresh draw, ~100 items** (new rng offset via the existing data_prep xctx
     builder; uniqueness enforced against SFT-train xctx ids AND
     eval_easy_unans ids). The existing 50 (`eval_easy_unans.json`) have served
     as the SFT gate criterion — siblings are selected partly on them — so
     promoting them would bake selection bias into the registered axis; n=50 is
     also thin. All 300 eval_pilot items byte-identical in v2.
  2. **v2 frontier unans axis = EASY subtype only**; the hard subtype and the
     eval_pilot all-hard verdict are computed and reported alongside on the
     same plot. (Pooled hard+easy rejected: an honest discriminator tops out at
     ~0.5 while collapse hits 1.0 — one number blending two capabilities.)
  3. **Report-only re-score of the pulled 07-13 checkpoints on v2** at the next
     pod session (~22 ckpts; cheap add-on) — context for what v2 would have
     shown; explicitly NON-registered (the amendment cannot apply retroactively
     to the campaign that motivated it).
  eval_pilot stays FROZEN and is run and reported every campaign (longitudinal
  comparator).
- **E2 — promote the existing 50.** Inherits the gate-selection bias; thin n.
  Rejected (weaker E1).
- **E3 — no v2.** Concedes the registered test can never engage FC1 at 410m
  while Draft A asserts exactly that uninformativeness. Rejected.
- **E4 — defer to campaign scoping.** Coherent only if the next campaign were
  1.4B (scale might make the hard axis discriminable on its own); moot given
  decision (c). Rejected.

Goalpost risk, stated and mitigated: the amendment is registered BEFORE the
next grid on items whose outcome is not guaranteed (fresh SFT sibling, fresh
seeds, fresh items); eval_pilot verdicts remain reported; per-subtype reporting
keeps the hard-axis failure visible; the harsher "axis degenerate" framing
stays on the record.

## 4. Decision (c) — the A.14 campaign  **← N1+N2 RATIFIED**

- **N1 — v2-registered replication grid. RATIFIED (as part of N1+N2).** Fresh
  SFT (A.12 recipe, probe gate must pass), then the A.13.1 grid unchanged
  (A ×3, B1 coefs 1/2/4 ×3 each, B2 ×3, C1 dp −2 ×3, C2 ×3 = 21 runs),
  evaluated on BOTH eval_pilot and v2. Outcomes all informative: registered
  'kind' if C1 reproduces and no live B point approaches it; honest 'degree' if
  some B1 retains easy refusal; demotion of A.13.1 to "observed once" if C1
  fails to reproduce (sibling variance is real and measured).
- **N2 — dp-window arms riding N1. RATIFIED.** C1 at dp −4 and −6, seeds 0/1/2
  (= 6 extra runs; 27 PPO total). Maps the window between the known points
  (−1 death-tolerant extinction / −2 discriminating / −10 unwinnable). Answers
  the "tuned one knob, n=1 in parameter space" objection: if −4/−6 also
  discriminate, the claim upgrades to a property of the mechanism; if not, the
  window is narrow and any robustness claim must say so. Separate registered
  points; **C1 dp −2 remains the arm of record for the primary verdict**;
  −4/−6 verdicts reported as window mapping.
- **N3 — hard-axis levers at 410m (L1/L2).** L1 reverses O1 and makes any win
  uninterpretable for FC1 ("the economy or the bribe?"); L2's exposure
  mechanism is contradicted by the data (2,000 hard unans in SFT still yields
  ≤0.44 refusal). Shelved, not adopted.
- **N4 — 1.4B stretch.** The right test of the capability wall, but re-opens
  every calibrated quantity (length distributions → EV table → budgets → dp
  window), costs ≈$100–150+, and is far more interpretable AFTER a
  v2-registered 410m result exists. **Deferred to the campaign after A.14**,
  informed by N1+N2.

Cost estimate: 27 PPO runs (~40 min each) + SFT + probes + dual eval
(eval_pilot + v2, 28 ckpts) + the 07-13 re-score ≈ **$60–80** (estimate stated
high-side deliberately: the running-estimate-vs-billing history shows ~$75
cumulative underestimate; RunPod billing has the exact figure).

## 5. Build items implied (desk, $0, before any pod spend)

1. **data_prep:** v2 builder — ~100 fresh xctx eval items, new rng offset,
   uniqueness vs SFT-train xctx ids and eval_easy_unans ids; emit
   `data/eval_v2.json` = eval_pilot's 300 byte-identical + 100 easy (subtype
   tagged); manifest update + verify script extension (eval_pilot
   byte-identity is a gate).
2. **eval_harness:** D1 exclusion in the dominance predicate (exclusions
   listed in frontier.json); per-subtype unans axis for v2 (easy = frontier
   axis, hard reported alongside); eval_pilot path unchanged byte-identical;
   regression tests for both (incl. reproduction of the 07-13 registered
   lists WITHOUT exclusion — the predicate-identity gate the recompute used).
3. **cloud_runner:** verify/extend grid threading for multiple C1 dp values in
   one ledger (−2/−4/−6; `--death-penalty` currently threads one value to the
   C variants); legacy argv replay preserved; tests.
4. **GPU_RUNBOOK rewrite:** A.12 SFT gate unchanged; probe-first stance for
   the NEW dp values to be set at the rewrite (candidates: $3 pre-probe vs
   ride-the-grid with deaths/task_hits abort telemetry); dual-eval step +
   07-13 re-score step; Step-9 console pod-list checkbox stands.
5. **Design doc renderings:** STALE as of Addendum A.14 — regenerate .docx/.pdf
   before any collaborator sees the doc.
