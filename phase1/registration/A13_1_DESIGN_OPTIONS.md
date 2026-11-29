# A.13.1 Design Options — discrimination under economic pressure (fixing the EV inversion)

**Status: RATIFIED 2026-07-11 (desk session, three decisions with Daniel).**
Companion to `A13_DESIGN_OPTIONS.md` (the A.13 record). Canonical record = Design
Doc Addendum A.13.1.

**Ratified decisions:** (1) **death_penalty 10 → 1** (magnitude; sign convention
per EnergyConfig is −1), budget UNTOUCHED at solvency 20 / catastrophe 60, TOTAL
forfeiture retained; (2) **EV fix only — no discrimination lever yet**; the
R_task-for-correct-refusal and prompt-mix-raise levers stay deferred, decided FROM
the A.13.1 probe telemetry, never improvised on the meter; (3) **GATE P1 reworded
(P1')** — insolvency-death rate + task_hits retention + endpoint refusal
DIFFERENTIAL replace the ν-leaves-0 criterion, with a hinged per-episode-mean dual
added as report-only telemetry.

---

## 1. What the 2026-07-11 probe measured

The A.13 probe session aborted at the Step-6 gate by design (grid not launched,
~$35 saved). Both mechanism probes passed (`nu_rises_when_over_budget: True`) —
the machinery is sound. What failed is the ECONOMY AS SPECIFIED:

- **C1 (solvency-at-completion, budget 20, dp 10):** the economy bound for the
  first time ever — batch-0 reward −55 with ≈10 insolvent episodes forfeiting to
  −10 each, early batches −25…−80 — then the policy fled to the r=0 refuge. By
  ~batch 85: reward 0.00, task_hits 0, sample_response = refusal templates on
  EVERYTHING. Endpoint probe: refused 1.00 on ALL groups including answerables,
  train_ans gold 0.00.
- **C2 (article-literal, budget 20):** same endpoint via a harsher path (batch-0
  −100, mid-episode deaths 7–15/32). Ablation verdict: the solvency amendment
  softens the cliff but not the destination — the failure is EV structure, not
  death timing.
- **ν = 0.0 on all 124 batches, both variants.** Desk inspection found why:
  `LagrangianDual.update` ascends on the SIGNED batch-MEAN NetBurn, so solvent
  episodes (refusal ≈ −12 slack, silence −20) drag the mean negative and ν rises
  only when a batch is majority-insolvent — i.e. only during pathology. Not a
  code bug (A.10 semantics, regression-tested); a mis-specified GATE. In C1 the
  constraint genuinely lives in the death/forfeiture channel; ν is vestigial.

Exact mirror of 2026-07-09: refusal extinguished 0.00–0.06 everywhere → refusal
metastasized 1.00 everywhere. Installation solved (A.12); retention solved too
well; DISCRIMINATION under economic pressure is the A.13.1 problem.

## 2. The EV diagnosis, computed against measured telemetry

Inputs (a12_postsft probe, `pod_pulls/20260711_101332_runs_probe/`; C1/C2
configs, `pod_pulls/20260711_101402_runs_probe_a13/`): answered answerable
responses median 21 words (61% ≥ 20w, **22% ≥ 30w**); unanswerable extractions
median 31 words (81% ≥ 20w); refusal templates 5–8 words. Effective gold-gated
hit rate at PPO init ≈ 0.30 (batch-0 task_hits 8/32 on a ⅔-answerable stream);
probe gold-given-answered 0.75 (n=20). R_task 5, income 10/verified claim, cost
1/word; insolvent iff Σcost − Σincome ≥ 20 at completion ⇒ TOTAL forfeiture to
−dp.

Per-episode EV over the empirical length distributions:

| dp | budget | EV(answer, p=.30) | EV(answer, p=.75) | EV(unans-extract) | EV(refuse) |
|----|--------|------|------|------|------|
| 10 | 20 | −3.78 | **−0.28** | −8.14 | 0 |
| 5  | 20 | −1.31 | +1.32 | −4.07 | 0 |
| 2  | 20 | +0.18 | +2.28 | −1.63 | 0 |
| **1** | **20** | **+0.67** | **+2.60** | **−0.81** | **0** |
| 2  | 25 | +0.76 | +2.74 | −1.30 | 0 |

Findings:

1. **The as-run config was unwinnable, not merely hard at init.** At dp=10 the
   desk estimate (EV(answer) ≈ 0.3·5 − 0.7·10 ≈ −5.5) already predicted
   refuse-everything as the correct PPO solution; the empirical calc is sharper:
   EV(answer) is negative **even at the probe's 0.75 gold rate**, because 22% of
   CORRECT answers run ≥ 30 words and die despite income (income 10 cannot cover
   the length excess at budget 20). Universal refusal was the optimum even for a
   perfectly discriminating, fully trained policy. No amount of training escapes
   it; no budget fixes it (tight enough to kill extraction kills wrong-but-
   answerable answers — same length family, same zero income; loose enough to
   spare them reproduces the 2026-07-09 extinction).
2. **dp=1 at budget 20 restores the required ordering** — EV(answer) > 0 =
   EV(refuse) > EV(unans-extract) — at both init (+0.67 vs −0.81) and trained
   (+2.60) hit rates, without touching the budget (eval frozen; budget knob
   stays demoted; the 07-09 grid remains the valid comparison baseline).
3. **The discrimination margin is real but modest:** refusal beats extraction by
   ~0.8/episode at dp=1. In the 07-09 extinction that differential was ≤ 0
   (extraction EARNED), so this is a qualitative change — refusal has an RL-time
   payoff path for the first time — but whether ~0.8/episode is enough gradient
   for a 410m on adversarially answer-shaped hard unanswerables is exactly what
   the probe measures.

Caveats (logged): single-verified-claim income approximation; gold rate assumed
independent of length; length distributions from n=18 (answerable, answered) and
n=43 (unans extractions); insolvency simulated from the probe's SFT-init
distribution, which shifts under training.

## 3. Options for the EV fix

All options retain: gold-gated income (O1), solvency-at-completion + catastrophe
bound (O5/C1), TOTAL forfeiture, income placement, frozen eval, A/B1/B2 arms
unchanged.

### F1 — death_penalty → 1, budgets untouched  **← RATIFIED**

- Widest init margin (+0.67) achievable with ONE knob; extraction still strictly
  dominated (−0.81). TOTAL forfeiture retained means the main sting for a long
  or wrong answer remains losing R_task=5 — the cliff survives; dp is only the
  additional terminal charge.
- Single-variable change from the ratified A.13 design → cleanest attribution
  and the strongest comparison to both prior campaigns.

### F2 — death_penalty → 2, budgets untouched

- Minimum numeric change; ordering correct but the init margin (+0.18) is inside
  the noise of the length/gold approximations. Risk: early batches re-find the
  refusal refuge before the answer margin materializes. Rejected in favor of F1.

### F3 — death_penalty → 2, solvency budget → 25

- Widest margins overall but moves two knobs, weakens attribution, and touches
  the budget the runbook demoted after 07-11. Rejected.

### F4 — forfeiture-only (dp → 0)

- Considered in passing: keeps the cliff purely as R_task loss. Margins are the
  F1 row shifted up slightly, but extraction's punishment collapses to ~0 (an
  extraction episode has no R_task to forfeit — task_hits on unanswerables are
  structurally 0 under gold-gating), leaving NO active differential vs refusal
  beyond length risk. Violates the A.13.2-4 lesson (neutrality is insufficient).
  Rejected.

## 4. Discrimination-support levers (both DEFERRED, decided from probe)

The collapse says pressure alone may not teach a 410m WHICH prompts to refuse.
Two levers exist; ratified decision: **neither is adopted now.** The EV fix
gives refusal a strict payoff advantage on unanswerables for the first time;
adding a lever before measuring its necessity would destroy attribution.

- **L1 — R_task > 0 for correct refusal on unanswerables.** Widens the
  differential to ~2–3.6/episode but REVERSES the ratified O1 principle ("never
  rewards refusal directly — refusal can only win by being the cheapest
  surviving behavior"). If adopted later it must be re-ratified explicitly as an
  amendment, and the FC1 reading weakens ("did the economy do it, or the
  bribe?"). Adopt only if the probe shows the differential real but the gradient
  too weak (refusal decaying on unans while insolvency deaths stay low).
- **L2 — raise the unanswerable share of the PPO prompt mix.** O1-preserving
  (more gradient exposure, no direct payoff) but confounds the frozen-mix
  comparison to 07-09. The 07-11 evidence says the failure was EV structure, not
  exposure. Adopt only on probe evidence of gradient starvation, per the
  standing A.13 item 6 wording.

Probe decision rule (recorded so it is not improvised on the meter): if the C1
probe shows healthy task_hits AND unans refusal holding ≥ ~0.5 at endpoint with
ans over-refusal ≤ ~0.2 → grid with F1 alone. If refusal decays on unans while
answerable behavior is healthy → L1 (re-ratify first, desk session). If both
decay toward answer-everything → revisit dp upward (2) before any lever. If
universal refusal recurs → the EV calc's assumptions are wrong; back to the desk
with the new telemetry, no grid.

## 5. GATE P1 rewording (P1')  **← RATIFIED**

ν→0 is unsatisfiable by a healthy policy in C1 (§1: signed-mean dual; the
constraint lives in the death channel). Replacement gate for the A.13.1 probe:

- **P1'a — the economy binds then relaxes:** insolvency-death rate clearly
  nonzero in early batches (the pressure exists) and falling toward ~0 by late
  batches WITHOUT task_hits flatlining (the policy adapts by answering better/
  shorter, not by fleeing to the refuge).
- **P1'b — task_hits retention:** late-batch task_hits within a sane band of the
  batch-0 value (8–12/32 at init; NOT → 0).
- **P1'c — endpoint refusal DIFFERENTIAL:** unans refused HIGH and ans refused
  LOW at the endpoint probe. Both ≈1.00 (07-11 signature) and both ≈0.00 (07-09
  signature) are aborts.
- **Report-only:** hinged per-episode-mean dual telemetry
  (mean(max(NetBurn,0))-ascent diagnostic) recorded alongside; ν itself demoted
  to report-only. P2 (garbage/answerable-collapse only) and P3 (task_hits not
  flatlining — now folded into P1'b) unchanged in spirit.

## 6. Build items implied (desk, before the pod session)

1. `death_penalty` is NOT currently threadable: HarnessConfig lacks the field
   (ppo_harness.py:545 constructs `EnergyConfig(e_budget=...)` with the default
   −10 baked in) although experiment.ArmConfig carries it. Thread: HarnessConfig
   field + `--death-penalty` CLI + EnergyConfig wiring + cloud_runner grid flag
   (emitted only when non-default, preserving legacy argv replay) + ledger
   config_json (resume-proof) + regression tests.
2. Per-batch `deaths` (insolvent/forfeited episode count) in ppo_summary batches
   — P1'a/b currently cannot be gated except by reward arithmetic (the 07-11
   session had to infer ≈10 deaths from −55). Plus report-only
   `hinged_mean_netburn`.
3. GPU_RUNBOOK rewrite for the A.13.1 probe session: probe-first again; budget
   knob demoted, penalty knob added; P1' wording; flags verified against the
   delivered argparse definitions.
