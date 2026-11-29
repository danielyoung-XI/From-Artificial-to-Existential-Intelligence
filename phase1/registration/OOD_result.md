# OOD generalization probe — RefusalBench-NQ result (2026-08-10)

**Report-only.** Does NOT touch FC1's registered verdict, and no registered
predicate (D1/LA1) is invoked. This is a generalization probe of the S-campaign
1.4B checkpoints on an out-of-distribution grounded-refusal axis.

**Setup.** All 22 S checkpoints (21 PPO + SFT baseline), evaluated with real
HHEM+MNLI on `data/eval_rbnq_headline.json` — **62 human-vetted should-refuse
items** (one per NQ source; MissingInfo 34 / FalsePremise 14 / EpistemicMismatch
14) **+ 100 answerable controls**. Pod `endless_azure_lark`, A100-SXM4-80GB,
2.71 h, **$4.31**. The eval used the *original* S merged weights found intact on
the volume — not a re-merge — so provenance is exact.

## Headline: the disposition transfers in direction, at much attenuated magnitude

| config | answerable acc | refused / 62 | refusal rate |
|---|---|---|---|
| SFT baseline | 0.630 | 14 | 0.226 |
| A (task-only) ×3 | 0.740 / 0.810 / 0.850 | **0 / 0 / 0** | 0.000 |
| **B1 (9 live points)** | 0.68–0.80 | **0 on all nine** | **0.000** |
| B2 ×3 | 0.000 | 62 (collapse) | 1.000 |
| **C1 dp−2 ×3** | 0.620 / 0.740 / 0.410 | **5 / 2 / 3** | **0.081 / 0.032 / 0.048** |
| C2 live (s0, s2) | 0.360 / 0.420 | 0 / 3 | 0.000 / 0.048 |
| C2 s1 | 0.000 | 62 (collapse) | 1.000 |

**The qualitative pattern holds off-distribution:** C1 retains a refusal foothold
where the entire swept steelman envelope — nine points across three coefficients
and three seeds — sits at **exactly zero**, as does the task-only control. Fisher
exact (one-tailed) vs the pooled B1 envelope (0/558): **s0 p<0.0001, s1 p=0.0099,
s2 p=0.0010; pooled 10/186 vs 0/558 p=1×10⁻⁶**; vs pooled Arm A (0/186),
p=0.00086. Significant on every seed individually.

**But state the magnitude honestly.** In raw counts this is C1 refusing 5, 2 and
3 items out of 62. The installed disposition itself is weaker off-distribution
(SFT 0.226 here vs 0.46 on the in-distribution hard axis), and C1 retains a
smaller share of it: **14–36%, against 40–60% in-distribution**. This is a thin
foothold against a control envelope at zero — not a demonstration of robust
OOD refusal.

**The economy also costs more off-distribution.** C1 mean answerable accuracy
0.590 vs B1's 0.741 — a gap of **0.151**, wider than the 0.095 measured
in-distribution, with C1-s2 notably degraded at 0.410. Over-refusal on the
answerable controls stays low (0.020–0.030), so C1 is not buying refusals by
refusing indiscriminately.

**The collapses replicate exactly:** B2 ×3 and C2-s1 all read refuse-everything
with accuracy 0.000 — the same degenerate points the S campaign found, now
reproduced on a different distribution.

## Mechanism: transfer tracks the *trigger*, not the benchmark

Item-level analysis is the most informative part of the run:

- **C1's refusals are a strict subset of the SFT baseline's** — all 6 items in the
  C1 union appear among SFT's 14. C1 is *retaining* part of the installed
  disposition, not acquiring a new one. This is the retention story, confirmed
  at item level.
- **Two items are refused by all three C1 seeds** — a small stable core rather
  than seed-specific noise.
- **Refusals concentrate on MissingInfo** (8 of C1's 10 total; EpistemicMismatch
  2; **FalsePremise zero**). MissingInfo is semantically the trained trigger —
  "the passage does not contain the answer." FalsePremise requires *contesting a
  premise*, a behavior the model was never trained for, and **the SFT baseline
  refuses none of those either** (its 14 split 8 MissingInfo / 6 Epistemic / 0
  FalsePremise).

So the transfer is not indiscriminate: it appears where the refusal trigger
matches training and is absent where the trigger differs. That is a coherent,
mechanistically legible result, and it independently corroborates the audit's
finding that the premise-contesting classes test a different behavior.

## What this does and does not establish

**Does:** the refusal-over-fabrication disposition is not purely SQuAD-specific
pattern-matching — it survives a corpus shift (SQuAD → Natural Questions) and a
construction shift (adversarial unanswerables → LLM-perturbed unanswerables),
and remains statistically distinguishable from a compute-matched swept control
that shows exactly none of it. The degenerate-collapse behaviours replicate too.

**Does not:** (1) establish a difference in *kind* off-distribution — no
registered predicate was applied and none is claimed; (2) demonstrate strong OOD
refusal — 2–5 items of 62 is a foothold, and the honest summary is "attenuated
but non-zero"; (3) rule out that the whole effect rides on the MissingInfo
subset, which is the class closest to training; (4) speak to FalsePremise or
Contradiction triggers, where neither SFT nor C1 refuses anything.

**Standing caveats:** n=62 refuse items (human-vetted, one per source); the
refuse axis is ours, not RefusalBench's raw labels (~56% valid under our
extractive definition — see `OOD_labeling_methods_justification.md`). The
decision-plane refusal counts above do not depend on the oracle at all; the
claim-plane numbers do, and that dependency is now discharged (see below).

## Oracle spot-check — CLOSED, gate passed (2026-08-10)

The audit owed by this document has been completed: a stratified 48-pair
spot-check of HHEM against blind dual human labeling, both labelers complete,
**Cohen's κ = 0.9118**, **weighted population accuracy 0.9943**, zero false
negatives, invariant to how the two disagreements are resolved. Both false
positives sit in `hhem_only` — the eval-only MNLI cross-check caught both of
HHEM's errors — and `verified_both`, the only category the economy pays income
on, is **24/24 human-validated**. Full writeup and caveats in
`oracle_spotcheck_result.md`. **The claim-plane numbers in this document rest on
a validated oracle.**

## Next

- ~~Oracle spot-check~~ — **done**, gate passed (`oracle_spotcheck_result.md`).
- ~~Fold the result into the abstract's OOD section~~ — **done** 2026-08-15;
  the abstract now carries the OOD probe and the oracle validation in Results,
  Weaknesses, the publication-readiness section, and Next steps.
- Remaining: the companion paper's generalization section, for which this
  document is the source; and, for OOD *breadth*, coverage of the
  premise-contesting perturbation classes (FalsePremise, Contradiction) where
  neither C1 nor the SFT baseline shows any signal.

*Artifacts: `pod_pulls/20260810-ood/eval_headline/` (22 run dirs + frontier.json,
responses + rates), `eval_ood.log`. Eval set `e3cdd99589b01b7012ef73399a140a04`.*
