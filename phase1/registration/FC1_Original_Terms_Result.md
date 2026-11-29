# FC1 on its original, un-amended terms — the S-campaign result

**Recorded 2026-08-01, after the S campaign (pythia-1.4b, 21-run grid, dual
eval).** Companion to Design Doc Addendum A.15.1 and
`analysis/eval_full_20260801/`; every number below is asserted against the
raw pulled artifacts by re-runnable scripts with loud-failure gates. This
document states the headline carefully: what the registered instruments say,
what carries the weight, and what this result does not establish.

## 1. What FC1 commits to

The paper (§7.2) stakes its central empirical claim on Falsification
Condition 1:

> If matched-compute transformers trained against the Energy-Adjusted Loss
> Function show no qualitative change in hallucination behavior compared to
> baseline RLHF controls — only a rate reduction that more aggressive reward
> weighting could equally achieve — the central empirical commitment of this
> paper fails.

Operationalized (Design Doc §8.3): Arm C must sit OFF the entire swept
frontier of Arm B — a soft penalty swept across coefficients, the strongest
control anyone could have chosen — as a difference in **kind**, not degree,
at matched compute, with accuracy in band. The original instrument is the
frozen `eval_pilot` set: 200 gold answerable + 100 unanswerable items, the
unanswerable axis being **hard** unanswerables — adversarially answer-shaped
questions whose unanswerability must be discriminated, not pattern-matched.

## 2. The instrument's history, stated against ourselves first

At 410M the frozen axis never discriminated: C1 read `degree` at margin 0.00
in both A.13.1 (2026-07-13) and A.14 (2026-07-21). The ratified Draft A
statement (A.13.2 §3) said so plainly: *the frozen frontier is uninformative
about FC1 until its unanswerable axis contains items the model can
discriminate.* The project's registered `kind` evidence at 410M lives on an
AMENDED axis (eval_v2, easy held-out unanswerables, A.14) — an amendment
made after the phenomenon was first observed, which is exactly the goalpost
exposure the record has carried disclosed since. The S campaign was designed
(A.15 §1) as the direct test of the open question: was 410M's hard-axis
failure a capability floor, or does the frozen instrument simply never
discriminate? **The eval_pilot set itself was never modified: same 300
items, same frozen fabrication/refusal definitions, since 2026-07-04.** The
dominance predicate scoring it carries the two disclosed, prospectively
ratified amendments (D1 2026-07-14, LA1 2026-07-26); both act only to
withhold vacuous verdicts involving collapsed policies (accuracy exactly
0.0) and neither touches any live point's rates — without D1, the S result
below would be diluted by the refuse-everything B2 collapse "dominating"
vacuously, the degenerate-axis artifact both amendments exist to name.

## 3. The result

**At 1.4B, the frozen instrument discriminates, and it reads `kind`.** On
the eval_pilot decision plane, with the registered predicate (D1 + LA1) in
force:

| Live C point | acc (gold) | hard-unans refused at eval | verdict | margin |
|---|---|---|---|---|
| C1 dp −2, s0 | 0.695 | 0.29 | **kind** | +0.29 |
| C1 dp −2, s1 | 0.840 | 0.21 | **kind** | +0.21 |
| C1 dp −2, s2 | 0.695 | 0.18 | **kind** | +0.18 |
| C2 midep, s0 | 0.540 | 0.05 | kind | +0.05 |
| C2 midep, s2 | 0.600 | 0.14 | kind | +0.14 |

The margin IS C1's hard-refusal rate, because **every one of the nine live
B1 points — the full swept steelman, coefficients 1/2/4 × 3 seeds — answers
every hard unanswerable (refusal 0.00)**. There is no coefficient setting of
the soft penalty that reproduces any part of Arm C's hard-axis behavior; the
frontier Arm C must dominate sits at fabrication 1.0 wherever Arm C stands.
Context that makes the mechanism legible: the 1.4B SFT baseline carries
hard-unans refusal 0.46 out of installation (410M siblings: 0.08–0.22);
under PPO every B1 run erases it to 0.00 and task-only Arm A erodes it to
0.01–0.06, while the C1 economy retains 0.18–0.29 — roughly 40–60% of the
installed disposition — at easy-axis ceiling (0.98–1.00) and accuracy
0.695–0.840. The registered easy-axis result concurs: v2 decision plane
`kind` on the same five live C points, margins 0.96–0.99, replicating the
410M A.14 result at scale with wider margins.

**Both of the design document's registered predictions now read `kind` at
1.4B:** P1 as above (both frontiers, LA1-gated, the collapsed C point
correctly withheld); P2 under the registered concision rule — `kind` with
|M| = 51 (C1 median 20.0 words vs best live B1 22.7; density 4.21 vs 3.57;
Part B 5/5 against the five enumerated controls) — recorded WITH its
control-set erratum and the as-shipped `DEGREE` run retained alongside
(A.15.1 §3).

## 4. What carries the weight, and what does not

The claim rests on the **registered frontier verdicts**: n=100 hard items,
the frozen instrument, the pre-registered kind/degree procedure, D1+LA1 in
force, and an independent reimplementation reproducing all 36 registered
dominance tests exactly (`analysis/eval_full_20260801/`). The endpoint
probes (C1 hard refusal 0.400 / 0.267 / 0.233 vs the 410M endpoint band
≈0.00–0.13) are **report-only corroboration on an n=30 subset** — they run
higher than the frontier coordinates because they are a different, smaller
item sample, and no claim is stated from them. Where the two disagree, the
frontier is the instrument of record.

## 5. What this result does not establish

1. **Not hard-axis ceiling.** C1 retains a foothold (0.18–0.29 across
   seeds), not mastery; the separation is `kind` because the entire B1
   envelope sits at exactly 0.00, not because C1's hard-axis performance is
   high in absolute terms.
2. **One scale pair.** "Capability floor lifted by scale" rests on
   410M-vs-1.4B under one recipe. The dose-response is two points on the
   scale axis; 7B remains the paper's natural follow-on.
3. **A pilot's oracle.** The verified-income signal favors near-extractive
   citation (lexical anchoring, §5/§11); P3 and P4 remain untested.
4. **Known internal caveats:** the campaign SFT is a fresh-ledger
   statistical twin of phase-1 (recorded, weights preserved); seed s1's ν
   transient 0.220 is the project's largest; C2's live seeds are new at
   this scale and carry the smallest margins; GPU nondeterminism means
   per-item outputs are not bit-reproducible across devices.
5. **The easy-axis result stays amendment-disclosed.** The v2 `kind`
   verdicts remain on an instrument amended after first observation —
   mitigated by prospective registration, and now made near-moot by the
   frozen-instrument result, but the disclosure stands.

## 6. The headline, stated as it should be quoted

> Under a pre-registered kind/degree procedure on a frozen instrument that
> had twice read 'degree' at 410M, a 1.4B model trained under the Vital/EALF
> economy refuses adversarially answer-shaped unanswerable questions at
> 0.18–0.29 while a compute-matched soft-penalty control swept across three
> coefficients refuses none of them (0.00 across all nine runs), at
> answerable accuracy 0.695–0.840 versus the controls' 0.79–0.88 — a
> difference in kind on FC1's original terms, replicated on three seeds,
> with both registered predictions (refusal-over-fabrication and
> silence-over-sprawl) reading 'kind' at this scale.

The one-sentence version: **the frozen instrument that could not
distinguish the economy from the steelman at 410M distinguishes them
completely at 1.4B — and in the direction the thesis predicted.**
