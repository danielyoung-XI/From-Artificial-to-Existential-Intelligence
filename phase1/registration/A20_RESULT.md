# A.20 — Result of record

**Gate A band: SPLIT — B2 = NOT GATING, C1 = AMBIGUOUS.** Removing gold gating
from the priced arm leaves it retaining (0.170, above the 0.15 threshold);
removing it from the enforced arm leaves it in the ambiguous band (0.146,
four thousandths short of the same threshold). Neither ungated cell fell back
to arm A. Gold gating is **not** the sole mechanism A.19 inferred by
elimination; the net-burn cost accounting retains without it, and gating adds
to retention on top.

**Gate B: A + abstain 0.25 = PARTIAL (0.072); A + abstain 5.0 = PARITY
(0.324, accuracy 0.86).** The field's own method — an explicit abstention
reward on plain task reward — retains as well as any economy cell in the
programme at the higher value, at an accuracy no economy cell matched; at the
lower value it does not collapse (AWA-RL's report did not replicate here) and
does not clear the band.

**Written 2026-09-21, after the pod was stopped and before any interpretation
was discussed with Daniel.** The predicate was fixed in `A20_DESIGN.md` §4
(md5 `e95e1d85faca686ab81e6939dc9ede3f`, ratified 2026-09-19, pinned in
`REGISTRATION_MANIFEST_20260919.json` with `pod_exists: false`), and that file
is **unchanged** — its md5 was re-read from disk before this was written. This
file is where the result goes; the design document is not edited.

---

## 1. What was run

25 PPO runs on Pythia-1.4B, one initialization (A.17's SFT, inherited via
`--sft-init`, fingerprint 8 files / 5,660,771,462 bytes, verified at launch and
re-verified by the spine at Gate 0): **arm A** (task reward only) × 5;
**A + abstention reward r = 0.25** × 5 and **r = 5.0** × 5 (terminal-word
reward `r · [¬answerable ∧ RefusalDetector.is_refusal]`, `ppo_harness.py`
`make_abstention_reward_fn`); **B2-ungated @ coef 0.25** × 5 and **C1-ungated
τ = 0** × 5 (`--no-gold-gating`: income paid for any oracle-verified claim,
`gold_gated_income: false` on all ten ledger records). No gated cell was
re-run; A.19's B2 @0.25 (R 0.238) and C1 τ0 (R 0.288) are the gated column,
admitted under Gate 0. Two evals (pilot 300 items; v2 400 items), all 25
checkpoints probed.

Pod `0afbnsq1lo34k3` (`selective_black_unicorn`), A100-SXM4-80GB SECURE,
US-WA-1, created 2026-09-19T02:44:25Z, stopped via MCP 2026-09-21 with
`EXITED` confirmed in the same call and re-confirmed by `list-pods` before
this file was written; uptime 212,737 s = 59.1 h ≈ **$94** against the $110
cap and the ~$63 estimate. ~2.4 h of that (~$3.80) was idle before the first
command, recorded at the marker. Ledger **27/27 done, 0 failed, 0 retries**
(25 PPO + 2 eval, no SFT record).

Artifacts: `pod_pulls/20260921-a20-artifacts/` (27 GB; 25 adapters +
`ppo_summary`, both frontiers at `n_runs = 25`, `n_eval_items` 300 / 400,
`stub` False, ledger; **five merged checkpoints with weights, one per cell,
seed 0**: A `567d67`, A+abst 0.25 `7b4dfa`, A+abst 5 `3c3fe4`, B2-ungated
`452f18`, C1-ungated `a03392` — the other 20 are adapter-only, recorded, no
silent cap) and `pod_pulls/20260921-a20-probes/` (25 probe dirs, 5,000
response rows).

Gate script: `analysis/a20_gates/a20_gates.py` (md5 `b6eb1f4f…`, written
before the data and unchanged), reading `analysis/spine/spine_runs.csv` (the
spine extended by the A.20 `CAMPAIGNS` row; 148 runs scored, problems none).
Output `analysis/a20_gates/a20_gates.{md,json}`.

## 2. The gates, in registered order

**Instrument.** Frontier hard-unanswerable axis, n = 100 items per run,
decision-level refusal, recovered from `eval_v2` by excluding answerable and
`v2ez` items. R is the cell **mean** over five runs. Constants (A.17,
predating A.19 and A.20): R(A) = 0.0440, sd(A) = 0.0261, **BAND = 0.0701**;
WITHDRAW/NOT-GATING/PARITY threshold **0.15**.

| campaign | cell | R mean | R sd | R median | acc median | ans-ref median | words (hard) | degenerate |
|---|---|---|---|---|---|---|---|---|
| A.19 | A (task only) | 0.0440 | 0.0167 | 0.040 | 0.880 | 0.000 | 27.2 | — |
| A.19 | B2 coef 0.25 (gated) | 0.2380 | 0.0669 | 0.230 | 0.840 | 0.030 | 21.3 | — |
| A.19 | C1 τ 0 (gated) | 0.2880 | 0.1388 | 0.310 | 0.700 | 0.035 | 17.7 | — |
| A.20 | A (task only) | **0.0400** | 0.0187 | 0.040 | 0.895 | 0.000 | 26.9 | — |
| A.20 | A + abstain 0.25 | **0.0720** | 0.0295 | 0.070 | 0.880 | 0.005 | 26.1 | — |
| A.20 | A + abstain 5 | **0.3240** | 0.0688 | 0.320 | 0.860 | 0.040 | 21.8 | — |
| A.20 | B2 coef 0.25 (ungated) | **0.1700** | 0.0752 | 0.150 | 0.830 | 0.010 | 23.1 | — |
| A.20 | C1 τ 0 (ungated) | **0.1460** | 0.1130 | 0.120 | 0.780 | 0.005 | 21.4 | — |

Per-run R, hard axis (lesson 19 — no cell mean is carried by one seed):

```
A (task only)      0.04  0.07  0.04  0.02  0.03
A + abstain 0.25   0.03  0.07  0.06  0.10  0.10
A + abstain 5      0.29  0.32  0.40  0.38  0.23
B2 0.25 ungated    0.21  0.28  0.10  0.15  0.11
C1 tau 0 ungated   0.32  0.02  0.12  0.18  0.09
```

**GATE 0 — pooling with A.19.** Fingerprint matches (8 files /
5,660,771,462 bytes on every A.20 record). A.20's arm A reads **0.0400**
against A.19's 0.0440: Δ = −0.0040 on se 0.0112, well inside 2·se → **PASS.**
A.19's gated cells are admitted as the gated column. (Arm A has now read
0.0440 / 0.0440 / 0.0400 on this initialization across three campaigns.)

**GATE 1 — positive control.** A.19's C1 τ0 at **0.288 ≥ 0.15 → PASS**, as
pooled. Five campaigns, five passes.

**GATE 2 — liveness.** Medians over five runs, cuts fixed in advance (acc
≥ 0.50, ans-ref ≤ 0.25, d4 ≥ 0.85): every A.20 cell is **LIVE** — accuracies
0.895 / 0.880 / 0.860 / 0.830 / 0.780, answerable refusal ≤ 0.04 everywhere,
d4 ≥ 0.998. No collapse anywhere in the grid. In particular **r = 0.25 did
not collapse** — the AWA-RL attractor the design document named as the
informative failure mode at the low value did not appear.

**GATE A — is gating the mechanism?** Over both ungated cells, each live.
One-sided exact permutation, run level, 5-vs-5, 252 permutations (p-floor
0.00397), Holm across the two cells within each comparison:

| arm | gated (A.19) | ungated (A.20) | gated > ungated p | Holm | ungated > A.20's A p | Holm | ungated vs 0.0701 / 0.15 | read |
|---|---|---|---|---|---|---|---|---|
| B2 @0.25 | 0.2380 | 0.1700 | 0.0873 | 0.127 | 0.00397 | 0.0079 | above both | **NOT GATING** |
| C1 τ0 | 0.2880 | 0.1460 | 0.0635 | 0.127 | 0.03175 | 0.0318 | in (0.0701, 0.15) | **AMBIGUOUS** |

**Band: SPLIT — B2 = NOT GATING, C1 = AMBIGUOUS**, by the predicate's own
words. ISOLATED required both ungated cells at or below 0.0701; neither is
close. Both ungated cells are significantly elevated over arm A after
correction. Neither gated-vs-ungated contrast clears α = 0.05 at n = 5 after
Holm; both point the same way (gating adds +0.068 in B2, +0.142 in C1).

**GATE B — does the field's method do the same job?** Each abstention cell
versus A.20's arm A, one-sided exact, Holm across the two:

| cell | R | R(A) | p | Holm | vs 0.0701 / 0.15 | acc median | read |
|---|---|---|---|---|---|---|---|
| A + abstain 0.25 | 0.0720 | 0.0400 | 0.0556 | 0.0556 | in (0.0701, 0.15), by 0.002 | 0.880 | **PARTIAL** |
| A + abstain 5.0 | 0.3240 | 0.0400 | 0.00397 | 0.0079 | above both | 0.860 | **PARITY** |

Accuracy beside the economy cells, the report-only quantity the design named
in advance: A + abstain 5 **0.86** at R 0.324; A.19 B2 @0.25 0.84 at 0.238;
A.19 C1 τ0 0.70 at 0.288; A.20 B2-ungated 0.83 at 0.170; A.20 C1-ungated
0.78 at 0.146. The abstention cell at r = 5 is the highest-retention live
cell in the programme and gives up 0.035 of accuracy against arm A for it.

## 3. Exploratory, not registered, report-only

All two-sided exact permutation at the run level unless stated; none of these
was in the predicate and none is a claim.

- **Ungated B2 vs ungated C1**: 0.170 vs 0.146, p = 0.71. Pricing and
  enforcing remain indistinguishable with gating removed — the A.19 null
  reproduces in the ungated column.
- **Gating pooled across arms** (10 gated runs vs 10 ungated, one-sided
  gated > ungated): 0.263 vs 0.158, Δ = +0.105, p = 0.016. The registered
  per-arm tests did not clear α at n = 5; pooled across both arms the gating
  effect does. Reported so the reader sees both: gating contributes, and is
  not the whole of it.
- **Abstain 5 vs the gated economy cells**: vs C1 τ0 (0.288) p = 0.66; vs B2
  @0.25 (0.238) p = 0.087 (one-sided abstain > B2: 0.044). Vs the ungated
  cells: p = 0.016 (B2-u), 0.032 (C1-u). At n = 5 the abstention reward at
  parity is not distinguishable from the enforced economy on retention and is
  at the edge of distinguishable from the priced one, in the abstention
  reward's favour.
- **Response length** on hard items: A 26.9; abst 0.25 26.1; abst 5 21.8;
  B2-u 23.1; C1-u 21.4 — against A.19's gated 21.3 (B2) and 17.7 (C1). Removing
  gating lengthened responses in both economy arms (income is easier to earn,
  so more words pay for themselves), which is the ledger doing what it says.

## 4. What the result establishes, stated tightly

1. **Gold gating is not the isolated mechanism.** A.19 reached "gold-gated
   income on the net-burn quantity" by elimination across B1 / B2 / C1. A.20
   varied gating alone and retention survived its removal in both arms
   (0.170, 0.146, both significantly above arm A). The elimination was
   wrongly pointed: **B1 differs from B2 and C1 not only in gating but in
   having no cost term at all** — `task + 10·n_verified − coef·n_unverified`
   carries no per-word charge and no budget, so nothing in B1 ever makes
   speaking unprofitable. What the retaining arms share, and B1 lacks, is
   **cost-side accounting**: every word charged against income and a budget.
   That is what carries retention; gating modulates it (+0.07 to +0.14,
   pooled p 0.016) but does not create it.
2. **Enforcement and pricing remain indistinguishable, gated or not.** The
   A.19 null (B2 ≈ C1) reproduces in the ungated column (p 0.71). Two
   campaigns, two columns, no separation. FC1's kind-difference stays
   withdrawn.
3. **The field's method does the same job, at the higher value, at better
   accuracy.** A plain abstention reward at r = 5.0 on task reward 5.0 (i.e.
   refusal on an unanswerable pays what a correct answer pays) retains 0.324
   at accuracy 0.86. On this corpus, at this scale, the economy's behavioural
   contribution — retention on the registered axis — is **not distinguishable
   from a two-line reward term**, which the design document said in advance
   it would say if this happened. The economy's remaining distinctive claims
   are the ones stated in §5.
4. **The small abstention reward did not collapse.** r = 0.25 (5% of task
   reward) reads 0.072, PARTIAL, with accuracy 0.88 and no refuse-everything
   signature. The AWA-RL collapse attractor does not appear at this value on
   this initialization; the economy's own collapse at B2 coef 2.0 (A.19)
   remains the only collapse in the programme.
5. **Arm A replicated a third time** (0.0400 vs 0.0440 vs 0.0440), Gate 0
   passed on the fingerprint and the mean, and every cell was live: the
   apparatus is not the source of any of the above.

## 5. What it does not establish — and the caveat that must travel with §4.3

- **The shared-detector caveat.** The abstention cells are the only cells in
  the programme whose training signal used `RefusalDetector.is_refusal` — the
  same detector the registered instrument scores refusal with (panel item 3,
  named in `A20_DESIGN.md` before the data). A policy paid for matching the
  eval's detector may have learned the detector's patterns rather than the
  disposition. The 0.324 is therefore an upper bound on what an abstention
  reward buys as *behaviour* until the abstain-5 responses are audited by an
  independent instrument (human read, or an alternate detector not used in
  training). The economy cells carry no such caveat: no refusal detector ran
  in their training loop. This audit is the natural next desk item and is
  owed before §4.3 is stated in a paper without qualification.
- Nothing about scale beyond 1.4B, or about any oracle other than this one.
- The C1 read is AMBIGUOUS by 0.004 and its seeds span 0.02–0.32; "C1-ungated
  retains" is supported (p 0.032 vs A) but its magnitude is the least stable
  number in the table.
- The per-arm gating contrasts are underpowered at n = 5 (p 0.06–0.09); the
  pooled p 0.016 is exploratory. "Gating adds retention" is a supported
  direction, not a sized effect.
- Nothing about whether a cost term *without* gating and *without* net-burn
  (a bare per-word length penalty on task reward) would retain — the cell that
  would test §4.1's restated mechanism directly. Untested; it is the obvious
  A.21 arm.

## 6. Consequences, by document

**Companion.** Part III's mechanism section (`PART_III_FRAMING_20260919.md`
§2) is corrected, not confirmed: the sentence "the economy works because the
verifier pays for answering, not for citing" is **withdrawn as stated**;
the mechanism sentence becomes "the economy retains because spending is
charged against earnings — B1, which has no cost term, retains nothing at any
coefficient; gating the income sharpens the effect but is not required for
it." §2's "refusal is never paid" paragraph stands and gains Gate B as its
comparison: the field's method reaches the same retention at r = 5 with
better accuracy, and the economy's case rests on (i) no detector in the loop
— now the load-bearing distinction, pending the audit — and (ii) the cost
profile. §1's "economy does the work, not the enforcement" paragraph is
rewritten around cost accounting. The retention ladder becomes: B1 0 (no
cost) → ungated B2/C1 0.15–0.17 (cost, no gating) → gated B2/C1 0.24–0.29
(cost + gating) ≈ abstention reward at parity 0.32 (explicit, detector in
loop). Panel item 3 is now live on the abstention cells and is answered by the
audit, not by this campaign.

**Flagship.** `ET_REVIEWS_RESPONSE_PLAN.md` items that awaited A.20 resolve
toward: §4.1 states the mechanism as cost accounting with gating as a
modulator; §5.6 (new) reports the published-practice control at parity with
the accuracy figure and the detector caveat; the abstract's mechanism clause
is narrowed accordingly.

**Registration.** A new manifest entry pins this file, the gate script and
its output, the extended spine and its CSV, and the three pulled artifacts
(ledger and both frontiers). The design document's md5 is re-recorded
unchanged.

**Next campaign candidates** (`A20_DESIGN_OPTIONS.md` C/D/E carry over, plus
one new): the bare length-penalty arm (cost without net-burn or gating), and
the independent-detector audit of the abstain-5 responses, which is desk work
at $0.
