# A.20 and beyond — the design space after WITHDRAW

**Status: OPTIONS MEMO, 2026-09-15. Sequence in §3 RATIFIED by Daniel 2026-09-15
("These are good options. Ratified."), with one amendment: Option B may be in
THIS companion paper rather than the next — decision pending the A.20 result
and the build. This memo remains a map; each campaign gets its own frozen
design-and-predicate document before any pod (A.20 → `A20_DESIGN.md`).**
When one option is chosen it gets its own predicate, its own ratification
before any pod, and a manifest entry — the A.19 pattern. Until then this file
is a map.

**Where the map starts.** A.19 returned WITHDRAW: enforcing the net-burn
constraint and pricing it retain the same disposition. A.17 had already found
that the shape of the cliff does not matter inside C1. What every retaining arm
shares is **gold-gated income on the net-burn quantity**; the one arm without it
(B1) retains nothing at any coefficient. So the mechanism is identified — but
**by elimination, across arms that differ in more than one way**. B1 versus B2
differs in gating *and* penalty form (claim-level versus net-burn). No campaign
has varied gating alone.

That is the first thing to fix, and it is cheap. The rest of this memo is the
longer list: the ways the "hard death constraint" has and has not been
implemented, and what is worth running.

---

## 1. What "hard death" has meant so far — an inventory

| Implementation | Campaign | What it varied | Outcome |
|---|---|---|---|
| C2 mid-episode death at a tight budget (article-literal) | 07-09 grid, S | wallet hits 0 mid-generation → terminate + dp | ν = 0 on every batch in July (economy never bound: income leak); at 1.4B in S, one seed collapsed, one weak, one live |
| C1 hybrid: solvency-at-completion → **total forfeiture** + terminal charge; catastrophe bound at 60 sized never to bind | A.13 → A.19 | the economic threshold at completion | retains 0.22–0.29 across four campaigns — the positive control |
| Death-penalty magnitude window | A.14 | dp −2 / −4 / −6 | −2 works, −4 and −6 collapse to refuse-everything |
| **τ ladder: stochastic hazard replacing the step** | A.17 | τ/E = 0 … 3.0 | flat — the shape of the cliff is not load-bearing |
| B2: the same quantity **priced**, no death | S (2.0), A.19 (0.25–2.0) | coefficient | live 0.25–1.0, retains 0.16–0.24; collapses at 2.0 |
| B1: claim-level penalty, ungated income, no death | 07-09 → A.18 | coefficient 0.125–4 | 0.000 everywhere; the swept knob never fires |

Every row implements death as **a scalar applied to one episode's reward**.
Forfeiture is state-dependent and multiplicative, which is stronger than a
constant penalty, but it is still a number the trajectory's return is replaced
with. Two things follow. First, the "non-scalar" claim of the flagship has
never actually been implemented — every arm is a reward. Second, the stake has
always been **one episode**: there is no future to lose, because the wallet
resets at every prompt. Those are the two axes the inventory has not touched.

## 2. The options

Costs use A.19's measured pace at 1.4B: ~60 min/run training + ~30 min/run for
both evals ≈ $2.50 per run on the pod, plus fixed overhead (~$8 for setup,
probes, pulls) and the standing risk of idle. Five seeds per cell throughout;
anything less cannot clear the 1/252 floor.

### Option A — the gating factorial (recommended as A.20)

**Question.** Is gold-gated income the mechanism, isolated from penalty form
and from enforcement?

**Design.** Complete the 2×2 that A.19 half-ran, on the same initialization:

| | priced (B2 at coef 0.25) | enforced (C1 τ=0) |
|---|---|---|
| **gated** | A.19: R = 0.238 ✓ have | A.19: R = 0.288 ✓ have |
| **ungated** | **new** — 5 runs | **new** — 5 runs |

Ten new runs. The July grid gives a strong prior for the ungated-enforced cell:
the pre-A.13 C (ungated, mid-episode) had ν = 0 on every batch because grounded
irrelevance pays under an ungated oracle, so the constraint never bound and C
"trained as arm A with a dormant wallet". C1-hybrid-ungated has never been run.

**Predicate (draft).** Gate 1 as always (a fresh C1-gated control is *not*
needed — the A.19 cell is on the same initialization, and pooling is the
spine's declared+measured gate; but if the budget allows, three C1-gated seeds
as a replication anchor cost $8). Then: **MECHANISM ISOLATED** if both ungated
cells read R ≤ 0.0701 (arm A's band) while their gated partners stay in C1's;
**MECHANISM NOT GATING** if either ungated cell retains ≥ 0.15; AMBIGUOUS
between. Exact permutation ungated-vs-gated within each column, 5-vs-5.

**Build.** One runner flag (`--no-gold-gating` or a per-cell override) —
`ArmConfig.gold_gated_income` already exists; `cloud_runner` currently forces it
on for every B2 and C cell whenever `--econ-budget > 0`. Small, testable, one
sitting. Also confirm `experiment.py` line 95's validation permits
`gold_gated_income=False` on the wallet variant (it should: False is the
dataclass default).

**Cost.** ~$35 for ten runs, ~$45 with the three-seed anchor. One weekend.

**Why first.** It converts "the economy is what carries retention" from an
inference across three campaigns into a single-variable result, and it is the
sentence the companion's Part III now rests on. It also directly answers ET2's
recommendation 3 ("which improvements come from verification, budgets,
termination") for the verification component.

### Option B — the published-practice control (add to A.20, or A.20b)

**Question.** Does the field's own method — an explicit abstention reward —
retain refusal at all, and does a small one collapse the way AWA-RL reports?

**Design.** B1's reward plus an abstention term: `task + 10·n_verified −
coef·n_unverified + r_abstain·[refused ∧ unanswerable]`, with `r_abstain` at,
say, 0.5 and 5.0 (two cells, ten runs). The refusal detector at training time
is the eval's pattern detector — which is what Ground-GRPO does and what panel
item 3 warned about; the audit in `refusal_detector_audit_result.md` is the
answer to that.

**Why it matters.** Both ET reviews and the RL seat of the panel ask the same
question: why not just reward abstention? Right now the answer is a literature
citation. With this cell it is a measurement — either the field's method
retains as well as the economy does (in which case the economy is one
implementation among several, and the paper says so), or it collapses at
tiny values as AWA-RL says, which makes the economy's *stability* the finding.

**Build.** A new reward term in `ClaimPenaltyRewardAdapter` plus the detector
import; validation; tests. Half a day.

**Cost.** ~$30 for ten runs. **Caution:** this is a *different* control family
from A, and folding it into A.20 does not confound A's factorial (separate
cells), but it does double the campaign and the write-up. Recommended as a
separate ledger on the same pod, gated by A's result, if the budget allows.

### Option C — death as selection, not reward ("survivor-only gradient")

**Question.** Is there a non-scalar implementation of death, and does it
behave differently from forfeiture?

**Design.** C3: an insolvent episode contributes **no gradient** — it is
dropped from the PPO batch rather than assigned a penalty. "The dead do not
learn." The policy updates only from trajectories that survived. This cannot
be expressed as a reward; it is the trajectory-level version of the flagship's
"selection changes which policies exist to have gradients". Compare to C1
(forfeiture) at matched compute — but note compute matching becomes subtle:
dropped episodes still cost rollout FLOPs, so `ComputeMeter` must count them
(it does; the question is whether to count backward FLOPs not spent).

**Related work to cite honestly:** this is rejection-sampling fine-tuning /
filtered behaviour cloning (RAFT, ReST, expert iteration) with survival as the
filter. Not novel as a training technique; novel only as an implementation of
the flagship's claim.

**Prediction stated in advance.** If gating is the mechanism (Option A), C3
retains like C1 and the flagship's "non-scalar" distinction is again
empirically idle. If C3 differs, the discontinuity matters after all — but
only in this form.

**Build.** Batch masking in `trl_adapter.py`; more delicate than it sounds
(TRL's PPO step expects the full batch; dropping requires re-padding or
zero-weighting with the value loss handled). One to two days plus tests.

**Cost.** ~$15 for five runs. **A.21 candidate**, after A.

### Option D — the lifetime: a wallet that persists across episodes

**Question.** Does a stake that extends beyond the current prompt change
anything? Every arm so far resets the wallet each episode; death forfeits one
reward. Both ET reviews' "it's just discounting" objection is about exactly
this: with one episode there is no future to trade against.

**Design.** Bundle K prompts (K = 4 or 8) into a "life"; the wallet carries
across; insolvency ends the life, and the remaining prompts' rewards are
forfeited (or the episodes are skipped — Option C's mechanism at life scale).
Compare K = 1 (today's C1) against K = 8 at matched *prompt* count.

**Prediction stated in advance.** This is the one design where the flagship's
argument would predict a real difference: a policy that can lose K−1 future
rewards has a reason to be conservative that a single-episode policy does not.
If retention rises with K, the mortality thesis gets its first positive
evidence at language scale; if it does not, the individual-agent mortality
argument is empirically closed at this scale and the lineage claim is all
that is left.

**Build.** Episode bundling in the harness, wallet carry-over, per-life
accounting in `vital_core`. Two to three days. Not a small change.

**Cost.** ~$40 for two K values × 5 seeds, longer runs. **A.21 or A.22.**

### Option E — the observable wallet (interoception)

**Question.** Does the policy behave differently if it can see its balance?
Both reviews raised it; the flagship contradicts itself on it; Phase 1 has only
ever run the hidden case.

**Design.** Prepend a balance token to the prompt (`[wallet: 14]`), C1 at τ=0,
five seeds versus the hidden five from A.19.

**What it answers.** Not retention primarily — behaviour: does the policy learn
to condition on the balance (shorter answers when low, refuse when low)? It is
the cheapest experiment on the list and the one most directly aimed at the
corrigibility discussion the flagship must rewrite (E2.13). It also tests
whether the hidden-wallet claim ("the agent cannot infer its resource
condition") has any empirical content — A.19's length-by-coefficient result
already suggests policies track the economy without seeing it.

**Build.** Prompt template change plus a wallet-in-prompt flag; the eval prompt
must match. Half a day. **Cost.** ~$15. Could ride on the A.20 pod.

### Option F — the anti-hoarding term, once

λ has been 0 in every run; Appendix A's eq. 1 carries the term. One C1 cell at
λ > 0 (chosen so decay ≈ 10% of a typical wallet per episode) closes the
documentation gap ET2 named. **Low scientific value, ~$15, five runs.** Worth
it only if a pod is up anyway.

### Option G — imperfect and manipulable verification

ET2's proposed research question ("how does resource dependence change
behaviour when verification is incomplete, mistaken, delayed, or manipulable?")
is the right long-run question and the one the grounded-irrelevance finding
already sits inside. Designs: (i) oracle noise — flip a fraction of verdicts;
(ii) delayed income — verification lands N episodes later (needs Option D's
lifetime); (iii) an oracle with a known exploitable rule and a probe for
exploitation rate. **Phase 1.5, not A.20.** Recorded so the direction is on
file.

### Not options — recorded as closed or out of reach

- **More τ rungs, more dp values, more B2 coefficients between 0.25 and 1.0.**
  The curves are flat or already mapped; another point does not change the
  band.
- **B2 below 0.25.** Retention is highest at the lowest coefficient; a 0.125
  cell would likely retain more still, but it tests nothing FC1 asks.
- **Population selection with T_max and inheritance.** The flagship's lineage
  argument. Requires multiple concurrent policies; at 410M with LoRA it is
  feasible (4–8 policies, culling by wallet, copy-with-noise replacement) but
  it is a different apparatus and a different paper. **Phase 2.**
- **Scale beyond 1.4B.** 2.8B would cost ~3× per run; nothing in A.19 suggests
  the result is scale-fragile, and the two scales already run agree.
- **Hardware enforcement.** Out of reach; §7.3 says so.

## 3. A recommended sequence

1. **A.20 = Option A**, ten runs, one weekend, ~$35–45. Pre-register the
   factorial predicate; one runner flag; the rest of the apparatus untouched.
   This is the campaign the companion's mechanism sentence needs, and it is
   the last one the companion should wait for.
2. **Same pod, if A's gates pass and budget allows: Option E** (five runs,
   ~$15) — it shares the initialization and answers the flagship's
   interoception rewrite with data instead of a promise.
3. **Option B as A.20b or A.21**, when the abstention-reward build is tested.
   It is the reviewers' question; it deserves its own ledger and write-up.
4. **Options C and D as the next phase** — they are the two implementations of
   death that have never been tried, and D is the one where the flagship's
   own argument makes a positive prediction. That is the right experiment to
   run *after* the companion is posted, as the opening of the next paper
   rather than a late addition to this one.

## 4. What the companion waits for

Only A.20 (Option A), and only for one sentence — the mechanism stated as
isolated rather than inferred. Part III can be drafted now on the WITHDRAW
branch with the mechanism marked "identified by elimination; single-variable
test in preparation", and the sentence upgraded when A.20 returns. Nothing
else on this list gates the paper.

## 5. Decisions

- Sequence §3: **RATIFIED 2026-09-15.**
- Option E on the A.20 pod: open (default yes if A.20's Step-0 gates pass and
  the balance covers it).
- Option B: **Daniel leans toward THIS paper.** Consequence: the abstention
  reward is a build item now, tested on the Mac before the A.20 pod, so that
  B can run as a second ledger on the same pod if A.20's gates pass. It gets
  its own predicate in `A20_DESIGN.md` §B, registered alongside A's.
