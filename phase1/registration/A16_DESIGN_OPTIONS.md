# A.16 Design Options — registering P2 (silence over sprawl), and adopting the RunPod MCP server

**Status: RATIFIED 2026-07-26 (desk session, $0 GPU; all decisions 1-by-1 with
Daniel, each as recommended).** Companion to `A15_DESIGN_OPTIONS.md`. Canonical
record = Design Doc Addendum A.16.

**Ratified:** (a) **P2-R1** — P2 becomes a REGISTERED prediction from the S
campaign onward, judged by a two-part rule: dominance over Arm B's swept
concision frontier at matched accuracy, AND a paired per-item superiority test
against every live control; (b) **M1** — "matched task quality" means the
item-level intersection of answerable items every live config answers
gold-correct, with the all-items view reported alongside; (c) **U1** — length is
counted in whitespace WORDS (the wallet's charging unit) with sub-word tokens
reported alongside; (d) **MCP-1** — the RunPod MCP server is adopted with
READ + STOP scope only; pod creation and volume resizing stay manual.

---

## 1. Context and the goalpost disclosure

The design document committed to two predictions. P1 (refusal over fabrication)
has carried three campaigns and now holds registered `kind` verdicts. P2 —
shorter, higher-information-density output at matched task quality — was never
reported as a result until 2026-07-26, when it was computed retrospectively from
the A.14 artifacts and **confirmed** (`analysis/p2_concision_20260726/`): on the
52 items every live policy answered correctly, C1 was the shortest and densest
policy in the grid, shorter than the task-only control on 26 items and longer on
1, with the saving concentrated on responses where the control ran long.

That measurement is **report-only and non-registered**, because no pre-committed
decision rule for concision existed. This addendum creates one.

**Goalpost risk, stated plainly.** The metrics registered below were chosen
*after* seeing the 410M result. That is the same exposure the eval-v2 amendment
carried (A.14 §2), and the mitigations are the same three: registration happens
**before** the campaign that will be scored on it; the outcome at 1.4B is
genuinely unknown (installation may not even hold at that scale); and the A.14
measurement **stays non-registered forever**, exactly as the 07-13 re-score
stayed non-registered under eval v2. Amendments in this project are prospective,
never retroactive. In addition, the tolerances below are stated together with
the 410M margins they would have faced, so a reader can see for themselves that
they are not tuned to barely pass.

## 2. Decision (a) — the registered rule  **← P2-R1 RATIFIED**

- **P2-R1 — dominance over the swept frontier AND a paired per-item test.
  RATIFIED.** Both parts must pass. Part A mirrors §8.3's structure exactly: the
  steelman is swept, and Arm C must beat the whole envelope, not merely the
  average control. Part B adds the item-level pairing that turned out to be
  where the 410M signal actually lived — the same items, answered by every
  policy, so the comparison controls for item difficulty rather than assuming it
  averages out. Full specification in Addendum A.16 §2.
- **P2-R2 — dominance only.** The cleanest mirror of P1, but it discards the
  paired view, and the 410M data showed exactly why that view matters: the
  aggregate medians differ by 2–4 words while the per-item picture is 26-to-1
  one-directional with half the items byte-identical. A rule that cannot see
  that is a weaker rule. Rejected.
- **P2-R3 — paired test only.** Statistically explicit but drops the swept
  steelman, which is the structural feature that makes the P1 claim strong: it
  is not "C beats a control" but "C beats every setting of the control anyone
  could have chosen." Rejected.
- **P2-R4 — keep P2 report-only forever.** Zero goalpost risk, and defensible.
  Rejected because it permanently prevents half the design document's stated
  thesis from ever carrying a verdict, while the other half carries registered
  ones — an asymmetry with no principled basis now that a rule can be written
  before the data exists.

## 3. Decision (b) — "at matched task quality"  **← M1 RATIFIED**

- **M1 — item-level intersection. RATIFIED.** The registered set is the
  answerable items that EVERY live config answers gold-correct. Every policy
  then sits at accuracy 1.000 on that set by construction, so quality is matched
  *literally* rather than approximately, and any length difference cannot be
  explained by one policy answering easier questions. The all-items view is
  computed and reported alongside (at 410M it showed the same ordering).
  Registered floor: if the intersection holds fewer than 30 items the verdict is
  `undefined_matched_set_too_small` — below that the paired test has too little
  power to mean anything.
- **M2 — accuracy-band matching** (reuse §8.3's registered 0.10 band). Larger n
  and consistent with existing machinery, but quality is only approximately
  matched, and a 0.10 band is wide enough that a policy answering measurably
  fewer questions could look concise for the wrong reason. Rejected as primary;
  the all-items table serves the same transparency purpose.
- **M3 — both, neither primary.** Most conservative, but a split outcome would
  need a desk adjudication that is itself unregistered — importing discretion
  into the rule it was written to remove. Rejected.

## 4. Decision (c) — the length unit  **← U1 RATIFIED**

- **U1 — words primary, sub-word tokens alongside. RATIFIED.** The Energy Wallet
  charges **per word**; words are therefore the unit in which the agent actually
  experiences the cost this prediction is about, which makes them the meaningful
  denominator for both length and density. Tokens are computed and reported
  alongside at eval time (the tokenizer is on the pod), and the design
  document's original "per 100 tokens" phrasing is noted so no one reads the two
  figures as interchangeable.
- **U2 — tokens primary.** Matches the design document's literal wording and the
  usual convention in the literature, but is one step removed from the cost the
  agent pays. Rejected as primary, retained as the reported companion.

## 5. Decision (d) — the RunPod MCP server  **← MCP-1 RATIFIED**

RunPod ships an official MCP server (`npx @runpod/mcp-server`) covering pods
(create, list, stop), network volumes, serverless endpoints, templates and
registries, plus a no-auth documentation server. **It exposes no billing or
spend capability**, so the Step-0 balance check and the spend audit remain
console work.

- **MCP-1 — adopt with READ + STOP scope. RATIFIED.** Claude may query pods and
  volumes and may STOP a pod; **pod creation and the volume resize stay manual
  with Daniel.** Rationale: stopping is the safe direction and the one lesson 9
  actually wants — it converts "stop the pod at every multi-hour pause" from a
  discipline someone has to remember into something enforceable, which is
  precisely where A.14 lost ~$75. Creation is the action that spends money, and
  this project has already had a double-launch that clobbered a live ledger
  (2026-07-06) and an out-of-funds force-stop that wiped a container. Concrete
  wins: the Step-2c 200 GB volume gate becomes a query, and Step 12's
  zero-running-pods check becomes verifiable rather than eyeballed. Key hygiene:
  mint the API key immediately before the campaign and delete it after, matching
  the pattern where every prior key died with its pod.
- **MCP-2 — full access including create/resize.** Fewer manual steps; hands the
  money-spending action to an agent in a project with a clobber incident on
  record. Rejected *as an intent* — but see the amendment below, which shows the
  key scope MCP-1 assumed does not exist, so the key actually minted is
  read/write and MCP-1 survives only as a behavioural rule.
- **MCP-3 — docs server only.** Zero risk and near-zero benefit; none of the
  pod, volume or stop capabilities that motivate adoption. Rejected.
- **MCP-4 — skip for S.** Nothing new to trust mid-campaign, and the runbook
  already works manually. Rejected: the stop-discipline win is worth more than
  the novelty risk, and read+stop scope bounds the downside.

### 5.1 — AMENDMENT (same session): the ratified scope is not expressible

Checked against RunPod's documentation immediately after ratification: API keys
are **All**, **Restricted**, or **Read Only**, and Restricted's granular controls
operate **per Serverless endpoint, not per operation**. There is therefore no
scope meaning "read pods and stop them, but do not create them." The choice
collapses to: *Read Only* (technically safe, but forbids the stop — the main
prize) or *Read & Write* (permits the stop, and also permits creation).

**Ratified with Daniel, options put to him with the trade stated: Read & Write**,
to keep the stop capability that lesson 9 wants. `Key 1` was minted 2026-07-26
with Read & Write. **The "no creation, no resize" half of MCP-1 is now a
BEHAVIOURAL commitment by Claude, not a technical control — a materially weaker
guarantee than §5 originally recorded.** Compensating controls: a standing
never-invoke rule with stop-and-ask on any apparent need; every MCP write action
logged to PROJECT_STATE with its timestamp; a post-campaign RunPod audit-log
check confirming no pod was created by anything other than Daniel; and the
existing mint-before / delete-after key hygiene. Recorded honestly rather than
left implied, because a guarantee that quietly downgrades from technical to
behavioural is exactly the kind of thing this project's record exists to catch.

## 6. Build items implied (desk, $0, before the S grid)

1. **`compute_p2.py`:** implement the registered verdict (Part A dominance with
   the stated tolerances, Part B paired test with the Bonferroni-corrected α and
   the asymmetry floor, the live-point precondition, the matched-set floor, and
   the four-way verdict map); emit `p2_verdict.json`; add the sub-word token
   columns. Regression tests, including a replay against the A.14 artifacts that
   must reproduce the recorded descriptive numbers unchanged and must label the
   A.14 result NON-REGISTERED.
2. **`GPU_RUNBOOK.md`:** add the P2 registered gate to the eval step; add the
   MCP read+stop notes at Steps 0, 2c, 7 and 12; record the key-hygiene rule.
3. **Design doc renderings:** STALE as of Addendum A.16 — regenerate.

---

*Cross-references: Design Doc Addendum A.16 (canonical),
`analysis/p2_concision_20260726/` (the non-registered A.14 measurement this
registers a rule for), `A15_DESIGN_OPTIONS.md`, `GPU_RUNBOOK.md`,
`PROJECT_STATE.md`.*
