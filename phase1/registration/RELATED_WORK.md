# RELATED_WORK.md — literature grounding for the Phase 1 Protocol

> **⚠ SUPERSEDED FOR CITATION METADATA (2026-08-23).** All 21 entries were
> verified against arXiv, ACL Anthology and publisher pages; fourteen carried a
> wrong or missing field. **Use `VERIFIED_CITATIONS.md` as the bibliography
> source, not this file.** The survey findings and the component->precedent map
> below remain valid and are still the basis of the paper's related-work section.
*Compiled 2026-07-05 from a web survey conducted before the 3e part 5 build.
Purpose: (a) confirm the pilot's task/training/eval design follows
state-of-the-art practice, (b) bank citations for the paper's related-work
and framing sections, (c) record where the design deviates from published
work — the deviations ARE the contribution. Author lists and venues marked
[verify] must be checked against the actual PDFs before any submission.*

---

## 1. The headline finding of the survey

Every component of the Phase 1 pipeline (SFT refusal initialization → RL
with a verifiable grounding signal → NLI-checked citation eval) has a direct,
citeable state-of-the-art precedent. Critically, **every published RL method
found delivers its grounding/abstention signal as a soft, tradable reward
term — i.e., the entire published field sits inside Arm B's family.** No
published method implements a hard, non-tradable budget constraint with
termination (Arm C / EALF). Two consequences for the paper:

1. **Arm B is not a synthetic control; it is a steelman of current published
   practice, swept across coefficients.** The related-work section should say
   this explicitly and cite Ground-GRPO / Abstain-R1 / the RAIT line as
   instances of the soft-signal family.
2. The frontier-dominance test (§8.3) asks a question the field has not
   asked: not "does a grounding reward help?" (it does; published), but
   "can ANY soft coefficient reproduce what the hard constraint does?"

---

## 2. Component → precedent map

| Phase 1 component | Published precedent | Use in paper |
|---|---|---|
| SFT refusal templates on unanswerables (3e pt 1) | Refusal-Aware Instruction Tuning: R-Tuning; CRaFT; GRAIT | Cite as method lineage; our variant is context-grounded (sources provided) rather than parametric-knowledge-boundary |
| Unanswerable-question slice in training/eval data | SQuAD v2 (Rajpurkar et al. 2018) is itself the canonical unanswerable dataset; RAIT works use SelfAware, FalseQA, NEC | Data choice is standard |
| RL with verifiable rewards for cite/answer/refuse | Ground-GRPO (two-stage GRPO; outcome-based rewards for answer correctness, citation quality, refusal); Abstain-R1 (RLVR abstention + clarification) | Arm B = this family, swept; steelman framing |
| RL degrades refusal if unhandled (motivation) | "The Hallucination Tax of Reinforcement Finetuning" (SUM dataset; refusal rates collapse after standard RFT) | Motivation for why the arm comparison matters |
| Citation quality via NLI entailment (eval) | ALCE benchmark (citation recall/precision via TRUE NLI model); FRONT and successors follow it | Our cited-and-entailed fraction (P4) is in this lineage |
| Oracle-error caveat / dual oracle (A.2) | ALCE's own stated limitation: citation eval bounded by NLI-model accuracy | Motivates HHEM-primary + MNLI-audit split and oracle-error-rate reporting |
| Fabrication-vs-refusal at matched accuracy (§8.3) | Kalai et al., "Why Language Models Hallucinate" (2025; Nature comment 2026): binary accuracy metrics reward guessing over abstention; errors are worse than abstentions; calls for scoring abstention and penalizing confident error | THE framing citation; our plane is the systematic, swept version of their two-model SimpleQA contrast |
| Post-Kalai eval metrics distinguishing abstention from error | DCS (Distributional Correctness Score); I-CALM (confidence-aware abstention) | Secondary cites showing the eval conversation is active |
| Over-refusal as the failure mode of naive refusal training | CRaFT (explicitly targets over-refusal of earlier RAIT) | Motivates the matched-accuracy band in §8.3 |

---

## 3. Key papers (citation bank)

**Refusal-aware training (SFT family)**
- Zhang, H., et al. "R-Tuning: Instructing Large Language Models to Say
  'I Don't Know'." NAACL 2024. arXiv:2311.09677. Constructs refusal-aware
  data from the model's knowledge gaps; refusal generalizes as a meta-skill.
- Zhu, R., et al. "Utilize the Flow before Stepping into the Same River
  Twice: Certainty Represented Knowledge Flow for Refusal-Aware Instruction
  Tuning" (CRaFT). AAAI 2025. arXiv:2410.06913. [VERIFIED 2026-08-23] Targets over-refusal via
  certainty-aware data filtering.
- Zhu, R., et al. "GRAIT: Gradient-Driven Refusal-Aware Instruction Tuning
  for Effective Hallucination Mitigation." Findings of NAACL 2025.
  arXiv:2502.05911.
- "Know Your Limits: A Survey of Abstention in Large Language Models."
  TACL 2025. [verify authors] Survey covering SFT-based abstention; notes
  contested cross-domain generalization of abstention tuning.

**RL with verifiable grounding rewards (Arm B's family)**
- "Lessons from Training Grounded LLMs with Verifiable Rewards"
  (Ground-GRPO). arXiv:2506.15522. [verify authors] Two-stage GRPO;
  outcome-based verifiable rewards: answer correctness, citation quality,
  refusal; evaluated on ALCE (ASQA/QAMPARI/ELI5) with TrustScore.
  CLOSEST NEIGHBOR to the Phase 1 training setup.
- Liang, J., Zhai, S., Kang, D. "Abstain-R1: Calibrated Abstention and
  Post-Refusal Clarification via Verifiable RL." arXiv:2604.17073 (2026).
  RLVR reward jointly optimizing answers on answerables and explicit
  abstention (+ clarification) on unanswerables; 3B model.
- "The Hallucination Tax of Reinforcement Finetuning." arXiv:2505.13988.
  [verify authors] Standard RFT collapses refusal rates on unanswerable
  benchmarks (e.g., 0.30 → 0.08 on UMWP for Qwen2.5-7B-Instruct); fixed by
  mixing in synthetic unanswerable data.

**Citation/attribution evaluation (eval lineage)**
- Gao, T., et al. "Enabling Large Language Models to Generate Text with
  Citations" (ALCE). EMNLP 2023. arXiv:2305.14627. Citation recall/precision
  via the TRUE NLI model (Honovich et al. 2022); datasets ASQA, QAMPARI,
  ELI5; states its citation eval is limited by NLI-model accuracy.
- "Learning Fine-Grained Grounded Citations for Attributed Large Language
  Models" (FRONT). Findings of ACL 2024. arXiv:2408.04568. [VERIFIED 2026-08-23] Two-stage training for fine-grained
  citations; evaluates on ALCE.

**Framing (why fabrication-vs-refusal is the right plane)**
- Kalai, A. T., Nachum, O., Vempala, S., et al. "Why Language Models
  Hallucinate." arXiv:2509.04664 (2025). Hallucination as incentive problem:
  binary accuracy scoring rewards guessing over abstention; formal reduction
  to binary classification error.
- "Evaluating large language models for accuracy incentivizes
  hallucinations." Nature (2026), s41586-026-10549-w. [verify authors —
  same group] Proposes open-rubric evaluations with explicit error
  penalties.
- "Measuring Language Model Hallucinations Through Distributional
  Correctness" (DCS). arXiv:2510.04302. [verify authors]
- "I-CALM: Incentivizing Confidence-Aware Abstention for LLM Hallucination
  Mitigation." arXiv:2604.03904 (2026). [verify authors]

---

## 4. What remains novel (the contribution, now sharpened by citations)

1. **Hard vs. soft constraint.** All surveyed methods shape behavior with
   tradable reward terms. EALF's wallet (finite budget, termination cliff,
   dual-ascent ν) is categorically different machinery; §8.3's dominance
   test is designed to detect whether that difference is real.
2. **The swept-frontier comparison itself.** Published comparisons are
   single-coefficient (method vs. baseline). Sweeping the soft penalty to
   trace its full attainable frontier, then testing dominance, is (per this
   survey) not standard practice and directly answers the "you didn't tune
   the baseline hard enough" objection.
3. **Metabolic/homeostatic grounding rationale.** The published methods are
   engineering fixes; the paper's claim is about viability constraints as an
   alignment mechanism. The pilot operationalizes that claim in a field that
   has already validated every surrounding component.

## 5. ALCE roadmap (three tiers, recommendations ratified 2026-07-05)

The RL-grounding literature evaluates on ALCE (ASQA/QAMPARI/ELI5),
SelfAware, and Abstain-QA. The pre-registered pilot evaluates on a held-out
SQuAD v2 set (A.5) — deliberate: single-source gold contexts isolate the
cite-and-entail dynamic per §5.1.

- **Tier 1 — DONE (2026-07-05):** §11 limitations entry in the design doc
  naming ALCE as the deliberate future eval, so reviewers read the choice as
  design rather than omission.
- **Tier 2 — PLANNED (post-grid):** exploratory ALCE evaluation of the
  trained A / B-sweep / C merged checkpoints via the public ALCE harness
  (princeton-nlp/ALCE), clearly labeled NON-pre-registered. Eval-only cost
  (a few GPU-hours). Expectations set in advance: absolute numbers will be
  weak — ALCE baselines are 7B+ models and Pythia-410M with single-source
  SFT is off ALCE's multi-passage distribution — but the RELATIVE arm
  comparison (does C's frontier displacement survive out-of-distribution?)
  is the scientifically meaningful readout. Engineering prerequisite: a
  light citation-format mapping (`<c s="S1">` → ALCE's `[n]` brackets) or
  prompt-side adaptation; contained, post-hoc, outside the pre-registration.
- **Tier 3 — CONDITIONAL (positive pilot only):** ALCE-native as the primary
  eval of the scaling study (§8.4 1.4B run / §13 follow-up paper), with
  multi-source contexts and multi-passage citation training — the point at
  which direct comparability to Ground-GRPO-style published tables pays off
  in full. Not designed further until pilot results exist.
