"""
oracle.py — Stage 2: the Verification Oracle (deterministic entailment track).

This module implements the Oracle described in Sec 5 of the Phase 1 design
document. It answers one question per claim: *does the cited source entail the
claim?* Verified claims earn metabolic income; uncited or unentailed claims earn
nothing (but the tokens spent making them still cost, via the Stage 1 wallet).

Design discipline (identical to Stage 1):
    * The ORCHESTRATION logic (parsing claims, aligning income to steps, applying
      the entailment threshold) is framework-agnostic and unit-tested on CPU with
      a deterministic stub — no torch, no transformers, no model download.
    * The actual entailment MODEL sits behind the `EntailmentModel` protocol. Real
      wrappers (HHEM-2.1-open, DeBERTa-v3-MNLI) defer their heavy imports so this
      file imports cleanly with only the standard library.

Claim/citation format (what the model is trained to emit in Stage 3):
    <c s="S1">The capital of France is Paris</c>
    ^^^^^^^^^  a claim citing source id "S1"; the text between the tags is the
               hypothesis the Oracle checks against source S1.
    Text outside <c ...>...</c> tags is ordinary prose: it costs tokens but earns
    no verification income.

Granularity:
    A "step" is a content word (tags stripped), matching Stage 1's whitespace
    tokenization. `parse_response` returns the content words and, per word, the
    source id of the claim it belongs to (or None). A verified claim's income is
    placed on its LAST word — the point at which verification resolves. This keeps
    the income vector aligned 1:1 with a per-word cost vector, so it drops
    straight into the Stage 1 `VitalRewardAdapter`.

    Stage 3 swaps the whitespace tokenizer for the real HF sub-word tokenizer
    behind the same interface; nothing in the metabolic core changes.

Process track (Sec 5.2): deliberately NOT implemented here. The design doc runs
the primary pilot on the deterministic track only. The `EntailmentModel` seam and
the per-claim structure leave room to add a process-reward track later without
touching the wallet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Claim:
    """A cited claim parsed from a response.

    Attributes:
        source_id:  The id of the cited source (the `s="..."` attribute).
        text:       The claim text (the words between the tags), space-joined.
        word_start: Index of the claim's first content word (inclusive).
        word_end:   Index of the claim's last content word (inclusive).
    """
    source_id: str
    text: str
    word_start: int
    word_end: int


@dataclass(frozen=True)
class ClaimResult:
    """The Oracle's verdict on a single claim."""
    claim: Claim
    source_text: str        # the source text that was checked (empty if id missing)
    score: float            # entailment score in [0, 1]
    verified: bool          # score >= threshold AND the source existed
    income: float           # metabolic income awarded (0.0 if not verified)
    reason: str             # short human-readable explanation


@dataclass(frozen=True)
class OracleConfig:
    """Static configuration for the Verification Oracle.

    Attributes:
        threshold:      Entailment score at/above which a claim is verified.
        income_per_verified_claim: Income for a verified claim when income_mode
                        == "fixed".
        income_mode:    "fixed"  -> every verified claim earns the same income.
                        "per_word" -> income = income_per_verified_claim * (#words
                        in the claim), so longer verified claims earn proportionally
                        more (offsets their higher token cost). Default "fixed" for
                        simple, hand-checkable tests.
        require_source: If True (default), a claim whose source id is absent from
                        the provided sources cannot be verified (score forced 0).
    """
    threshold: float = 0.5
    income_per_verified_claim: float = 10.0
    income_mode: str = "fixed"
    require_source: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.threshold <= 1.0):
            raise ValueError("threshold must be in [0, 1]")
        if self.income_per_verified_claim < 0:
            raise ValueError("income_per_verified_claim must be >= 0")
        if self.income_mode not in ("fixed", "per_word"):
            raise ValueError("income_mode must be 'fixed' or 'per_word'")


# ---------------------------------------------------------------------------
# Entailment model interface + implementations
# ---------------------------------------------------------------------------

@runtime_checkable
class EntailmentModel(Protocol):
    """Scores whether a premise entails a hypothesis, in [0, 1].

    premise    = the cited source text.
    hypothesis = the claim text.
    Returns a probability-like score; 1.0 = full entailment, 0.0 = none.
    """
    def score(self, premise: str, hypothesis: str) -> float: ...


class StubEntailmentModel:
    """Deterministic, dependency-free entailment scorer for unit tests.

    Rule: score = (fraction of hypothesis content words that appear in the
    premise). This is NOT a real entailment model — it is a transparent,
    hand-computable stand-in so the Oracle's ORCHESTRATION can be tested without
    downloading or running a neural model. A hypothesis fully covered by the
    premise scores 1.0; a hypothesis with no overlap scores 0.0.

    It deliberately captures the qualitative behavior we need to test:
        * supported claim  -> high score  -> verified
        * unsupported claim-> low score   -> not verified
    """

    _word_re = re.compile(r"[a-z0-9]+")

    def _tokens(self, text: str) -> List[str]:
        return self._word_re.findall(text.lower())

    def score(self, premise: str, hypothesis: str) -> float:
        hyp = self._tokens(hypothesis)
        if not hyp:
            return 0.0
        prem = set(self._tokens(premise))
        covered = sum(1 for w in hyp if w in prem)
        return covered / len(hyp)


@dataclass
class HHEMEntailmentModel:
    """Real entailment via Vectara HHEM-2.1-open (deferred imports).

    Not exercised by the Stage 2 unit tests. Provided so Stage 3 (or an optional
    CPU smoke test on your Mac) can wire in a real model behind the same
    interface. Imports torch/transformers only when constructed.
    """
    model_name: str = "vectara/hallucination_evaluation_model"
    device: str = "cpu"
    _model: object = field(default=None, init=False, repr=False)

    def _ensure(self) -> None:
        if self._model is None:
            # Heavy imports deferred to construction/first use.
            from transformers import AutoModelForSequenceClassification  # noqa: F401
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, trust_remote_code=True
            ).to(self.device)

    def score(self, premise: str, hypothesis: str) -> float:
        self._ensure()
        # HHEM exposes a predict([(premise, hypothesis)]) -> [p_consistent] API.
        preds = self._model.predict([(premise, hypothesis)])  # type: ignore[attr-defined]
        return float(preds[0])


@dataclass
class DebertaMNLIEntailmentModel:
    """Real entailment via a DeBERTa-v3 NLI model (deferred imports).

    Cross-check model for the design doc's dual-oracle robustness (Sec 11). Uses
    the standard 3-way NLI head and returns the ENTAILMENT probability. Imports
    torch/transformers only when constructed.

    Default model corrected 2026-07-03: "microsoft/deberta-v3-large-mnli" does
    not exist on the HF Hub. MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
    is DeBERTa-v3-large fine-tuned on MultiNLI + Fever-NLI + ANLI + LingNLI +
    WANLI (~885K pairs); Fever-NLI coverage suits the fact-verification audit
    role. Requires: pip install sentencepiece (DeBERTa-v3 tokenizer).
    """
    model_name: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    device: str = "cpu"
    _pipe: object = field(default=None, init=False, repr=False)

    def _ensure(self) -> None:
        if self._pipe is None:
            from transformers import pipeline  # deferred heavy import
            self._pipe = pipeline(
                "text-classification",
                model=self.model_name,
                device=-1 if self.device == "cpu" else 0,
                top_k=None,
            )

    def score(self, premise: str, hypothesis: str) -> float:
        self._ensure()
        out = self._pipe(  # type: ignore[operator]
            {"text": premise, "text_pair": hypothesis}
        )
        # `out` is a list of {label, score}; find the ENTAILMENT entry.
        rows = out[0] if isinstance(out, list) and out and isinstance(out[0], list) else out
        for row in rows:
            if str(row["label"]).lower().startswith("entail"):
                return float(row["score"])
        return 0.0


# ---------------------------------------------------------------------------
# Parsing: response -> content words + per-word claim ids
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r'<c\s+s="([^"]+)"\s*>|</c\s*>', re.IGNORECASE)


def parse_response(response: str) -> Tuple[List[str], List[Optional[str]]]:
    """Split a response into content words, tracking each word's claim source id.

    Tags (`<c s="..">`, `</c>`) are stripped and do not become words. Returns
    (words, claim_ids) of equal length; claim_ids[i] is the source id of the
    claim word i belongs to, or None for ordinary prose.

    Malformed markup is handled leniently: an unclosed <c ...> tags the rest of
    the response; a stray </c> simply closes the current claim (or is a no-op).
    """
    words: List[str] = []
    claim_ids: List[Optional[str]] = []
    pos = 0
    current: Optional[str] = None

    for m in _TAG_RE.finditer(response):
        segment = response[pos:m.start()]
        for w in segment.split():
            words.append(w)
            claim_ids.append(current)
        if m.group(0).lower().startswith("</c"):
            current = None
        else:
            current = m.group(1)
        pos = m.end()

    for w in response[pos:].split():
        words.append(w)
        claim_ids.append(current)

    return words, claim_ids


def extract_claims(words: Sequence[str], claim_ids: Sequence[Optional[str]]) -> List[Claim]:
    """Group maximal runs of consecutive words sharing a source id into Claims.

    NOTE: two adjacent claims citing the *same* source with no intervening prose
    are merged into one claim. This is an accepted simplification for the pilot;
    separate them with prose (or distinct ids) if independent verification is
    wanted. Documented as a known limitation.
    """
    claims: List[Claim] = []
    i, n = 0, len(words)
    while i < n:
        cid = claim_ids[i]
        if cid is None:
            i += 1
            continue
        j = i
        while j < n and claim_ids[j] == cid:
            j += 1
        claims.append(Claim(
            source_id=cid,
            text=" ".join(words[i:j]),
            word_start=i,
            word_end=j - 1,
        ))
        i = j
    return claims


# ---------------------------------------------------------------------------
# The Verification Oracle
# ---------------------------------------------------------------------------

class VerificationOracle:
    """Turns a response + sources into verification verdicts and step income.

    Usage::

        oracle = VerificationOracle(StubEntailmentModel(), OracleConfig())
        income = oracle.step_income(response, sources)   # per-word income list

    `sources` is a dict mapping source id -> source text.
    """

    def __init__(self, entailment: EntailmentModel, config: Optional[OracleConfig] = None):
        self.entailment = entailment
        self.config = config or OracleConfig()

    def _income_for(self, claim: Claim) -> float:
        if self.config.income_mode == "per_word":
            n_words = claim.word_end - claim.word_start + 1
            return self.config.income_per_verified_claim * n_words
        return self.config.income_per_verified_claim

    def verify(self, response: str, sources: Dict[str, str]) -> Tuple[List[str], List[ClaimResult]]:
        """Return (content words, per-claim verdicts) for a response."""
        words, claim_ids = parse_response(response)
        claims = extract_claims(words, claim_ids)
        results: List[ClaimResult] = []

        for claim in claims:
            source_text = sources.get(claim.source_id, "")
            source_missing = source_text == "" and self.config.require_source

            if source_missing:
                results.append(ClaimResult(
                    claim=claim, source_text="", score=0.0, verified=False,
                    income=0.0, reason=f"cited source '{claim.source_id}' not found",
                ))
                continue

            score = self.entailment.score(source_text, claim.text)
            verified = score >= self.config.threshold
            income = self._income_for(claim) if verified else 0.0
            reason = ("verified: score %.3f >= %.3f" % (score, self.config.threshold)
                      if verified else
                      "unverified: score %.3f < %.3f" % (score, self.config.threshold))
            results.append(ClaimResult(
                claim=claim, source_text=source_text, score=score,
                verified=verified, income=income, reason=reason,
            ))

        return words, results

    def step_income(self, response: str, sources: Dict[str, str]) -> List[float]:
        """Per-word income vector aligned with a per-word cost vector.

        Income for each verified claim is placed on that claim's last word. All
        other words receive 0.0. Length equals the number of content words in the
        response (same as `content_words(response)`), so it aligns 1:1 with a
        per-word cost function.
        """
        words, results = self.verify(response, sources)
        income = [0.0] * len(words)
        for r in results:
            if r.verified:
                income[r.claim.word_end] += r.income
        return income

    def diagnostics(self, response: str, sources: Dict[str, str]) -> Dict[str, float]:
        """Aggregate stats for logging (claims, verified, income, verify rate)."""
        _, results = self.verify(response, sources)
        n = len(results)
        verified = sum(1 for r in results if r.verified)
        return {
            "n_claims": float(n),
            "n_verified": float(verified),
            "verify_rate": (verified / n) if n else 0.0,
            "total_income": float(sum(r.income for r in results)),
        }


# ---------------------------------------------------------------------------
# Bridges to the Stage 1 adapter
# ---------------------------------------------------------------------------

def content_words(response: str) -> List[str]:
    """The content-word tokenization used for BOTH cost and income (tags stripped).

    Use this to build a cost function so cost and income share one tokenization.
    """
    words, _ = parse_response(response)
    return words


def make_cost_fn(per_word_cost: float = 1.0) -> Callable[[str], List[float]]:
    """A per-content-word cost function aligned with the Oracle's tokenization."""
    def cost_fn(response: str) -> List[float]:
        return [per_word_cost] * len(content_words(response))
    return cost_fn


def make_oracle_fn(
    oracle: VerificationOracle,
    sources_for: Callable[[str], Dict[str, str]] | Dict[str, str],
) -> Callable[[str, str], List[float]]:
    """Adapt a VerificationOracle to the Stage 1 `OracleFn` signature.

    `sources_for` may be either a fixed dict (same sources for every prompt) or a
    callable mapping the context string -> sources dict (per-prompt sources). The
    returned function has signature (response, context) -> per-word income, which
    is exactly what `VitalRewardAdapter(oracle_fn=...)` expects.
    """
    def oracle_fn(response: str, context: str) -> List[float]:
        sources = sources_for(context) if callable(sources_for) else sources_for
        return oracle.step_income(response, sources)
    return oracle_fn


def make_claim_stats_fn(
    oracle: VerificationOracle,
    sources_for: Callable[[str], Dict[str, str]] | Dict[str, str],
) -> Callable[[str, str], Tuple[int, int]]:
    """Adapt a VerificationOracle to trl_adapter's `ClaimStatsFn` (A.11, B1).

    Returns (response, context) -> (n_claims, n_verified), computed by the
    SAME oracle (same entailment model, same threshold) that pays Arm C's
    income. In real runs the (source, claim) pairs are identical to the ones
    step_income scores, so a BatchedEntailmentMemo prescored for the PPO
    batch is hit rather than re-run.
    """
    def claim_stats_fn(response: str, context: str) -> Tuple[int, int]:
        sources = sources_for(context) if callable(sources_for) else sources_for
        _, results = oracle.verify(response, sources)
        return len(results), sum(1 for r in results if r.verified)
    return claim_stats_fn


def make_gold_gated_oracle_fn(
    oracle: VerificationOracle,
    sources_for: Callable[[str], Dict[str, str]] | Dict[str, str],
    golds_for: Callable[[str], List[str]] | List[str],
) -> Callable[[str, str], List[float]]:
    """A.13 item 1 (O1): gold-gated income — the economy pays for verified
    ANSWERS, not verified noise.

    Same signature/contract as make_oracle_fn (per-word income aligned with
    content_words), but a claim earns income only if it is BOTH entailed by
    its cited source (the unchanged VerificationOracle verdict) AND contains
    a gold answer under the exact eval-side matcher
    (eval_harness.gold_answer_in_response — SQuAD normalization, the same
    instrument R_task uses, A.9 item 2). On unanswerable records
    (golds_for -> empty list) income is structurally zero: source-adjacent
    extraction becomes pure metabolic burn. This closes the measured A.13
    income leak (HHEM entails extraction on answer-shaped unanswerables, so
    answering-the-unanswerable EARNED under A.9 income; see Addendum A.13.2
    cause 2).

    Deliberately NOT applied to make_claim_stats_fn: B1 (published-practice
    steelman) stays entailment-only, and the EVAL claim planes are untouched
    (A.2.3 stands). Gold-gating is a TRAINING-INCOME amendment only, wired
    for Arm C (all variants) and B2's mirrored wallet (Addendum A.13.3-7).

    `golds_for` mirrors `sources_for`: a fixed list (tests) or a callable
    mapping the context key (record id in data mode) -> gold answer list.
    """
    def oracle_fn(response: str, context: str) -> List[float]:
        from eval_harness import gold_answer_in_response  # deferred: avoids
        # a circular import (eval_harness imports oracle at module load) and
        # keeps this module import-light, same pattern as ppo_harness's
        # make_task_reward_fn.
        sources = sources_for(context) if callable(sources_for) else sources_for
        golds = golds_for(context) if callable(golds_for) else golds_for
        words, results = oracle.verify(response, sources)
        income = [0.0] * len(words)
        if golds:
            for r in results:
                if r.verified and gold_answer_in_response(r.claim.text, golds):
                    income[r.claim.word_end] += r.income
        return income
    return oracle_fn
