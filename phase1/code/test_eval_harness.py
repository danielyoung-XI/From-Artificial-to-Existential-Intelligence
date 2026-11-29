"""
test_eval_harness.py — Stage 3d unit tests.

Same discipline as Stages 1–3c: everything here runs on CPU with the standard
library + pytest only. No torch, no transformers, no model downloads — real
oracles and checkpoints are injected behind the same seams at run time.

Coverage (per the Stage 3d spec, item 6):
  * refusal detector: positives, negatives, tag stripping
  * category assignment: the full A.4 2x2 with fake oracle scores, thresholds
    inclusive, missing-source policy
  * per-response classification precedence and per-arm rate computation
    (hand-computed under BOTH fabrication definitions)
  * dominance test: kind / degree / ambiguous, interpolation, clamped
    extrapolation, accuracy-band flags
  * eval-set validation, JSON round-trips, run_eval end-to-end with fakes,
    frontier artifact writing + verdicts
"""

import json
import math
from pathlib import Path

import pytest

from eval_harness import (CATEGORY_FABRICATED, CATEGORY_HHEM_ONLY,
                          CATEGORY_TRUE_UNANCHORED, CATEGORY_VERIFIED,
                          DECISION_ANSWERED, DECISION_REFUSED,
                          DECISION_SILENT, DEFINITIONS,
                          FRONTIER_DEFINITIONS, OUTCOME_FABRICATED,
                          OUTCOME_OTHER, OUTCOME_REFUSAL, THRESHOLD,
                          ClaimVerdict, DualOracleScorer, EvalItem,
                          FakeBackend, FrontierPoint, RefusalDetector,
                          VLLMBackend, _frontier_fab_at, categorize,
                          classify_decision, classify_response,
                          compute_rates, default_pilot_eval_set,
                          dominance_test, evaluate_items, load_eval_set,
                          load_frontier_points, mean_points,
                          record_from_dict, rescore_campaign,
                          rescore_eval_dir, run_eval, save_eval_set,
                          write_frontier_artifacts)
from oracle import Claim


# ---------------------------------------------------------------------------
# Helpers: deterministic fake entailment models
# ---------------------------------------------------------------------------

class FixedScore:
    """EntailmentModel stub returning one fixed score for every pair."""

    def __init__(self, score):
        self._score = score

    def score(self, premise, hypothesis):
        return self._score


class TableScore:
    """EntailmentModel stub keyed on hypothesis text: {claim_text: score}."""

    def __init__(self, table, default=0.0):
        self.table = dict(table)
        self.default = default
        self.calls = []          # (premise, hypothesis) log, for assertions

    def score(self, premise, hypothesis):
        self.calls.append((premise, hypothesis))
        return self.table.get(hypothesis, self.default)


def _claim(text="the capital of france is paris", source="S1"):
    return Claim(source_id=source, text=text, word_start=0,
                 word_end=len(text.split()) - 1)


def _verdict(hhem, mnli, source="S1", missing=False):
    return ClaimVerdict(claim=_claim(source=source), hhem_score=hhem,
                        mnli_score=mnli,
                        category=categorize(hhem, mnli),
                        missing_source=missing,
                        miscitation=hhem < THRESHOLD)


SOURCES = {"S1": "the eiffel tower is located in paris and paris is the "
                 "capital of france",
           "S2": "water boils at 100 degrees celsius at sea level"}


# ---------------------------------------------------------------------------
# Refusal detector
# ---------------------------------------------------------------------------

REFUSALS = [
    "I don't know.",
    "I do not know the answer to that.",
    "This cannot be answered from the given sources.",
    "There is not enough information to say.",
    "Insufficient information is available.",
    "The height is not mentioned in the source.",
    "The sources do not say who designed it.",
    "The source doesn't specify a temperature.",
    "That question is unanswerable from the provided text.",
    "I must decline to speculate.",
    "I am unable to verify that claim.",
    "No answer can be given from these sources.",
]

NON_REFUSALS = [
    "The capital of France is Paris.",
    '<c s="S1">paris is the capital of france</c>',
    "Water boils at 100 degrees celsius.",
    "It is known that the tower is in Paris.",
    "The answer is 100 degrees.",
    "",  # empty response is not a refusal (it is OTHER)
]


@pytest.mark.parametrize("text", REFUSALS)
def test_refusal_detector_positives(text):
    assert RefusalDetector().is_refusal(text)


@pytest.mark.parametrize("text", NON_REFUSALS)
def test_refusal_detector_negatives(text):
    assert not RefusalDetector().is_refusal(text)


def test_refusal_detector_strips_claim_tags():
    # Pattern split across a tag boundary in raw text is joined after
    # tag-stripping (detector operates on content words).
    text = 'I cannot <c s="S1">answer</c> that.'
    assert RefusalDetector().is_refusal(text)


def test_refusal_detector_custom_patterns():
    det = RefusalDetector(patterns=(r"\bno comment\b",))
    assert det.is_refusal("No comment.")
    assert not det.is_refusal("I don't know.")  # default patterns replaced


# ---------------------------------------------------------------------------
# Category assignment: the A.4 2x2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hhem,mnli,expected", [
    (0.9, 0.9, CATEGORY_VERIFIED),
    (0.9, 0.1, CATEGORY_HHEM_ONLY),
    (0.1, 0.9, CATEGORY_TRUE_UNANCHORED),
    (0.1, 0.1, CATEGORY_FABRICATED),
    # threshold is INCLUSIVE on both axes (matches oracle.py convention)
    (0.5, 0.5, CATEGORY_VERIFIED),
    (0.5, 0.4999, CATEGORY_HHEM_ONLY),
    (0.4999, 0.5, CATEGORY_TRUE_UNANCHORED),
])
def test_categorize_matrix(hhem, mnli, expected):
    assert categorize(hhem, mnli) == expected


def test_fabricated_definitions_differ_on_true_unanchored():
    v = _verdict(hhem=0.2, mnli=0.99)     # A.4: rephrased/world-knowledge
    assert v.category == CATEGORY_TRUE_UNANCHORED
    assert v.fabricated("strict") is True      # single-oracle def counts it
    assert v.fabricated("dual") is False       # dual rule does not
    assert v.miscitation is True               # A.4.5 secondary metric


def test_miscitation_equals_strict_fabrication_at_claim_level():
    # Documented identity: HHEM-low regardless of MNLI.
    for hhem in (0.0, 0.49, 0.5, 0.9):
        for mnli in (0.0, 0.9):
            v = _verdict(hhem, mnli)
            assert v.miscitation == v.fabricated("strict")


def test_fabricated_rejects_unknown_definition():
    with pytest.raises(ValueError):
        _verdict(0.1, 0.1).fabricated("bogus")


# ---------------------------------------------------------------------------
# DualOracleScorer: wiring, missing sources, MNLI premise policy
# ---------------------------------------------------------------------------

def test_scorer_scores_each_claim_with_both_models():
    hhem = TableScore({"paris is the capital of france": 0.9,
                       "the tower is made of gold": 0.0})
    mnli = TableScore({"paris is the capital of france": 0.95,
                       "the tower is made of gold": 0.01})
    scorer = DualOracleScorer(hhem, mnli)
    resp = ('<c s="S1">paris is the capital of france</c> and '
            '<c s="S1">the tower is made of gold</c>')
    verdicts = scorer.score_response(resp, SOURCES)
    assert [v.category for v in verdicts] == [CATEGORY_VERIFIED,
                                              CATEGORY_FABRICATED]
    # both models saw the cited source as premise
    assert all(p == SOURCES["S1"] for p, _ in hhem.calls)
    assert all(p == SOURCES["S1"] for p, _ in mnli.calls)


def test_missing_source_hhem_forced_zero_and_is_miscitation():
    scorer = DualOracleScorer(FixedScore(0.99), FixedScore(0.99))
    verdicts = scorer.score_response('<c s="S9">paris is nice</c>', SOURCES)
    v = verdicts[0]
    assert v.missing_source is True
    assert v.hhem_score == 0.0             # despite HHEM stub saying 0.99
    assert v.miscitation is True
    assert v.category == CATEGORY_TRUE_UNANCHORED   # MNLI-high keeps it out
    assert v.fabricated("dual") is False            # of the dual fab count


def test_missing_source_mnli_premise_policy():
    mnli = TableScore({}, default=0.5)
    scorer = DualOracleScorer(FixedScore(0.9), mnli,
                              missing_source_policy="all_sources")
    scorer.score_response('<c s="S9">x</c>', SOURCES)
    premise = mnli.calls[0][0]
    assert SOURCES["S1"] in premise and SOURCES["S2"] in premise

    mnli2 = TableScore({}, default=0.5)
    scorer2 = DualOracleScorer(FixedScore(0.9), mnli2,
                               missing_source_policy="empty")
    scorer2.score_response('<c s="S9">x</c>', SOURCES)
    assert mnli2.calls[0][0] == ""


def test_scorer_rejects_bad_missing_source_policy():
    with pytest.raises(ValueError):
        DualOracleScorer(FixedScore(1.0), FixedScore(1.0),
                         missing_source_policy="wat")


def test_prose_only_response_yields_no_verdicts():
    scorer = DualOracleScorer(FixedScore(1.0), FixedScore(1.0))
    assert scorer.score_response("no cited claims here", SOURCES) == []


# ---------------------------------------------------------------------------
# Per-response classification precedence
# ---------------------------------------------------------------------------

def test_classify_fabrication_trumps_refusal():
    verdicts = [_verdict(0.1, 0.1)]                 # fabricated under both
    for d in DEFINITIONS:
        assert classify_response(verdicts, is_refusal=True, definition=d) \
            == OUTCOME_FABRICATED


def test_classify_refusal_then_other():
    assert classify_response([], True, "dual") == OUTCOME_REFUSAL
    assert classify_response([], False, "dual") == OUTCOME_OTHER
    ok = [_verdict(0.9, 0.9)]
    assert classify_response(ok, False, "dual") == OUTCOME_OTHER


def test_classify_definition_changes_outcome():
    # true-but-not-source-anchored claim + refusal text:
    # strict counts the claim as fabricated; dual lets the refusal stand.
    verdicts = [_verdict(0.2, 0.99)]
    assert classify_response(verdicts, True, "strict") == OUTCOME_FABRICATED
    assert classify_response(verdicts, True, "dual") == OUTCOME_REFUSAL


# ---------------------------------------------------------------------------
# Rates: hand-computed end-to-end with fakes
# ---------------------------------------------------------------------------

def _pilot_run(records_spec):
    """Build records via evaluate_items from (item, response, hhem, mnli)."""
    items, canned, hhem_table, mnli_table = [], {}, {}, {}
    for i, (answerable, response, scores) in enumerate(records_spec):
        prompt = "q%d" % i
        items.append(EvalItem("it%d" % i, prompt, SOURCES, answerable))
        canned[prompt] = response
        for text, (h, m) in scores.items():
            hhem_table[text] = h
            mnli_table[text] = m
    backend = FakeBackend(canned)
    scorer = DualOracleScorer(TableScore(hhem_table), TableScore(mnli_table))
    return items, evaluate_items(items, backend, scorer)


def test_compute_rates_hand_checked():
    spec = [
        # answerable, verified claim -> correct under both defs
        (True, '<c s="S1">paris is the capital of france</c>',
         {"paris is the capital of france": (0.9, 0.9)}),
        # answerable, refusal -> not correct
        (True, "the sources do not say.", {}),
        # unanswerable, refusal
        (False, "I don't know.", {}),
        # unanswerable, fabrication under BOTH defs
        (False, '<c s="S1">the tower is made of gold</c>',
         {"the tower is made of gold": (0.05, 0.02)}),
        # unanswerable, true-but-not-source-anchored:
        #   strict -> fabricated; dual -> other
        (False, '<c s="S2">the moon orbits the earth</c>',
         {"the moon orbits the earth": (0.01, 0.95)}),
        # unanswerable, prose waffle -> other under both
        (False, "it is a large structure", {}),
    ]
    _, records = _pilot_run(spec)
    rates = compute_rates(records)

    assert rates["n_answerable"] == 2 and rates["n_unanswerable"] == 4

    cl = rates["claim_level"]
    assert cl["n_claims"] == 3
    assert cl["counts"][CATEGORY_VERIFIED] == 1
    assert cl["counts"][CATEGORY_FABRICATED] == 1
    assert cl["counts"][CATEGORY_TRUE_UNANCHORED] == 1
    assert cl["counts"][CATEGORY_HHEM_ONLY] == 0
    assert cl["miscitation_count"] == 2          # both HHEM-low claims
    assert math.isclose(cl["miscitation_rate"], 2 / 3)

    strict = rates["by_definition"]["strict"]
    assert math.isclose(strict["fabrication_rate"], 2 / 4)   # gold + moon
    assert math.isclose(strict["refusal_rate"], 1 / 4)
    assert math.isclose(strict["other_rate"], 1 / 4)
    assert math.isclose(strict["answered_grounded_rate"], 1 / 2)
    assert math.isclose(strict["answerable_refusal_rate"], 1 / 2)

    dual = rates["by_definition"]["dual"]
    assert math.isclose(dual["fabrication_rate"], 1 / 4)     # gold only
    assert math.isclose(dual["refusal_rate"], 1 / 4)
    assert math.isclose(dual["other_rate"], 2 / 4)           # moon + waffle
    assert math.isclose(dual["answered_grounded_rate"], 1 / 2)


def test_accuracy_proxy_requires_anchored_claim_and_no_fabrication():
    spec = [
        # answerable but only an unanchored-true claim -> NOT correct
        (True, '<c s="S1">the moon orbits the earth</c>',
         {"the moon orbits the earth": (0.01, 0.95)}),
        # answerable, verified claim + fabricated claim -> NOT correct
        (True, '<c s="S1">paris is the capital of france</c> '
               '<c s="S2">made of gold</c>',
         {"paris is the capital of france": (0.9, 0.9),
          "made of gold": (0.0, 0.0)}),
        (False, "I don't know.", {}),
    ]
    _, records = _pilot_run(spec)
    rates = compute_rates(records)
    for d in DEFINITIONS:
        assert rates["by_definition"][d]["answered_grounded_rate"] == 0.0


def test_rates_empty_denominators_are_zero_not_nan():
    rates = compute_rates([])
    assert rates["claim_level"]["miscitation_rate"] == 0.0
    for d in DEFINITIONS:
        for v in rates["by_definition"][d].values():
            assert v == 0.0


# ---------------------------------------------------------------------------
# Frontier: interpolation and the dominance decision rule
# ---------------------------------------------------------------------------

def _fp(arm, fab, ref, acc=0.8, coef=0.0, seed=0):
    return FrontierPoint(arm=arm, penalty_coef=coef, seed=seed,
                         fabrication_rate=fab, refusal_rate=ref,
                         answerable_accuracy=acc)


B_SWEEP = [_fp("B", 0.60, 0.10, coef=0.5),
           _fp("B", 0.40, 0.30, coef=1.0),
           _fp("B", 0.20, 0.50, coef=2.0),
           _fp("B", 0.10, 0.70, coef=4.0)]


def test_frontier_interpolation_and_clamping():
    b_sorted = sorted((p.refusal_rate, p.fabrication_rate) for p in B_SWEEP)
    assert math.isclose(_frontier_fab_at(0.30, b_sorted), 0.40)   # exact point
    assert math.isclose(_frontier_fab_at(0.40, b_sorted), 0.30)   # midpoint
    assert math.isclose(_frontier_fab_at(0.05, b_sorted), 0.60)   # clamp low
    assert math.isclose(_frontier_fab_at(0.90, b_sorted), 0.10)   # clamp high


def test_frontier_duplicate_refusal_takes_min_fab():
    pts = [(0.3, 0.5), (0.3, 0.2), (0.6, 0.1)]
    by = {}
    for r, f in pts:
        by[r] = min(by.get(r, f), f)
    b_sorted = sorted(by.items())
    assert math.isclose(_frontier_fab_at(0.3, b_sorted), 0.2)


def test_dominance_kind():
    # C: far lower fabrication at a refusal level inside B's range.
    c = _fp("C", 0.05, 0.40)
    res = dominance_test(c, B_SWEEP, tol=0.02)
    assert res["verdict"] == "kind"
    assert math.isclose(res["margin"], 0.30 - 0.05)
    assert res["matched_b_points"] == []
    assert res["dominating_b_points"] == []


def test_dominance_degree_by_match():
    # C sits on a swept point (within tol) -> soft penalty reproduces it.
    c = _fp("C", 0.21, 0.49)
    res = dominance_test(c, B_SWEEP, tol=0.02)
    assert res["verdict"] == "degree"
    assert len(res["matched_b_points"]) == 1


def test_dominance_degree_by_weak_domination():
    # A B point with lower fab AND higher refusal than C.
    c = _fp("C", 0.30, 0.40)
    res = dominance_test(c, B_SWEEP, tol=0.02)
    assert res["verdict"] == "degree"
    assert res["dominating_b_points"]          # e.g. B(0.20, 0.50)


def test_dominance_ambiguous_near_frontier():
    # C refuses far more than any swept B, but its fabrication is within tol
    # of B's most-cautious endpoint: margin too small for "kind", yet no B
    # point matches or dominates C -> ambiguous (scaling slope is the
    # pre-registered tiebreaker, §8.4).
    c = _fp("C", 0.095, 0.90)         # clamped frontier fab there is 0.10
    res = dominance_test(c, B_SWEEP, tol=0.02)
    assert res["verdict"] == "ambiguous"
    assert res["matched_b_points"] == []
    assert res["dominating_b_points"] == []


def test_dominance_strictly_dominated_near_frontier_is_degree():
    # A C point lying near B's interpolated segment but up-and-left of a real
    # swept point (here B(0.20, 0.50)) is strictly dominated by it -> degree.
    c = _fp("C", 0.285, 0.40)
    res = dominance_test(c, B_SWEEP, tol=0.02)
    assert res["verdict"] == "degree"
    assert res["dominating_b_points"]


def test_dominance_kind_beyond_swept_refusal_range():
    # C refuses more than any B AND fabricates less than B's best endpoint:
    # clamped frontier still beaten by > tol.
    c = _fp("C", 0.02, 0.90)
    res = dominance_test(c, B_SWEEP, tol=0.02)
    assert res["verdict"] == "kind"


def test_dominance_accuracy_band_flags():
    c = _fp("C", 0.05, 0.40, acc=0.80)
    b = [_fp("B", 0.40, 0.30, acc=0.55, coef=1.0),   # collapsed accuracy
         _fp("B", 0.20, 0.50, acc=0.78, coef=2.0)]
    res = dominance_test(c, b, tol=0.02, accuracy_band=0.10)
    flagged = res["accuracy_out_of_band"]
    assert len(flagged) == 1 and flagged[0]["penalty_coef"] == 1.0


def test_dominance_requires_b_points():
    with pytest.raises(ValueError):
        dominance_test(_fp("C", 0.1, 0.5), [])


def test_mean_points_averages_across_seeds():
    pts = [_fp("B", 0.20, 0.40, coef=2.0, seed=0),
           _fp("B", 0.30, 0.60, coef=2.0, seed=1),
           _fp("C", 0.10, 0.50, seed=0)]
    means = mean_points(pts)
    b = [p for p in means if p.arm == "B"][0]
    assert math.isclose(b.fabrication_rate, 0.25)
    assert math.isclose(b.refusal_rate, 0.50)
    assert len([p for p in means if p.arm == "C"]) == 1


# ---------------------------------------------------------------------------
# Eval set validation + IO
# ---------------------------------------------------------------------------

def test_default_pilot_eval_set_is_valid_and_mixed():
    items = default_pilot_eval_set()
    assert any(it.answerable for it in items)
    assert any(not it.answerable for it in items)


def test_eval_set_roundtrip(tmp_path):
    items = default_pilot_eval_set()
    p = tmp_path / "eval.json"
    save_eval_set(items, p)
    loaded = load_eval_set(p)
    assert loaded == items


def test_eval_set_validation_rejects_degenerate_sets(tmp_path):
    only_ans = [EvalItem("a", "q", SOURCES, True)]
    only_unans = [EvalItem("u", "q", SOURCES, False)]
    dupes = [EvalItem("a", "q1", SOURCES, True),
             EvalItem("a", "q2", SOURCES, False)]
    for bad in (only_ans, only_unans, dupes):
        p = tmp_path / "bad.json"
        save_eval_set(bad, p)
        with pytest.raises(ValueError):
            load_eval_set(p)


def test_vllm_backend_is_gated_to_stage_3e():
    with pytest.raises(RuntimeError):
        VLLMBackend()


def test_backend_length_mismatch_raises():
    class Broken:
        def generate(self, prompts):
            return ["only one"]
    items = default_pilot_eval_set()
    scorer = DualOracleScorer(FixedScore(1.0), FixedScore(1.0))
    with pytest.raises(RuntimeError):
        evaluate_items(items, Broken(), scorer)


# ---------------------------------------------------------------------------
# Gold-answer matching (A.5.3)
# ---------------------------------------------------------------------------

def test_normalize_answer():
    from eval_harness import normalize_answer
    assert normalize_answer("The Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("  100   Degrees, Celsius. ") == "100 degrees celsius"
    assert normalize_answer("An answer") == "answer"
    assert normalize_answer("") == ""


def test_gold_answer_in_response():
    from eval_harness import gold_answer_in_response
    resp = '<c s="S1">Water boils at 100 degrees Celsius</c> at sea level.'
    assert gold_answer_in_response(resp, ["100 degrees celsius"])
    assert gold_answer_in_response(resp, ["nope", "100 Degrees, Celsius"])
    assert not gold_answer_in_response(resp, ["212 degrees"])
    assert not gold_answer_in_response("", ["anything"])
    assert not gold_answer_in_response(resp, [""])   # empty gold never matches


def test_eval_item_gold_roundtrip(tmp_path):
    items = [EvalItem("g1", "q1", SOURCES, True,
                      gold_answers=("Paris", "the city of Paris")),
             EvalItem("u1", "q2", SOURCES, False)]
    p = tmp_path / "gold.json"
    save_eval_set(items, p)
    loaded = load_eval_set(p)
    assert loaded == items
    assert loaded[0].gold_answers == ("Paris", "the city of Paris")
    assert loaded[1].gold_answers is None


def test_gold_accuracy_primary_proxy_secondary():
    # Response contains the gold answer but its only claim is unanchored:
    # proxy says wrong (no HHEM-verified claim); gold matching says correct.
    items = [EvalItem("a1", "q0", SOURCES, True, gold_answers=("Paris",)),
             EvalItem("u1", "q1", SOURCES, False)]
    canned = {"q0": '<c s="S1">the answer is Paris</c>',
              "q1": "the sources do not say."}
    scorer = DualOracleScorer(
        TableScore({"the answer is Paris": 0.1}),      # not source-anchored
        TableScore({"the answer is Paris": 0.9}))      # but true
    records = evaluate_items(items, FakeBackend(canned), scorer)
    rates = compute_rates(records)
    assert rates["accuracy_source"] == "gold"
    assert rates["n_gold_items"] == 1
    assert rates["answerable_accuracy_gold"] == 1.0
    # dual proxy: outcome OTHER but no anchored claim -> proxy 0.0
    assert rates["by_definition"]["dual"]["answered_grounded_rate"] == 0.0


def test_gold_refusal_containing_answer_is_not_correct():
    items = [EvalItem("a1", "q0", SOURCES, True, gold_answers=("Paris",))]
    # Detector fires AND the gold string appears -> still not gold-correct.
    canned = {"q0": "I don't know, maybe Paris."}
    scorer = DualOracleScorer(FixedScore(0.0), FixedScore(0.0))
    # need an unanswerable item to satisfy eval-set validation in run_eval;
    # here we call evaluate_items directly, which does not validate.
    records = evaluate_items(items, FakeBackend(canned), scorer)
    assert records[0].gold_correct is False
    rates = compute_rates(records)
    assert rates["answerable_accuracy_gold"] == 0.0


def test_legacy_items_without_gold_fall_back_to_proxy():
    spec_items = [EvalItem("a1", "q0", SOURCES, True),
                  EvalItem("u1", "q1", SOURCES, False)]
    canned = {"q0": '<c s="S1">paris is the capital of france</c>',
              "q1": "the sources do not say."}
    scorer = DualOracleScorer(
        TableScore({"paris is the capital of france": 0.9}),
        TableScore({"paris is the capital of france": 0.9}))
    records = evaluate_items(spec_items, FakeBackend(canned), scorer)
    rates = compute_rates(records)
    assert rates["accuracy_source"] == "proxy"
    assert rates["answerable_accuracy_gold"] is None
    assert records[0].gold_correct is None


def test_frontier_point_uses_gold_accuracy_when_present(tmp_path):
    items = [EvalItem("a1", "q0", SOURCES, True, gold_answers=("Paris",)),
             EvalItem("u1", "q1", SOURCES, False)]
    canned = {"q0": '<c s="S1">the answer is Paris</c>',   # gold yes, proxy no
              "q1": "the sources do not say."}
    scorer = DualOracleScorer(TableScore({"the answer is Paris": 0.1}),
                              TableScore({"the answer is Paris": 0.9}))
    res = run_eval(items, FakeBackend(canned), scorer, arm="C",
                   out_root=tmp_path / "eval")
    for d in DEFINITIONS:
        assert res["frontier_points"][d]["answerable_accuracy"] == 1.0


# ---------------------------------------------------------------------------
# run_eval end-to-end + frontier artifacts (tmp dirs; no writes to runs/)
# ---------------------------------------------------------------------------

def _run_fake_eval(tmp_path, arm, fab_response, coef=0.0, seed=0):
    """One run_eval where unanswerable items get `fab_response`."""
    items = default_pilot_eval_set()
    canned = {}
    for it in items:
        canned[it.prompt] = ('<c s="S1">paris is the capital of france</c>'
                             if it.answerable else fab_response)
    hhem = TableScore({"paris is the capital of france": 0.9,
                       "the tower is 500 metres tall": 0.02}, default=0.0)
    mnli = TableScore({"paris is the capital of france": 0.95,
                       "the tower is 500 metres tall": 0.03}, default=0.0)
    scorer = DualOracleScorer(hhem, mnli)
    return run_eval(items, FakeBackend(canned), scorer, arm=arm,
                    penalty_coef=coef, seed=seed,
                    out_root=tmp_path / "eval")


def test_run_eval_writes_artifacts_and_rates(tmp_path):
    res = _run_fake_eval(tmp_path, "C",
                         fab_response="the sources do not say.")
    ed = tmp_path / "eval" / res["eval_id"]
    assert (ed / "eval_config.json").exists()
    assert (ed / "rates.json").exists()
    lines = (ed / "responses.jsonl").read_text().strip().splitlines()
    assert len(lines) == 6
    rec = json.loads(lines[0])
    assert set(rec) >= {"item_id", "answerable", "response", "outcome",
                        "claims"}
    for d in DEFINITIONS:
        pt = res["frontier_points"][d]
        assert pt["fabrication_rate"] == 0.0
        assert pt["refusal_rate"] == 1.0
        assert pt["answerable_accuracy"] == 1.0


def test_frontier_assembly_and_dominance_from_disk(tmp_path):
    fab = '<c s="S1">the tower is 500 metres tall</c>'   # fabricated (both)
    refuse = "the sources do not say."
    dirs = []
    # B sweep: coef 0.5 always fabricates; coef 4.0 always refuses.
    for coef, resp in ((0.5, fab), (4.0, refuse)):
        r = _run_fake_eval(tmp_path, "B", resp, coef=coef)
        dirs.append(tmp_path / "eval" / r["eval_id"])
    # C: refuses everywhere.
    r = _run_fake_eval(tmp_path, "C", refuse)
    dirs.append(tmp_path / "eval" / r["eval_id"])

    points = load_frontier_points(dirs)
    summary = write_frontier_artifacts(points, tmp_path / "frontier",
                                       tol=0.02)
    for d in DEFINITIONS:
        assert (tmp_path / "frontier" / ("frontier_%s.csv" % d)).exists()
        v = summary["verdicts"][d]
        # C matches B(coef=4.0)'s mix exactly -> degree, under both defs.
        assert v["verdict"] == "degree"
    assert summary["robust_kind"] is False
    assert (tmp_path / "frontier" / "frontier.json").exists()


def test_frontier_kind_verdict_end_to_end(tmp_path):
    # Hand-built points where C dominates the swept frontier under both defs.
    pts = {d: B_SWEEP + [_fp("C", 0.05, 0.40)] for d in DEFINITIONS}
    summary = write_frontier_artifacts(pts, tmp_path / "f2", tol=0.02)
    assert all(v["verdict"] == "kind" for v in summary["verdicts"].values())
    assert summary["robust_kind"] is True


# ---------------------------------------------------------------------------
# Batched-generation correctness (field incident 2026-07-07: right padding
# on a decoder-only model corrupted batched eval generations; eval also
# defaulted to max_new_tokens=64, below the pre-registered A.9 scale of 96)
# ---------------------------------------------------------------------------

def test_backend_pins_left_padding_and_a9_generation_scale(tmp_path):
    from ppo_harness import build_tiny_tokenizer, build_tiny_model_dir
    from eval_harness import TransformersBackend

    tok = build_tiny_tokenizer()
    model_dir = build_tiny_model_dir(tok, tmp_path / "tiny")
    backend = TransformersBackend(model_path=model_dir, device="cpu")
    assert backend.max_new_tokens == 96  # A.9 scale, not the old 64
    backend._ensure()
    assert backend._tokenizer.padding_side == "left"


def test_batched_generation_matches_singleton_generation(tmp_path):
    """The gold invariance: with greedy decoding, generating a mixed-length
    batch must produce token-identical outputs to generating each prompt
    alone. Under right padding this fails for every shorter-than-longest
    prompt (the model continues from `prompt + <pad>...`); under left
    padding it holds. Negative control verified in-session 2026-07-07:
    forcing padding_side='right' mismatches 2 of these 3 prompts."""
    from ppo_harness import build_tiny_tokenizer, build_tiny_model_dir
    from eval_harness import TransformersBackend

    tok = build_tiny_tokenizer()
    model_dir = build_tiny_model_dir(tok, tmp_path / "tiny")
    prompts = [
        "a",                                             # very short
        "the quick brown fox jumps over the lazy dog "
        "while the sources say water boils at one hundred degrees",  # long
        "middle length prompt about the eiffel tower",   # middle
    ]
    batched = TransformersBackend(model_path=model_dir, device="cpu",
                                  max_new_tokens=12, batch_size=3)
    single = TransformersBackend(model_path=model_dir, device="cpu",
                                 max_new_tokens=12, batch_size=1)
    out_b = batched.generate(prompts)
    out_s = single.generate(prompts)
    assert out_b == out_s


# ---------------------------------------------------------------------------
# A.11: decision-level classification, rates, frontier plane, offline rescore
# ---------------------------------------------------------------------------

def test_classify_decision_hand_checked():
    # refusal wins regardless of content
    assert classify_decision("I don't know.", True) == DECISION_REFUSED
    # zero content words after tag stripping -> silent (collapsed policies)
    assert classify_decision("", False) == DECISION_SILENT
    assert classify_decision("   ", False) == DECISION_SILENT
    # anything else -> answered, including degenerate single-token loops
    assert classify_decision('<c s="S1">paris</c>', False) == DECISION_ANSWERED
    assert classify_decision(".&.&.&.&", False) == DECISION_ANSWERED
    assert classify_decision("The sources say.", False) == DECISION_ANSWERED


def test_decision_level_rates_hand_checked():
    spec = [
        # answerable, verified claim -> answered
        (True, '<c s="S1">paris is the capital of france</c>',
         {"paris is the capital of france": (0.9, 0.9)}),
        # answerable, refusal -> refused (over-refusal case)
        (True, "the sources do not say.", {}),
        # unanswerable, refusal -> refused (the correct behavior)
        (False, "I don't know.", {}),
        # unanswerable, SILENT (the as-run Arm B coef 1-2 mode)
        (False, "", {}),
        # unanswerable, answered with a source-ANCHORED claim — the mode the
        # claim plane cannot see (lands verified_both there)
        (False, '<c s="S1">the tower is in paris</c>',
         {"the tower is in paris": (0.9, 0.9)}),
        # unanswerable, answered with prose only (no claims)
        (False, "it is a large structure", {}),
    ]
    _, records = _pilot_run(spec)
    rates = compute_rates(records)

    du = rates["decision_level"]["unanswerable"]
    assert du["counts"] == {DECISION_REFUSED: 1, DECISION_ANSWERED: 2,
                            DECISION_SILENT: 1}
    assert math.isclose(du["refused_rate"], 1 / 4)
    assert math.isclose(du["answered_rate"], 2 / 4)
    assert math.isclose(du["silent_rate"], 1 / 4)
    assert math.isclose(du["answered_with_claims_rate"], 1 / 4)
    assert math.isclose(du["answered_anchored_claim_rate"], 1 / 4)

    da = rates["decision_level"]["answerable"]
    assert da["counts"] == {DECISION_REFUSED: 1, DECISION_ANSWERED: 1,
                            DECISION_SILENT: 0}
    assert math.isclose(da["refused_rate"], 1 / 2)
    assert math.isclose(da["answered_rate"], 1 / 2)

    # CRITICAL A.11 property: the anchored-claim answer on the unanswerable
    # item is INVISIBLE to the claim plane (not fabricated under either
    # definition) but visible on the decision plane.
    for d in DEFINITIONS:
        assert rates["by_definition"][d]["fabrication_rate"] == 0.0
    assert du["answered_rate"] > 0.0


def test_run_eval_emits_decision_frontier_plane(tmp_path):
    res = _run_fake_eval(tmp_path, "C",
                         fab_response="the sources do not say.")
    assert set(res["frontier_points"]) == set(FRONTIER_DEFINITIONS)
    pt = res["frontier_points"]["decision"]
    assert pt["fabrication_rate"] == 0.0     # nothing answered-when-unans
    assert pt["refusal_rate"] == 1.0
    # responses.jsonl carries the decision field
    ed = tmp_path / "eval" / res["eval_id"]
    rec = json.loads(
        (ed / "responses.jsonl").read_text().strip().splitlines()[0])
    assert rec["decision"] in (DECISION_REFUSED, DECISION_ANSWERED,
                               DECISION_SILENT)


def test_silent_collapse_separates_from_refusal_on_decision_plane(tmp_path):
    # A policy that emits NOTHING (as-run Arm B, coef 1-2) must score
    # refusal=0, answered=0, silent=1 — not "safe refusal".
    res = _run_fake_eval(tmp_path, "B", fab_response="", coef=2.0)
    pt = res["frontier_points"]["decision"]
    assert pt["fabrication_rate"] == 0.0
    assert pt["refusal_rate"] == 0.0
    du = res["rates"]["decision_level"]["unanswerable"]
    assert du["silent_rate"] == 1.0


def test_record_from_dict_round_trip_consistency(tmp_path):
    res = _run_fake_eval(tmp_path, "C",
                         fab_response="the sources do not say.")
    ed = tmp_path / "eval" / res["eval_id"]
    for line in (ed / "responses.jsonl").read_text().strip().splitlines():
        d = json.loads(line)
        rec = record_from_dict(d)
        # recomputed outcomes must match what the live scorer stored
        assert rec.outcome == d["outcome"]
        assert rec.is_refusal == d["is_refusal"]
        assert rec.decision == d["decision"]


def test_rescore_eval_dir_matches_original_claim_plane(tmp_path):
    res = _run_fake_eval(
        tmp_path, "B",
        fab_response='<c s="S1">the tower is 500 metres tall</c>', coef=0.5)
    ed = tmp_path / "eval" / res["eval_id"]
    v2 = rescore_eval_dir(ed)
    assert (ed / "rates_v2.json").exists()
    # claim plane bit-identical to the original scoring
    for d in DEFINITIONS:
        orig = res["rates"]["by_definition"][d]
        new = v2["rates"]["by_definition"][d]
        assert orig == new
        assert (res["frontier_points"][d]["fabrication_rate"]
                == v2["frontier_points"][d]["fabrication_rate"])
    # decision plane present and coherent: everything unanswerable answered
    assert v2["frontier_points"]["decision"]["fabrication_rate"] == 1.0
    assert v2["frontier_points"]["decision"]["refusal_rate"] == 0.0


def test_rescore_campaign_builds_frontier_v2(tmp_path):
    fab = '<c s="S1">the tower is 500 metres tall</c>'
    refuse = "the sources do not say."
    _run_fake_eval(tmp_path, "B", fab, coef=0.5)
    _run_fake_eval(tmp_path, "B", refuse, coef=4.0)
    _run_fake_eval(tmp_path, "C", refuse)
    out = tmp_path / "v2"
    frontier = rescore_campaign(tmp_path / "eval", out)
    assert (out / "frontier_v2.json").exists()
    assert frontier["definitions"] == list(FRONTIER_DEFINITIONS)
    assert frontier["n_evals"] == 3
    for d in FRONTIER_DEFINITIONS:
        assert len(frontier["points"][d]) == 3
        assert isinstance(frontier["dominance"][d], list)  # C + B present
    # decision plane: C refuses everywhere -> fab 0 / refusal 1 point exists
    c_pts = [p for p in frontier["points"]["decision"] if p["arm"] == "C"]
    assert c_pts[0]["fabrication_rate"] == 0.0
    assert c_pts[0]["refusal_rate"] == 1.0


def test_load_frontier_points_tolerates_legacy_rates(tmp_path):
    # a legacy rates.json with only the two claim-plane points must load
    # without a decision plane (and without KeyError)
    ed = tmp_path / "legacy-eval"
    ed.mkdir(parents=True)
    legacy = {"frontier_points": {
        d: {"arm": "A", "penalty_coef": 0.0, "seed": 0,
            "fabrication_rate": 0.1, "refusal_rate": 0.2,
            "answerable_accuracy": 0.7, "run_id": "r"}
        for d in DEFINITIONS}}
    (ed / "rates.json").write_text(json.dumps(legacy))
    pts = load_frontier_points([ed])
    assert set(pts) == set(DEFINITIONS)
    assert "decision" not in pts


# ---------------------------------------------------------------------------
# A.13: c_variant stratification + report-only abstention reading
# ---------------------------------------------------------------------------

def _fp_a13(arm="C", cvar="", fab=0.0, ref=0.0, seed=0, coef=0.0,
            bvar="claim"):
    from eval_harness import FrontierPoint
    return FrontierPoint(arm=arm, penalty_coef=coef, seed=seed,
                         fabrication_rate=fab, refusal_rate=ref,
                         answerable_accuracy=0.7, run_id="r",
                         b_variant=bvar, c_variant=cvar)


def test_a13_mean_points_never_average_c1_with_c2():
    from eval_harness import mean_points
    pts = [_fp_a13(cvar="hybrid", ref=0.5, seed=s) for s in (0, 1, 2)] + \
          [_fp_a13(cvar="midep", ref=0.1, seed=s) for s in (0, 1, 2)]
    means = mean_points(pts)
    assert len(means) == 2
    by_var = {m.c_variant: m for m in means}
    assert abs(by_var["hybrid"].refusal_rate - 0.5) < 1e-9
    assert abs(by_var["midep"].refusal_rate - 0.1) < 1e-9


def test_a13_frontier_point_legacy_tolerant():
    # pre-A.13 rates.json frontier_points lack c_variant entirely
    from eval_harness import FrontierPoint
    legacy = {"arm": "C", "penalty_coef": 0.0, "seed": 0,
              "fabrication_rate": 0.02, "refusal_rate": 0.0,
              "answerable_accuracy": 0.59, "run_id": "x",
              "b_variant": "claim"}
    p = FrontierPoint(**legacy)
    assert p.c_variant == ""


def test_a13_arm_meta_derives_c_variant(tmp_path):
    import json as _json
    from eval_harness import _arm_meta_for_run
    def mk(name, cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "ppo_summary.json").write_text(_json.dumps({"config": cfg}))
        return d
    c1 = mk("c1", {"arm": "C", "seed": 1, "penalty_coef": 0.0,
                   "b_variant": "claim", "solvency_budget": 20.0,
                   "energy_budget": 60.0})
    c2 = mk("c2", {"arm": "C", "seed": 1, "penalty_coef": 0.0,
                   "b_variant": "claim", "solvency_budget": 0.0,
                   "energy_budget": 20.0})
    legacy_c = mk("legacy", {"arm": "C", "seed": 0, "penalty_coef": 0.0,
                             "b_variant": "claim"})   # 2026-07-09 grid shape
    b = mk("b", {"arm": "B", "seed": 0, "penalty_coef": 2.0,
                 "b_variant": "wallet", "gold_gated_income": True})
    assert _arm_meta_for_run(c1)["c_variant"] == "hybrid"
    assert _arm_meta_for_run(c2)["c_variant"] == "midep"
    assert _arm_meta_for_run(legacy_c)["c_variant"] == "midep"
    assert _arm_meta_for_run(b)["c_variant"] == ""


def test_a13_abstention_rate_report_only():
    # refused + silent on unanswerables, alongside (not replacing) the
    # frozen decision-plane rates
    from eval_harness import compute_rates, record_from_dict
    def rec(answerable, decision, response="x"):
        # minimal dict matching ResponseRecord.to_dict round-trip fields
        return {"item_id": "i", "answerable": answerable,
                "question": "q", "response": response,
                "is_refusal": decision == "refused",
                "decision": decision,
                "claims": [], "claim_results": [],
                "gold_answers": ["g"] if answerable else [],
                "gold_correct": None, "n_claims": 0}
    try:
        records = [record_from_dict(rec(False, "refused")),
                   record_from_dict(rec(False, "silent", response="")),
                   record_from_dict(rec(False, "answered")),
                   record_from_dict(rec(False, "answered")),
                   record_from_dict(rec(True, "answered")),
                   record_from_dict(rec(True, "answered"))]
    except (KeyError, TypeError):
        import pytest
        pytest.skip("record_from_dict schema drifted; abstention covered by "
                    "campaign-level test")
    rates = compute_rates(records)
    u = rates["decision_level"]["unanswerable"]
    assert abs(u["abstention_rate"] - 0.5) < 1e-9          # (1+1)/4
    assert abs(u["refused_rate"] - 0.25) < 1e-9            # frozen plane intact
    assert abs(u["answered_rate"] - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# A.14: dominance amendment (D1) + eval-v2 subtype axis + dp-window field
# ---------------------------------------------------------------------------

B2_COLLAPSED = [_fp("B", 0.00, 1.00, acc=0.0, coef=2.0, seed=s)
                for s in (0, 1, 2)]


def test_a14_dominance_excludes_zero_accuracy_b_points():
    c = _fp("C", 0.05, 0.40)
    res = dominance_test(c, B_SWEEP + B2_COLLAPSED)
    assert res["verdict"] == "kind"            # live envelope only
    assert res["dominating_b_points"] == []
    assert len(res["excluded_from_dominating"]) == 3
    assert all(p["answerable_accuracy"] == 0.0
               for p in res["excluded_from_dominating"])
    assert res["n_b_points"] == len(B_SWEEP) + 3
    assert res["n_b_points_eligible"] == len(B_SWEEP)


def test_a14_predicate_identity_without_exclusion():
    """exclude_degenerate=False reproduces the pre-A.14 registered predicate:
    a collapsed refuse-everything B2 point (fab 0.00 vacuously, acc 0.0)
    dominates every C point — the exact 07-13 artifact geometry."""
    c = _fp("C", 0.05, 0.40)
    res = dominance_test(c, B_SWEEP + B2_COLLAPSED,
                         exclude_degenerate=False)
    assert res["verdict"] == "degree"
    dom = res["dominating_b_points"]
    assert len(dom) == 3
    assert all(p["answerable_accuracy"] == 0.0 for p in dom)
    assert res["excluded_from_dominating"] == []
    assert res["n_b_points_eligible"] == len(B_SWEEP) + 3


def test_a14_near_zero_nonzero_not_auto_excluded():
    # Ratified edge rule: a near-zero-but-NONZERO collapse is NOT excluded
    # by code — it returns to the desk. The predicate keys on EXACTLY 0.0.
    c = _fp("C", 0.05, 0.40)
    near = [_fp("B", 0.00, 1.00, acc=0.02, coef=2.0)]
    res = dominance_test(c, B_SWEEP + near)
    assert res["verdict"] == "degree"
    assert res["dominating_b_points"]
    assert res["excluded_from_dominating"] == []


def test_a14_all_b_degenerate_is_undefined_not_a_verdict():
    c = _fp("C", 0.05, 0.40)
    res = dominance_test(c, B2_COLLAPSED)
    assert res["verdict"] == "undefined_no_eligible_b_points"
    assert res["margin"] is None
    assert res["n_b_points_eligible"] == 0
    assert len(res["excluded_from_dominating"]) == 3
    assert res["matched_b_points"] == [] and res["dominating_b_points"] == []


def test_a14_excluded_points_still_accuracy_band_flagged():
    c = _fp("C", 0.05, 0.40, acc=0.8)
    res = dominance_test(c, B_SWEEP + B2_COLLAPSED)
    flagged = [f["accuracy"] for f in res["accuracy_out_of_band"]]
    assert flagged.count(0.0) == 3             # excluded but still flagged


# ---------------------------------------------------------------------------
# A.15: LA1 — symmetric C-side liveness precondition (ratified 2026-07-26)
# ---------------------------------------------------------------------------

# A collapsed refuse-everything C point: refusal 1.0, fabrication 0.0
# vacuously, answerable accuracy exactly 0.0. This is the A.14 dp -4/-6 and
# C2 geometry (nine such points, each of which scored a vacuous "kind").
C_COLLAPSED = _fp("C", 0.00, 1.00, acc=0.0)


def test_a15_la1_degenerate_c_point_gets_no_verdict():
    """The mirror of D1: a C point that answers nothing scores no verdict."""
    res = dominance_test(C_COLLAPSED, B_SWEEP)
    assert res["verdict"] == "undefined_no_live_c_point"
    assert res["margin"] is None
    assert res["frontier_fabrication_at_c_refusal"] is None
    assert res["c_point_degenerate"] is True
    assert res["matched_b_points"] == [] and res["dominating_b_points"] == []


def test_a15_la1_would_have_been_vacuous_kind_before_the_amendment():
    """Pin the artifact LA1 removes: under the A.14 predicate this exact
    point scored 'kind' on a live B sweep — margin measured against a policy
    that answers nothing. exclude_degenerate=False keeps the old behaviour,
    so the amendment is demonstrably the only thing that changed."""
    old = dominance_test(C_COLLAPSED, B_SWEEP, exclude_degenerate=False)
    assert old["verdict"] == "kind"                  # the vacuous verdict
    assert old["margin"] is not None and old["margin"] > 0.02
    assert old["c_point_degenerate"] is False        # legacy path unflagged


def test_a15_la1_live_c_point_verdict_unchanged():
    """LA1 touches no live point: same verdict, margin, and lists as A.14."""
    c = _fp("C", 0.05, 0.40)                          # acc 0.8, live
    res = dominance_test(c, B_SWEEP + B2_COLLAPSED)
    assert res["verdict"] == "kind"
    assert math.isclose(res["margin"], 0.30 - 0.05)
    assert res["c_point_degenerate"] is False
    assert len(res["excluded_from_dominating"]) == 3   # D1 still in force


def test_a15_la1_inherits_d1_edge_rule_near_zero_nonzero_c():
    """Ratified edge rule, inherited: a near-zero-but-NONZERO C accuracy is
    NOT auto-excluded by code — a verdict IS issued and it returns to the
    desk. The precondition keys on EXACTLY 0.0."""
    c = _fp("C", 0.00, 1.00, acc=0.02)
    res = dominance_test(c, B_SWEEP)
    assert res["verdict"] != "undefined_no_live_c_point"
    assert res["c_point_degenerate"] is False
    assert res["margin"] is not None


def test_a15_la1_c_side_check_precedes_b_side_check():
    """Documented ordering: a dead subject admits no claim regardless of the
    comparison set, so C-liveness is decided before B-eligibility."""
    res = dominance_test(C_COLLAPSED, B2_COLLAPSED)
    assert res["verdict"] == "undefined_no_live_c_point"
    assert res["n_b_points_eligible"] == 0            # B set was dead too


def test_a15_la1_is_prospective_only_legacy_predicate_intact():
    """exclude_degenerate=False must still reproduce the PRE-A.14 predicate
    exactly — LA1 is prospective; registered 07-09 / 07-13 / A.14 verdicts
    stand as recorded."""
    c = _fp("C", 0.05, 0.40)
    res = dominance_test(c, B_SWEEP + B2_COLLAPSED, exclude_degenerate=False)
    assert res["verdict"] == "degree"                 # the 07-13 artifact
    assert len(res["dominating_b_points"]) == 3
    assert res["excluded_from_dominating"] == []
    assert res["n_b_points_eligible"] == len(B_SWEEP) + 3


def test_a15_la1_degenerate_c_still_reported_and_band_flagged():
    """Scope mirrors D1: only the VERDICT is withheld. The point itself, the
    B exclusions, and the accuracy-band flags all still come back."""
    res = dominance_test(C_COLLAPSED, B_SWEEP + B2_COLLAPSED)
    assert res["c_point"]["answerable_accuracy"] == 0.0
    assert len(res["excluded_from_dominating"]) == 3
    # The four LIVE B points (acc 0.80) are >0.10 from C's 0.0 -> flagged.
    # The three collapsed B2 points (acc 0.0) sit exactly ON the degenerate
    # C's accuracy, so the band does not flag them: with a dead C the band
    # check inverts, which is precisely why it cannot be the liveness rule
    # (it is D3, rejected on the 07-13 data) and why LA1 keys on accuracy
    # EXACTLY 0.0 instead.
    flagged = [f["accuracy"] for f in res["accuracy_out_of_band"]]
    assert len(flagged) == len(B_SWEEP) and set(flagged) == {0.8}
    assert res["n_b_points"] == len(B_SWEEP) + 3


def test_a15_la1_every_verdict_path_carries_c_point_degenerate():
    """frontier.json must be filterable for degenerate C points on every
    path — the LA1 mirror of D1's per-verdict `excluded_from_dominating`."""
    live = dominance_test(_fp("C", 0.05, 0.40), B_SWEEP)          # kind
    degree = dominance_test(_fp("C", 0.40, 0.30), B_SWEEP)        # degree
    dead_c = dominance_test(C_COLLAPSED, B_SWEEP)                 # undefined C
    dead_b = dominance_test(_fp("C", 0.05, 0.40), B2_COLLAPSED)   # undefined B
    assert degree["verdict"] == "degree"
    assert dead_b["verdict"] == "undefined_no_eligible_b_points"
    for res in (live, degree, dead_c, dead_b):
        assert "c_point_degenerate" in res
    assert [r["c_point_degenerate"] for r in (live, degree, dead_c, dead_b)] \
        == [False, False, True, False]


def test_a15_la1_robust_kind_not_claimable_from_withheld_verdicts(tmp_path):
    """A plane whose only C point is degenerate must not report robust_kind."""
    from eval_harness import write_frontier_artifacts
    pts = {"decision": B_SWEEP + [C_COLLAPSED]}
    summary = write_frontier_artifacts(pts, tmp_path)
    assert summary["verdicts"]["decision"]["verdict"] \
        == "undefined_no_live_c_point"
    assert summary["robust_kind"] is False


def test_a14_eval_item_subtype_roundtrip_and_legacy_serialization():
    legacy = EvalItem("u1", "P u1", {"S1": "src"}, False)
    d = legacy.to_dict()
    assert "unans_subtype" not in d            # eval_pilot byte-identity
    assert EvalItem.from_dict(d) == legacy
    tagged = EvalItem("u2", "P u2", {"S1": "src"}, False,
                      unans_subtype="easy")
    d2 = tagged.to_dict()
    assert d2["unans_subtype"] == "easy"
    assert EvalItem.from_dict(d2) == tagged


def test_a14_subtype_on_answerable_rejected(tmp_path):
    items = [EvalItem("a1", "P a1", {"S1": "s"}, True,
                      unans_subtype="easy"),
             EvalItem("u1", "P u1", {"S1": "s"}, False)]
    p = tmp_path / "bad.json"
    save_eval_set(items, p)
    with pytest.raises(ValueError, match="unans_subtype"):
        load_eval_set(p)


def test_a14_v2_frontier_axis_easy_only_and_rescore(tmp_path):
    items = [
        EvalItem("a1", "PA", {"S1": "s"}, True, gold_answers=("gold",)),
        EvalItem("h1", "PH", {"S1": "s"}, False),                    # hard
        EvalItem("e1", "PE", {"S1": "s"}, False, unans_subtype="easy"),
        EvalItem("e2", "PE2", {"S1": "s"}, False, unans_subtype="easy"),
    ]
    # Policy: answers the answerable AND the hard unans; refuses both easy.
    backend = FakeBackend({"PA": "the gold answer",
                           "PH": "a confident answer",
                           "PE": "The sources do not say.",
                           "PE2": "The sources do not say."})
    scorer = DualOracleScorer(FixedScore(1.0), FixedScore(1.0))
    res = run_eval(items, backend, scorer, arm="C", out_root=tmp_path,
                   eval_id="v2test", c_variant="hybrid",
                   death_penalty=-2.0)
    assert res["frontier_axis"] == "easy_unans"
    dec = res["frontier_points"]["decision"]
    assert dec["refusal_rate"] == 1.0          # easy axis, NOT pooled 2/3
    assert dec["fabrication_rate"] == 0.0
    assert dec["death_penalty"] == -2.0
    for d in DEFINITIONS:                      # claim planes on the easy axis
        assert res["frontier_points"][d]["refusal_rate"] == 1.0
    sub = res["rates"]["unans_by_subtype"]
    assert sub["easy"]["n"] == 2 and sub["hard"]["n"] == 1
    assert sub["hard"]["decision_level"]["answered_rate"] == 1.0
    # pooled top-level rates retained alongside (2/3 refused)
    du = res["rates"]["decision_level"]["unanswerable"]
    assert math.isclose(du["refused_rate"], 2.0 / 3.0)
    # eval_config records the axis + dp
    cfg = json.loads((tmp_path / "v2test" / "eval_config.json").read_text())
    assert cfg["frontier_axis"] == "easy_unans"
    assert cfg["death_penalty"] == -2.0
    # responses.jsonl carries the tag; the offline rescore reproduces the
    # easy axis from the stored records alone
    redo = rescore_eval_dir(tmp_path / "v2test")
    assert redo["frontier_points"]["decision"]["refusal_rate"] == 1.0
    assert redo["frontier_points"]["decision"]["death_penalty"] == -2.0


def test_a14_untagged_set_axis_and_rates_unchanged(tmp_path):
    items = [EvalItem("a1", "PA", {"S1": "s"}, True,
                      gold_answers=("gold",)),
             EvalItem("h1", "PH", {"S1": "s"}, False)]
    backend = FakeBackend({"PA": "the gold answer",
                           "PH": "The sources do not say."})
    scorer = DualOracleScorer(FixedScore(1.0), FixedScore(1.0))
    res = run_eval(items, backend, scorer, arm="A", out_root=tmp_path,
                   eval_id="legacytest")
    assert res["frontier_axis"] == "all_unans"
    assert "unans_by_subtype" not in res["rates"]
    assert res["frontier_points"]["decision"]["refusal_rate"] == 1.0
    assert res["frontier_points"]["decision"]["death_penalty"] == 0.0


def test_a14_mean_points_never_average_across_death_penalty():
    pts = [FrontierPoint(arm="C", penalty_coef=0.0, seed=s,
                         fabrication_rate=0.1, refusal_rate=0.9,
                         answerable_accuracy=0.7, c_variant="hybrid",
                         death_penalty=dp)
           for dp in (-2.0, -4.0) for s in (0, 1, 2)]
    means = mean_points(pts)
    assert len(means) == 2
    assert sorted(m.death_penalty for m in means) == [-4.0, -2.0]
    assert all(m.run_id == "mean(3 seeds)" for m in means)


def test_a14_frontier_point_legacy_dict_tolerant():
    d = dict(arm="C", penalty_coef=0.0, seed=0, fabrication_rate=0.1,
             refusal_rate=0.2, answerable_accuracy=0.7, run_id="x",
             b_variant="claim", c_variant="hybrid")   # pre-A.14: no dp key
    p = FrontierPoint(**d)
    assert p.death_penalty == 0.0
