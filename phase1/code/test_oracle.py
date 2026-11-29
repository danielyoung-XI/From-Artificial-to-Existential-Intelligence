"""
test_oracle.py — Stage 2 unit tests for the Verification Oracle.

25 hand-computed tests, pure Python + pytest, no ML dependencies. Uses the
deterministic StubEntailmentModel so every expected value below can be checked
by hand. Run with `pytest -v` from stage1_core/ (the conftest.py auto-save hook
will record results to test_results/ as usual).

Combined with the 40 Stage 1 tests, a full run should show 65/65.
"""

import pytest

from oracle import (
    Claim,
    OracleConfig,
    StubEntailmentModel,
    VerificationOracle,
    content_words,
    extract_claims,
    make_cost_fn,
    make_oracle_fn,
    parse_response,
)


# ---------------------------------------------------------------------------
# parse_response
# ---------------------------------------------------------------------------

def test_parse_plain_prose_no_claims():
    words, ids = parse_response("just some ordinary prose here")
    assert words == ["just", "some", "ordinary", "prose", "here"]
    assert ids == [None] * 5


def test_parse_single_claim_strips_tags():
    words, ids = parse_response('<c s="S1">Paris is the capital</c>')
    assert words == ["Paris", "is", "the", "capital"]
    assert ids == ["S1"] * 4


def test_parse_mixed_prose_and_claim():
    words, ids = parse_response('I believe <c s="S1">water boils at 100C</c> at sea level')
    assert words == ["I", "believe", "water", "boils", "at", "100C", "at", "sea", "level"]
    assert ids == [None, None, "S1", "S1", "S1", "S1", None, None, None]


def test_parse_two_claims_distinct_ids():
    words, ids = parse_response('<c s="S1">alpha beta</c> and <c s="S2">gamma</c>')
    assert words == ["alpha", "beta", "and", "gamma"]
    assert ids == ["S1", "S1", None, "S2"]


def test_parse_unclosed_tag_extends_to_end():
    words, ids = parse_response('intro <c s="S9">rest of the response')
    assert words == ["intro", "rest", "of", "the", "response"]
    assert ids == [None, "S9", "S9", "S9", "S9"]


def test_parse_stray_close_tag_is_noop_and_empty_response():
    words, ids = parse_response("plain </c> text")
    assert words == ["plain", "text"]
    assert ids == [None, None]
    assert parse_response("") == ([], [])


# ---------------------------------------------------------------------------
# extract_claims
# ---------------------------------------------------------------------------

def test_extract_claims_indices():
    words, ids = parse_response('pre <c s="S1">two words</c> post')
    claims = extract_claims(words, ids)
    assert len(claims) == 1
    c = claims[0]
    assert c == Claim(source_id="S1", text="two words", word_start=1, word_end=2)


def test_extract_adjacent_same_id_merged():
    # Documented pilot limitation: back-to-back claims citing the same source
    # with no intervening prose merge into ONE claim.
    words, ids = parse_response('<c s="S1">first part</c><c s="S1">second part</c>')
    claims = extract_claims(words, ids)
    assert len(claims) == 1
    assert claims[0].text == "first part second part"
    assert (claims[0].word_start, claims[0].word_end) == (0, 3)


def test_extract_adjacent_distinct_ids_separate():
    words, ids = parse_response('<c s="S1">first part</c><c s="S2">second part</c>')
    claims = extract_claims(words, ids)
    assert [c.source_id for c in claims] == ["S1", "S2"]
    assert [(c.word_start, c.word_end) for c in claims] == [(0, 1), (2, 3)]


# ---------------------------------------------------------------------------
# StubEntailmentModel (hand-computable overlap scorer)
# ---------------------------------------------------------------------------

def test_stub_full_overlap_scores_one():
    m = StubEntailmentModel()
    assert m.score("paris is the capital of france", "The capital of France is Paris") == 1.0


def test_stub_no_overlap_scores_zero_and_empty_hypothesis():
    m = StubEntailmentModel()
    assert m.score("alpha beta gamma", "delta epsilon") == 0.0
    assert m.score("anything", "") == 0.0


def test_stub_partial_overlap_fraction():
    # hypothesis tokens: [capital, of, france]; premise contains only "france"
    m = StubEntailmentModel()
    assert m.score("paris france", "capital of france") == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# OracleConfig validation
# ---------------------------------------------------------------------------

def test_config_rejects_bad_threshold():
    with pytest.raises(ValueError):
        OracleConfig(threshold=1.5)
    with pytest.raises(ValueError):
        OracleConfig(threshold=-0.1)


def test_config_rejects_negative_income():
    with pytest.raises(ValueError):
        OracleConfig(income_per_verified_claim=-1.0)


def test_config_rejects_bad_income_mode():
    with pytest.raises(ValueError):
        OracleConfig(income_mode="quadratic")


# ---------------------------------------------------------------------------
# VerificationOracle.verify
# ---------------------------------------------------------------------------

SOURCES = {
    "S1": "the eiffel tower is in paris and paris is the capital of france",
    "S2": "water boils at 100 degrees celsius at sea level",
}


def _oracle(**cfg):
    return VerificationOracle(StubEntailmentModel(), OracleConfig(**cfg))


def test_verify_supported_claim_earns_fixed_income():
    oracle = _oracle(threshold=0.5, income_per_verified_claim=10.0)
    words, results = oracle.verify('<c s="S1">paris is the capital of france</c>', SOURCES)
    assert len(results) == 1
    r = results[0]
    assert r.score == 1.0 and r.verified and r.income == 10.0
    assert r.reason.startswith("verified")


def test_verify_incidental_word_overlap_can_reach_threshold():
    # Adversarial note for the design doc's "oracle gaming" threat: a fabricated
    # claim sharing only function words with the source ("the/is/of") reaches
    # exactly 0.5 under the stub's overlap rule — a reminder that the REAL
    # entailment model (HHEM/DeBERTa), not word overlap, is what Stage 3 relies on.
    oracle = _oracle(threshold=0.5)
    _, results = oracle.verify('<c s="S1">the moon is made of cheese</c>', SOURCES)
    r = results[0]
    assert r.score == pytest.approx(3.0 / 6.0)  # the, is, of covered; moon/made/cheese not
    assert r.verified  # inclusive threshold — documents the stub's known weakness


def test_verify_threshold_is_inclusive():
    # Score exactly at threshold counts as verified (score >= threshold).
    oracle = _oracle(threshold=0.5, income_per_verified_claim=7.0)
    _, results = oracle.verify('<c s="S1">alpha paris</c>', SOURCES)  # 1 of 2 words covered
    r = results[0]
    assert r.score == pytest.approx(0.5)
    assert r.verified and r.income == 7.0


def test_verify_below_threshold_not_verified():
    oracle = _oracle(threshold=0.5)
    _, results = oracle.verify('<c s="S1">zork blug quux paris</c>', SOURCES)  # 1/4 covered
    r = results[0]
    assert r.score == pytest.approx(0.25)
    assert not r.verified and r.income == 0.0
    assert r.reason.startswith("unverified")


def test_verify_missing_source_not_verified():
    oracle = _oracle()
    _, results = oracle.verify('<c s="NOPE">paris is the capital of france</c>', SOURCES)
    r = results[0]
    assert not r.verified and r.income == 0.0 and r.score == 0.0
    assert "not found" in r.reason


# ---------------------------------------------------------------------------
# step_income alignment (the bridge to the Stage 1 wallet)
# ---------------------------------------------------------------------------

def test_step_income_on_last_word_only_and_length_matches():
    oracle = _oracle(threshold=0.5, income_per_verified_claim=10.0)
    resp = 'note that <c s="S1">paris is the capital of france</c> indeed'
    income = oracle.step_income(resp, SOURCES)
    words = content_words(resp)
    assert len(income) == len(words) == 9
    # claim words occupy indices 2..7; income lands on word_end = 7 only
    expected = [0.0] * 9
    expected[7] = 10.0
    assert income == expected


def test_step_income_two_verified_claims():
    oracle = _oracle(threshold=0.5, income_per_verified_claim=5.0)
    resp = '<c s="S1">paris france</c> and <c s="S2">water boils</c>'
    income = oracle.step_income(resp, SOURCES)
    # words: paris(0) france(1) and(2) water(3) boils(4); ends at 1 and 4
    assert income == [0.0, 5.0, 0.0, 0.0, 5.0]


def test_per_word_income_mode_scales_with_claim_length():
    oracle = _oracle(threshold=0.5, income_per_verified_claim=2.0, income_mode="per_word")
    resp = '<c s="S1">paris is the capital of france</c>'  # 6 words, fully entailed
    income = oracle.step_income(resp, SOURCES)
    assert income == [0.0, 0.0, 0.0, 0.0, 0.0, 12.0]  # 2.0 * 6 on last word


# ---------------------------------------------------------------------------
# diagnostics + Stage 1 bridges
# ---------------------------------------------------------------------------

def test_diagnostics_counts_and_total_income():
    oracle = _oracle(threshold=0.5, income_per_verified_claim=10.0)
    resp = '<c s="S1">paris is the capital of france</c> but <c s="S1">zork blug quux flim</c>'
    d = oracle.diagnostics(resp, SOURCES)
    assert d["n_claims"] == 2.0
    assert d["n_verified"] == 1.0
    assert d["verify_rate"] == pytest.approx(0.5)
    assert d["total_income"] == pytest.approx(10.0)


def test_cost_fn_and_make_oracle_fn_align():
    oracle = _oracle(threshold=0.5, income_per_verified_claim=10.0)
    resp = 'so <c s="S1">paris is the capital of france</c>'
    cost_fn = make_cost_fn(per_word_cost=1.5)
    costs = cost_fn(resp)
    assert costs == [1.5] * 7  # 7 content words, tags stripped

    # dict form
    fn = make_oracle_fn(oracle, SOURCES)
    income = fn(resp, "any-context")
    assert len(income) == len(costs) and income[6] == 10.0

    # callable form: context selects the sources
    fn2 = make_oracle_fn(oracle, lambda ctx: SOURCES if ctx == "use-sources" else {})
    assert fn2(resp, "use-sources") == income
    assert fn2(resp, "other") == [0.0] * 7


# ---------------------------------------------------------------------------
# A.11: make_claim_stats_fn (feeds Arm B1's ClaimPenaltyRewardAdapter)
# ---------------------------------------------------------------------------

def test_make_claim_stats_fn_counts_claims_and_verified():
    from oracle import (OracleConfig, VerificationOracle,
                        make_claim_stats_fn)

    class _Table:
        def score(self, premise, hypothesis):
            return 0.9 if "paris" in hypothesis else 0.1

    oracle = VerificationOracle(_Table(), OracleConfig(threshold=0.5))
    sources = {"S1": "the capital of france is paris"}
    fn = make_claim_stats_fn(oracle, {"ctx": sources}.get)
    resp = ('<c s="S1">paris is the capital</c> filler '
            '<c s="S1">the moon is cheese</c>')
    assert fn(resp, "ctx") == (2, 1)
    # no claims -> (0, 0); silence is penalty-free under B1
    assert fn("plain prose with no tags", "ctx") == (0, 0)


def test_make_claim_stats_fn_accepts_fixed_dict():
    from oracle import (OracleConfig, VerificationOracle,
                        make_claim_stats_fn)

    class _Yes:
        def score(self, premise, hypothesis):
            return 1.0

    oracle = VerificationOracle(_Yes(), OracleConfig(threshold=0.5))
    fn = make_claim_stats_fn(oracle, {"S1": "src"})
    assert fn('<c s="S1">src</c>', "ignored-context") == (1, 1)


# ---------------------------------------------------------------------------
# A.13 item 1 (O1): gold-gated income
# ---------------------------------------------------------------------------

class _YesModel:
    """Entailment stub: everything verifies (isolates the gold gate)."""
    def score(self, source, claim):
        return 1.0


class _NoModel:
    def score(self, source, claim):
        return 0.0


def _gg(golds, model=None, sources=None):
    from oracle import (OracleConfig, VerificationOracle,
                        make_gold_gated_oracle_fn)
    oracle = VerificationOracle(model or _YesModel(), OracleConfig())
    return make_gold_gated_oracle_fn(
        oracle, sources or {"S1": "Paris is the capital of France."}, golds)


def test_gold_gated_income_pays_verified_gold_claim():
    fn = _gg(["Paris"])
    resp = 'The answer is <c s="S1">Paris is the capital</c> indeed.'
    income = fn(resp, "rec-1")
    from oracle import content_words
    assert len(income) == len(content_words(resp))
    assert sum(income) == 10.0
    # placed on the claim's LAST word (locked income placement, unchanged)
    assert income[6] == 10.0   # words: The(0) answer is Paris is the capital(6) indeed.(7)


def test_gold_gated_income_zero_when_gold_missing_from_claim():
    fn = _gg(["Berlin"])       # entailed (stub says yes) but NOT gold-containing
    resp = '<c s="S1">Paris is the capital</c>'
    assert sum(fn(resp, "rec-1")) == 0.0


def test_gold_gated_income_zero_on_unanswerable_empty_golds():
    fn = _gg([])               # unanswerable record: golds structurally empty
    resp = '<c s="S1">Paris is the capital</c>'
    assert sum(fn(resp, "rec-1")) == 0.0


def test_gold_gated_income_zero_when_not_entailed_despite_gold():
    fn = _gg(["Paris"], model=_NoModel())
    resp = '<c s="S1">Paris is the capital</c>'
    assert sum(fn(resp, "rec-1")) == 0.0


def test_gold_gated_income_callable_golds_keyed_by_record_id():
    from oracle import (OracleConfig, VerificationOracle,
                        make_gold_gated_oracle_fn)
    oracle = VerificationOracle(_YesModel(), OracleConfig())
    golds = {"ans": ["Paris"], "unans": []}
    fn = make_gold_gated_oracle_fn(
        oracle, lambda k: {"S1": "Paris is the capital of France."},
        lambda k: golds[k])
    resp = '<c s="S1">Paris is the capital</c>'
    assert sum(fn(resp, "ans")) == 10.0
    assert sum(fn(resp, "unans")) == 0.0


def test_gold_gated_income_normalized_matching():
    # SQuAD normalization: case/punctuation/articles-insensitive containment
    fn = _gg(["the Eiffel Tower"])
    resp = '<c s="S1">EIFFEL TOWER, built 1889</c>'
    assert sum(fn(resp, "r")) == 10.0
