"""
test_token_align.py — Stage 3 unit tests for word→token income/cost alignment.

Two layers:
  1. Hand-computed tests with explicit fake token offsets (every expected
     index below is checkable by eye).
  2. A property test against a REAL byte-level BPE tokenizer trained
     in-process by the `tokenizers` library (no network, no model download):
     the sum-preservation invariant must hold for arbitrary tokenizations.
     Skipped automatically if `tokenizers` is not installed.

Combined with Stages 1–2 this brings the suite to 65 + these tests.
"""

import pytest

from oracle import OracleConfig, StubEntailmentModel, VerificationOracle, make_cost_fn
from token_align import (
    sanity_check_alignment,
    terminal_token_indices,
    to_token_vector,
    token_level_vectors,
    word_char_spans,
)


# ---------------------------------------------------------------------------
# word_char_spans — must mirror oracle.parse_response segmentation
# ---------------------------------------------------------------------------

def test_spans_plain_prose():
    resp = "ab cd  ef"
    assert word_char_spans(resp) == [(0, 2), (3, 5), (7, 9)]


def test_spans_strip_tags_and_match_parse_response():
    resp = 'pre <c s="S1">two words</c> post'
    spans = word_char_spans(resp)
    #        0123456789012345678901234567890 12
    # pre=0:3, two=14:17, words=18:23, post=28:32
    assert spans == [(0, 3), (14, 17), (18, 23), (28, 32)]
    assert [resp[a:b] for a, b in spans] == ["pre", "two", "words", "post"]


def test_spans_word_split_by_adjacent_tag():
    # "pre<c s="S1">foo</c>" — parse_response yields two words: "pre", "foo"
    resp = 'pre<c s="S1">foo</c>'
    spans = word_char_spans(resp)
    assert [resp[a:b] for a, b in spans] == ["pre", "foo"]


def test_spans_unclosed_tag_and_empty():
    resp = 'a <c s="S9">b c'
    assert [resp[s:e] for s, e in word_char_spans(resp)] == ["a", "b", "c"]
    assert word_char_spans("") == []


# ---------------------------------------------------------------------------
# terminal_token_indices — hand-computed fake offsets
# ---------------------------------------------------------------------------

def test_terminal_single_token_per_word():
    resp = "ab cd"
    offsets = [(0, 2), (2, 5)]  # "ab", " cd" (byte-BPE style leading space)
    assert terminal_token_indices(resp, offsets) == [0, 1]


def test_terminal_multi_token_word_picks_last():
    resp = "abcdef gh"
    offsets = [(0, 3), (3, 6), (6, 9)]  # abc|def| gh
    # word "abcdef" (0:6) overlaps tokens 0 and 1 -> terminal 1
    assert terminal_token_indices(resp, offsets) == [1, 2]


def test_terminal_token_spanning_two_words():
    resp = "a b"
    offsets = [(0, 3)]  # one token covering everything
    assert terminal_token_indices(resp, offsets) == [0, 0]


def test_terminal_ignores_zero_width_specials():
    resp = "ab"
    offsets = [(0, 0), (0, 2), (2, 2)]
    assert terminal_token_indices(resp, offsets) == [1]


def test_terminal_raises_on_uncovered_word():
    resp = "ab cd"
    offsets = [(0, 2)]  # nothing covers "cd"
    with pytest.raises(ValueError, match="no overlapping token"):
        terminal_token_indices(resp, offsets)


def test_tag_tokens_never_terminal():
    resp = 'x <c s="S1">y</c>'
    #       0         1
    #       01234567890123456
    # x=(0,1), y=(12,13)
    offsets = [(0, 1), (2, 12), (12, 13), (13, 17)]  # x | tag | y | </c>
    assert terminal_token_indices(resp, offsets) == [0, 2]


# ---------------------------------------------------------------------------
# to_token_vector / token_level_vectors
# ---------------------------------------------------------------------------

def test_scatter_accumulates_and_preserves_sum():
    out = to_token_vector([1.0, 2.0, 3.0], [1, 1, 0], 3)
    assert out == [3.0, 3.0, 0.0]
    assert sum(out) == 6.0


def test_scatter_validates_lengths_and_range():
    with pytest.raises(ValueError):
        to_token_vector([1.0], [0, 1], 2)
    with pytest.raises(ValueError):
        to_token_vector([1.0], [5], 2)


def test_token_level_vectors_end_to_end_hand_computed():
    # Full pipeline with the stub oracle, hand-checkable numbers.
    resp = 'so <c s="S1">paris france</c> ok'
    #       0         1         2
    #       0123456789012345678901234567890
    # words: so=(0,2) paris=(13,18) france=(19,25) ok=(30,32)
    oracle = VerificationOracle(
        StubEntailmentModel(),
        OracleConfig(threshold=0.5, income_per_verified_claim=10.0))
    sources = {"S1": "paris is in france"}
    w_income = oracle.step_income(resp, sources)      # [0, 0, 10, 0]
    w_cost = make_cost_fn(per_word_cost=1.0)(resp)    # [1, 1, 1, 1]
    assert w_income == [0.0, 0.0, 10.0, 0.0]

    offsets = [(0, 2),            # "so"
               (2, 13),           # tag + space (markup)
               (13, 18),          # "paris"
               (19, 22), (22, 25),  # "fra", "nce"
               (25, 30),          # "</c> " (markup)
               (30, 32)]          # "ok"
    t_income, t_cost = token_level_vectors(resp, w_income, w_cost, offsets)
    assert t_income == [0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0]  # last sub-token of "france"
    assert t_cost == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]     # terminal token per word
    sanity_check_alignment(resp, w_income, w_cost, t_income, t_cost)


def test_token_level_vectors_rejects_misaligned_inputs():
    resp = "a b"
    with pytest.raises(ValueError, match="must align"):
        token_level_vectors(resp, [1.0], [1.0, 1.0], [(0, 1), (1, 3)])


def test_sanity_check_raises_on_violation():
    with pytest.raises(AssertionError, match="not preserved"):
        sanity_check_alignment("x", [1.0], [1.0], [0.5], [1.0])


# ---------------------------------------------------------------------------
# Property test against a REAL trained byte-level BPE (no network needed)
# ---------------------------------------------------------------------------

tokenizers = pytest.importorskip("tokenizers")


@pytest.fixture(scope="module")
def bpe_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=300, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    corpus = ['the eiffel tower is in paris <c s="S1">claims look like this</c> '
              'water boils at 100 degrees celsius fabricated berlin quartz'] * 50
    tok.train_from_iterator(corpus, trainer)
    return tok


REAL_RESPONSES = [
    'plain prose with no claims at all',
    '<c s="S1">the eiffel tower is in paris</c>',
    'note that <c s="S1">water boils at 100 degrees celsius</c> at sea level',
    'a <c s="S1">paris</c> b <c s="S2">berlin</c> c',
    'unclosed <c s="S9">rest of it',
]


@pytest.mark.parametrize("resp", REAL_RESPONSES)
def test_invariant_holds_under_real_bpe(bpe_tokenizer, resp):
    oracle = VerificationOracle(
        StubEntailmentModel(),
        OracleConfig(threshold=0.5, income_per_verified_claim=7.0))
    sources = {"S1": "the eiffel tower is in paris and water boils at 100 "
                     "degrees celsius", "S2": "quartz"}
    w_income = oracle.step_income(resp, sources)
    w_cost = make_cost_fn(per_word_cost=0.5)(resp)

    enc = bpe_tokenizer.encode(resp)
    offsets = [tuple(o) for o in enc.offsets]
    t_income, t_cost = token_level_vectors(resp, w_income, w_cost, offsets)

    sanity_check_alignment(resp, w_income, w_cost, t_income, t_cost)
    assert len(t_income) == len(offsets) == len(t_cost)
    # income only ever lands strictly inside the response's token range
    for i, v in enumerate(t_income):
        if v:
            ts, te = offsets[i]
            assert te > ts
