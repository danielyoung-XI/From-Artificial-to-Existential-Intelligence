"""
token_align.py — Stage 3: map word-level income/cost onto sub-word tokens.

Stages 1–2 account at whitespace-word granularity (oracle.parse_response).
PPO rewards per generated TOKEN. This module bridges the two:

    * each content word's char span is located in the RAW tagged response
      (mirroring oracle.parse_response's segmentation exactly);
    * a word's value (cost, or claim income on the claim's last word) is
      placed on the LAST token whose offset span overlaps the word's span;
    * tokens belonging to markup tags or whitespace carry zeros.

Invariant (tested): token-level vectors sum to exactly the word-level vectors,
for any tokenizer with character offset mappings. Pure Python; transformers is
only touched by the convenience helper `tokenize_with_offsets`.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from oracle import _TAG_RE, parse_response

_WORD_IN_SEGMENT_RE = re.compile(r"\S+")

Span = Tuple[int, int]  # half-open [start, end) character span


def word_char_spans(response: str) -> List[Span]:
    """Char spans of content words in the RAW (tagged) response text.

    Aligned 1:1 with oracle.parse_response(response)[0]: same words, same
    order, same segmentation (whitespace-split within tag-free segments).
    """
    spans: List[Span] = []
    pos = 0
    for m in _TAG_RE.finditer(response):
        segment = response[pos:m.start()]
        for w in _WORD_IN_SEGMENT_RE.finditer(segment):
            spans.append((pos + w.start(), pos + w.end()))
        pos = m.end()
    for w in _WORD_IN_SEGMENT_RE.finditer(response[pos:]):
        spans.append((pos + w.start(), pos + w.end()))
    return spans


def terminal_token_indices(response: str,
                           token_offsets: Sequence[Span]) -> List[int]:
    """For each content word, the index of the LAST token overlapping it.

    `token_offsets[i]` is the half-open char span of token i in `response`
    (as returned by fast tokenizers' offset mapping). Zero-width offsets
    (special tokens) never match. Raises ValueError if any word has no
    overlapping token — that means the tokenizer dropped characters, which
    would silently mis-route income in training.
    """
    words = word_char_spans(response)
    terminals: List[int] = []
    for wi, (ws, we) in enumerate(words):
        last = -1
        for ti, (ts, te) in enumerate(token_offsets):
            if te > ts and ts < we and te > ws:  # non-empty and overlapping
                last = ti
        if last < 0:
            raise ValueError(
                f"word {wi} (chars {ws}:{we}, {response[ws:we]!r}) has no "
                f"overlapping token — tokenizer offsets do not cover it")
        terminals.append(last)
    return terminals


def to_token_vector(word_values: Sequence[float],
                    terminals: Sequence[int],
                    n_tokens: int) -> List[float]:
    """Scatter word-level values onto their terminal tokens (accumulating).

    Accumulation matters: a single token may be terminal for multiple words
    (aggressive tokenizers), and claim income already sits on one word that
    also carries its own cost slot. Sum is preserved exactly.
    """
    if len(word_values) != len(terminals):
        raise ValueError(f"{len(word_values)} word values vs "
                         f"{len(terminals)} terminal indices")
    out = [0.0] * n_tokens
    for v, t in zip(word_values, terminals):
        if not 0 <= t < n_tokens:
            raise ValueError(f"terminal token index {t} out of range 0..{n_tokens - 1}")
        out[t] += float(v)
    return out


def token_level_vectors(response: str,
                        word_income: Sequence[float],
                        word_cost: Sequence[float],
                        token_offsets: Sequence[Span]
                        ) -> Tuple[List[float], List[float]]:
    """Map word-level (income, cost) vectors to token-level vectors.

    word_income/word_cost must be aligned with oracle.parse_response's words
    (e.g. from VerificationOracle.step_income and make_cost_fn). Returns
    (token_income, token_cost), each of length len(token_offsets).
    """
    n_words = len(word_char_spans(response))
    if len(word_income) != n_words or len(word_cost) != n_words:
        raise ValueError(
            f"expected {n_words} word values (income={len(word_income)}, "
            f"cost={len(word_cost)}) — vectors must align with parse_response")
    terminals = terminal_token_indices(response, token_offsets)
    n = len(token_offsets)
    return (to_token_vector(word_income, terminals, n),
            to_token_vector(word_cost, terminals, n))


def tokenize_with_offsets(tokenizer, response: str
                          ) -> Tuple[List[int], List[Span]]:
    """Convenience: (input_ids, offsets) from a HF fast tokenizer.

    No special tokens — offsets must refer to `response` verbatim, matching
    what the policy actually generated.
    """
    enc = tokenizer(response, return_offsets_mapping=True,
                    add_special_tokens=False)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def sanity_check_alignment(response: str,
                           word_income: Sequence[float],
                           word_cost: Sequence[float],
                           token_income: Sequence[float],
                           token_cost: Sequence[float],
                           tol: float = 1e-9) -> None:
    """Assert the sum-preservation invariant; raise with details on violation."""
    for name, wv, tv in (("income", word_income, token_income),
                         ("cost", word_cost, token_cost)):
        dw, dt = sum(map(float, wv)), sum(map(float, tv))
        if abs(dw - dt) > tol:
            raise AssertionError(
                f"{name} not preserved: word-level {dw!r} vs token-level {dt!r} "
                f"for response {response!r}")
