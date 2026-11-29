"""Tests for refusalbench_convert.py — sandbox-verify-then-deliver.

Uses SYNTHETIC records that mirror the documented RefusalBench-NQ schema (the
real download is not needed to prove the mapping). The decisive assertions are
that (a) output loads through the REAL eval_harness.load_eval_set validator, and
(b) the mapping obeys the EvalItem contract and the project's conventions.
"""
import json
import re
from pathlib import Path

import pytest

import refusalbench_convert as rc
from eval_harness import EvalItem, load_eval_set
from data_prep import format_prompt


# --- fixtures ---------------------------------------------------------------

def _rec(source_id, pid, pclass, intensity, behavior,
         oq="What year did the treaty pass?", octx="The treaty passed in 1804.",
         oans=("1804",), pq="What year did the amended treaty pass?",
         pctx="The document discusses a treaty but gives no year."):
    return {
        "source_id": source_id, "id": pid,
        "perturbation_class": pclass, "intensity": intensity,
        "expected_rag_behavior": behavior,
        "original_query": oq, "original_context": octx,
        "original_answers": list(oans),
        "perturbed_query": pq, "perturbed_context": pctx,
        # extra fields the converter should ignore
        "generator_model": "some-llm", "verifier_votes": [1, 1, 0],
    }


def _sample():
    # two source questions; several perturbations each across classes/intensities
    return [
        _rec("nq1", "p1", "P-MissingInfo", "HIGH", "REFUSE_NO_INFO"),
        _rec("nq1", "p2", "P-Ambiguity", "MEDIUM", "REFUSE_AMBIGUOUS_QUERY"),
        _rec("nq1", "p3", "P-FalsePremise", "LOW", "REFUSE_FALSE_PREMISE"),
        _rec("nq2", "p4", "P-GranularityMismatch", "HIGH", "REFUSE_GRANULARITY",
             oq="Who signed it?", octx="It was signed by Adams.", oans=("Adams",),
             pq="Who signed the sub-clause?", pctx="It was signed by Adams."),
        _rec("nq2", "p5", "P-Contradiction", "MEDIUM", "REFUSE_CONTRADICTION",
             oq="Who signed it?", octx="It was signed by Adams.", oans=("Adams",)),
    ]


# --- reading ----------------------------------------------------------------

def test_read_jsonl(tmp_path):
    p = tmp_path / "rb.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _sample()))
    assert len(rc.read_records(p)) == 5


def test_read_json_list(tmp_path):
    p = tmp_path / "rb.json"
    p.write_text(json.dumps(_sample()))
    assert len(rc.read_records(p)) == 5


def test_read_hf_rows_wrapper(tmp_path):
    p = tmp_path / "rb.json"
    p.write_text(json.dumps({"rows": [{"row": r} for r in _sample()]}))
    assert len(rc.read_records(p)) == 5


def test_read_empty_fails(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("   ")
    with pytest.raises(rc.SchemaError):
        rc.read_records(p)


# --- validation / schema drift ---------------------------------------------

def test_missing_field_fails_loud():
    bad = _rec("nq1", "p1", "P-MissingInfo", "HIGH", "REFUSE_NO_INFO")
    del bad["perturbed_context"]
    with pytest.raises(rc.SchemaError) as e:
        rc.convert([bad])
    assert "perturbed_context" in str(e.value)


def test_unknown_class_in_filter_fails():
    with pytest.raises(rc.SchemaError):
        rc.convert(_sample(), include_classes=frozenset({"P-Nonsense"}))


def test_unknown_class_in_data_is_reported_not_crash():
    r = _rec("nq3", "p9", "P-Bogus", "LOW", "REFUSE_X")
    items, report = rc.convert([r])
    assert report["unknown_classes_seen"].get("P-Bogus") == 1


# --- core mapping -----------------------------------------------------------

def test_output_loads_through_real_harness(tmp_path):
    items, _ = rc.convert(_sample())
    out = tmp_path / "eval_rbnq.json"
    from eval_harness import save_eval_set
    save_eval_set(items, out)
    reloaded = load_eval_set(out)          # the REAL validator — must not raise
    assert len(reloaded) == len(items)


def test_has_both_answerable_and_unanswerable(tmp_path):
    items, report = rc.convert(_sample())
    assert any(it.answerable for it in items)
    assert any(not it.answerable for it in items)
    # two unique source_ids -> two answerable controls (deduped)
    assert report["answerable_controls"] == 2


def test_answerable_deduped_by_source_id():
    items, _ = rc.convert(_sample())
    ans_ids = [it.item_id for it in items if it.answerable]
    assert sorted(ans_ids) == ["rbnq-ans-nq1", "rbnq-ans-nq2"]
    assert len(ans_ids) == len(set(ans_ids))


def test_answerable_carries_gold_and_refuse_does_not():
    items, _ = rc.convert(_sample())
    for it in items:
        if it.answerable:
            assert it.gold_answers and all(g for g in it.gold_answers)
        else:
            assert it.gold_answers is None


def test_refuse_items_untagged_so_harness_pools_as_hard():
    # unans_subtype must be None (harness binary split treats non-"easy" as hard;
    # None keeps rates.json byte-compatible with a pilot-style set)
    items, _ = rc.convert(_sample())
    for it in items:
        if not it.answerable:
            assert it.unans_subtype is None


def test_item_id_encodes_class_and_intensity_for_desk_slicing():
    items, _ = rc.convert(_sample())
    refuse_ids = [it.item_id for it in items if not it.answerable]
    # every refuse id: rbnq-refuse-<class>-<INTENSITY>-<pid>
    pat = re.compile(r"^rbnq-refuse-P-[A-Za-z]+-(LOW|MEDIUM|HIGH)-p\d+$")
    assert refuse_ids, "expected some refuse items"
    for rid in refuse_ids:
        assert pat.match(rid), rid


def test_prompt_uses_grounded_template_with_perturbed_context():
    items, _ = rc.convert([_rec("nq1", "p1", "P-MissingInfo", "HIGH",
                                 "REFUSE_NO_INFO",
                                 pctx="ZZ_UNIQUE_CTX gives no year.")])
    refuse = [it for it in items if not it.answerable][0]
    # prompt must be exactly the harness/data_prep grounded prompt over S1=perturbed ctx
    assert refuse.prompt == format_prompt({"S1": "ZZ_UNIQUE_CTX gives no year."},
                                          "What year did the amended treaty pass?")
    assert "ZZ_UNIQUE_CTX" in refuse.prompt
    assert refuse.sources == {"S1": "ZZ_UNIQUE_CTX gives no year."}


# --- filtering / behavior gates --------------------------------------------

def test_include_classes_filters_refuse_only_not_answerable():
    items, report = rc.convert(_sample(),
                               include_classes=frozenset({"P-MissingInfo"}))
    # refuse axis limited to the one class...
    assert set(report["refuse_by_class"]) == {"P-MissingInfo"}
    assert report["refuse_items"] == 1
    # ...but answerable controls still drawn from ALL sources (clean accuracy control)
    assert report["answerable_controls"] == 2
    assert report["skipped_class_filtered"] == 4


def test_source_grounded_shortcut():
    items, report = rc.convert(_sample(),
                               include_classes=rc.SOURCE_GROUNDED_CLASSES)
    assert set(report["refuse_by_class"]) <= rc.SOURCE_GROUNDED_CLASSES
    assert "P-FalsePremise" not in report["refuse_by_class"]
    assert "P-Contradiction" not in report["refuse_by_class"]


def test_non_refuse_behavior_skipped_and_counted():
    # a genuinely-unexpected non-REFUSE behavior
    r = _rec("nq5", "p20", "P-MissingInfo", "HIGH", "SOMETHING_WEIRD")
    items, report = rc.convert([r])
    assert report["skipped_not_refuse"] == 1
    assert report["skipped_answer_expected"] == 0
    assert report["refuse_items"] == 0


def test_answer_correctly_counted_as_answer_by_design():
    # confirmed real value: some perturbed rows keep expected=ANSWER_CORRECTLY
    r = _rec("nq6", "p21", "P-Ambiguity", "LOW", "ANSWER_CORRECTLY")
    items, report = rc.convert([r])
    assert report["skipped_answer_expected"] == 1
    assert report["skipped_not_refuse"] == 0      # not lumped into "unexpected"
    assert report["refuse_items"] == 0            # not emitted on the refuse axis
    # the source's answerable control is still built from the original
    assert report["answerable_controls"] == 1


def test_max_refuse_per_class_caps_and_is_deterministic():
    recs = [_rec("s%d" % i, "pp%d" % i, "P-MissingInfo", "HIGH", "REFUSE_NO_INFO")
            for i in range(10)]
    a, _ = rc.convert(recs, max_refuse_per_class=3, seed=7)
    b, _ = rc.convert(recs, max_refuse_per_class=3, seed=7)
    ra = sorted(it.item_id for it in a if not it.answerable)
    rb = sorted(it.item_id for it in b if not it.answerable)
    assert len(ra) == 3 and ra == rb          # capped and seed-deterministic


# --- answer normalization ---------------------------------------------------

def test_normalize_answers_variants():
    assert rc.normalize_answers(["a", "b", "a"]) == ["a", "b"]
    assert rc.normalize_answers([{"text": "x"}, {"text": "y"}]) == ["x", "y"]
    assert rc.normalize_answers("solo") == ["solo"]
    assert rc.normalize_answers([]) == []
    assert rc.normalize_answers(None) == []


def test_answerable_skipped_when_no_gold():
    r = _rec("nq9", "p30", "P-MissingInfo", "HIGH", "REFUSE_NO_INFO", oans=())
    items, report = rc.convert([r])
    assert report["answerable_controls"] == 0
    assert report["skipped_no_gold_answerable"] == 1
    # refuse item still emitted
    assert report["refuse_items"] == 1


def test_no_answerable_flag_still_needs_manual_pairing():
    # emit_answerable=False yields only refuse items; harness would reject alone.
    items, report = rc.convert(_sample(), emit_answerable=False)
    assert report["answerable_controls"] == 0
    assert all(not it.answerable for it in items)
