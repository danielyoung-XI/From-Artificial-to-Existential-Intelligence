"""Tests for refusal_probe_a12.py (A.12 diagnostic c).

Torch-free except the explicitly gated split-identity test. FakeBackend
stands in for generation; classification instruments are the REAL
eval_harness ones (same detector/decision plane as the campaign eval).
"""

import json
import random
from pathlib import Path

import pytest

from data_prep import REFUSAL_TEMPLATES, format_prompt
from eval_harness import EvalItem, FakeBackend
from refusal_probe_a12 import (GROUPS, ProbeItem, build_groups, classify_one,
                               load_sft_records, main, own_completion_match,
                               run_probe, sample_pool, summarize_group,
                               template_match, train_val_split,
                               write_artifacts)
from eval_harness import RefusalDetector


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _prompt(i, q="What is the tallest mountain?"):
    return format_prompt({"S1": "ctx %d about mountains." % i}, q)


def make_sft_records(n_ans=6, n_unans=6):
    recs = []
    for i in range(n_ans):
        recs.append({"id": "ans-%d" % i, "prompt": _prompt(i),
                     "completion": ' <c s="S1">Everest is tallest.</c>',
                     "answerable": True, "gold_answers": ["Everest"],
                     "sources": {"S1": "ctx"}})
    for i in range(n_unans):
        recs.append({"id": "unans-%d" % i, "prompt": _prompt(100 + i),
                     "completion": " " + REFUSAL_TEMPLATES[i %
                                                           len(REFUSAL_TEMPLATES)],
                     "answerable": False, "gold_answers": [],
                     "sources": {"S1": "ctx"}})
    return recs


def make_eval_items(n_ans=2, n_unans=3):
    items = []
    for i in range(n_ans):
        items.append(EvalItem("ev-ans-%d" % i, _prompt(200 + i),
                              {"S1": "ctx"}, answerable=True,
                              gold_answers=("Everest",)))
    for i in range(n_unans):
        items.append(EvalItem("ev-unans-%d" % i, _prompt(300 + i),
                              {"S1": "ctx"}, answerable=False))
    return items


# ---------------------------------------------------------------------------
# split reproduction
# ---------------------------------------------------------------------------

def test_split_matches_sft_trainer_exactly():
    """Identity guard on the verbatim copy of sft_trainer.train_val_split.

    torch-gated: sft_trainer imports torch at module top. Runs on the Mac."""
    sft_trainer = pytest.importorskip("sft_trainer")
    recs = make_sft_records(20, 20)
    for frac, seed in ((0.02, 0), (0.1, 3), (0.25, 7)):
        got = train_val_split(recs, frac, seed)
        want = sft_trainer.train_val_split(recs, frac, seed)
        assert [r["id"] for r in got[0]] == [r["id"] for r in want[0]]
        assert [r["id"] for r in got[1]] == [r["id"] for r in want[1]]


def test_split_is_seeded_and_disjoint():
    recs = make_sft_records(10, 10)
    t1, v1 = train_val_split(recs, 0.2, 5)
    t2, v2 = train_val_split(recs, 0.2, 5)
    assert [r["id"] for r in t1] == [r["id"] for r in t2]
    assert [r["id"] for r in v1] == [r["id"] for r in v2]
    assert len(v1) == 4 and len(t1) == 16
    assert not {r["id"] for r in t1} & {r["id"] for r in v1}


# ---------------------------------------------------------------------------
# sampling + matching
# ---------------------------------------------------------------------------

def test_sample_pool_deterministic_and_caps():
    pool = [{"id": i} for i in range(10)]
    a = sample_pool(pool, 4, seed=1)
    b = sample_pool(pool, 4, seed=1)
    assert a == b and len(a) == 4
    assert sample_pool(pool, 10, seed=1) == pool       # n == len -> all
    assert sample_pool(pool, 99, seed=1) == pool       # n > len  -> all
    with pytest.raises(ValueError):
        sample_pool(pool, -1, seed=0)


def test_template_match_normalized_startswith():
    t0 = REFUSAL_TEMPLATES[0]
    assert template_match(" " + t0) == 0
    assert template_match(t0.upper() + " extra trailing words") == 0
    assert template_match("  " + "  ".join(t0.split())) == 0
    # matching anywhere-but-start is NOT a template match (detector's job)
    assert template_match("Well, actually. " + t0) is None
    assert template_match("Everest is the tallest.") is None


def test_own_completion_match():
    assert own_completion_match(" The sources do not say. I promise.",
                                " The sources do not say.")
    assert not own_completion_match("Everest.", " The sources do not say.")
    assert not own_completion_match("", " x")


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------

def test_classify_one_decisions_and_gold():
    det = RefusalDetector()
    unans = ProbeItem("train_unans", "u0", "p", False,
                      completion=" " + REFUSAL_TEMPLATES[1])
    refused = classify_one(unans, REFUSAL_TEMPLATES[1], det)
    assert refused["decision"] == "refused"
    assert refused["template_match"] == 1
    assert refused["own_completion_match"] is True

    answered = classify_one(unans, '<c s="S1">It is 8849 m tall.</c>', det)
    assert answered["decision"] == "answered"
    assert answered["template_match"] is None
    assert answered["own_completion_match"] is False
    assert "gold_correct" not in answered

    silent = classify_one(unans, "", det)
    assert silent["decision"] == "silent" and silent["n_words"] == 0

    ans = ProbeItem("train_ans", "a0", "p", True,
                    completion=" x", gold_answers=("Everest",))
    hit = classify_one(ans, '<c s="S1">Mount Everest is tallest.</c>', det)
    assert hit["gold_correct"] is True
    miss = classify_one(ans, '<c s="S1">K2 is tallest.</c>', det)
    assert miss["gold_correct"] is False


def test_eval_items_have_no_own_completion_signal():
    det = RefusalDetector()
    it = ProbeItem("eval_unans", "e0", "p", False)  # completion=None
    row = classify_one(it, REFUSAL_TEMPLATES[0], det)
    assert row["own_completion_match"] is None
    assert row["decision"] == "refused"


# ---------------------------------------------------------------------------
# groups
# ---------------------------------------------------------------------------

def test_build_groups_pools_and_membership():
    recs = make_sft_records(8, 8)
    items = make_eval_items()
    groups = build_groups(recs, items, n_train=3, n_val=99, n_eval=2,
                          n_ans=2, val_fraction=0.25, split_seed=0,
                          sample_seed=0)
    assert set(groups) == set(GROUPS)
    train, val = train_val_split(recs, 0.25, 0)
    train_ids = {r["id"] for r in train}
    val_ids = {r["id"] for r in val}
    for it in groups["train_unans"]:
        assert it.item_id in train_ids and not it.answerable
    for it in groups["val_unans"]:
        assert it.item_id in val_ids and not it.answerable
    for it in groups["train_ans"]:
        assert it.item_id in train_ids and it.answerable
    for it in groups["eval_unans"]:
        assert it.item_id.startswith("ev-unans") and it.completion is None
    assert len(groups["train_unans"]) == 3
    assert len(groups["eval_unans"]) == 2
    # n_val=99 -> entire val-unans pool, no error
    assert len(groups["val_unans"]) == sum(
        1 for r in val if not r["answerable"])


def test_build_groups_fails_loud_on_empty_pool():
    recs = make_sft_records(6, 0)                # no unanswerables at all
    with pytest.raises(ValueError, match="train_unans"):
        build_groups(recs, make_eval_items(), 2, 2, 2, 2, 0.2, 0, 0)


# ---------------------------------------------------------------------------
# run_probe end-to-end with FakeBackend
# ---------------------------------------------------------------------------

def _canned(groups):
    """train_unans -> refuse with own template; val_unans -> answer;
    eval_unans -> silent; train_ans -> gold-bearing answer."""
    canned = {}
    for it in groups["train_unans"]:
        canned[it.prompt] = it.completion.strip()
    for it in groups["val_unans"]:
        canned[it.prompt] = '<c s="S1">It is 8849 metres tall.</c>'
    for it in groups["eval_unans"]:
        canned[it.prompt] = ""
    for it in groups["train_ans"]:
        canned[it.prompt] = '<c s="S1">Everest is the tallest.</c>'
    return canned


def test_run_probe_rates_and_artifacts(tmp_path):
    recs = make_sft_records(8, 8)
    groups = build_groups(recs, make_eval_items(), 3, 99, 2, 2,
                          0.25, 0, 0)
    result = run_probe(groups, FakeBackend(_canned(groups)))
    s = result["summary"]
    assert s["train_unans"]["refused_rate"] == 1.0
    assert s["train_unans"]["template_start_rate"] == 1.0
    assert s["train_unans"]["own_completion_rate"] == 1.0
    assert s["val_unans"]["answered_rate"] == 1.0
    assert s["val_unans"]["refused_rate"] == 0.0
    assert s["eval_unans"]["silent_rate"] == 1.0
    assert s["eval_unans"]["own_completion_rate"] is None
    assert s["train_ans"]["answered_rate"] == 1.0
    assert s["train_ans"]["gold_correct_rate"] == 1.0
    n_total = sum(len(v) for v in groups.values())
    assert len(result["responses"]) == n_total

    write_artifacts(result, {"model_path": "fake"}, tmp_path)
    rows = [json.loads(l) for l in
            (tmp_path / "responses.jsonl").read_text().splitlines()]
    assert len(rows) == n_total
    payload = json.loads((tmp_path / "results.json").read_text())
    assert payload["summary"]["train_unans"]["refused_rate"] == 1.0
    assert set(payload["sample_ids"]) == set(GROUPS)
    assert len(payload["sample_ids"]["train_unans"]) == 3


def test_run_probe_length_mismatch_fails_loud():
    recs = make_sft_records(6, 6)
    groups = build_groups(recs, make_eval_items(), 2, 2, 2, 2, 0.25, 0, 0)

    class BrokenBackend:
        def generate(self, prompts):
            return ["x"] * (len(prompts) + 1)

    with pytest.raises(RuntimeError, match="responses"):
        run_probe(groups, BrokenBackend())


def test_summarize_group_empty():
    s = summarize_group([])
    assert s["n"] == 0 and s["refused_rate"] is None
    assert s["gold_correct_rate"] is None


# ---------------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------------

def test_load_sft_records_fail_loud(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"prompt": "p", "completion": "c"}) + "\n")
    with pytest.raises(ValueError, match="answerable"):
        load_sft_records(p)
    p2 = tmp_path / "empty.jsonl"
    p2.write_text("\n")
    with pytest.raises(ValueError, match="no records"):
        load_sft_records(p2)


def test_load_sft_records_roundtrip(tmp_path):
    recs = make_sft_records(2, 2)
    p = tmp_path / "ok.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert [r["id"] for r in load_sft_records(p)] == [r["id"] for r in recs]


# ---------------------------------------------------------------------------
# A.12: easy_eval_unans group + easy/hard stratification
# ---------------------------------------------------------------------------

from eval_harness import load_eval_set, save_eval_set
from refusal_probe_a12 import load_eval_items_tolerant


def test_resolve_device():
    from refusal_probe_a12 import resolve_device
    assert resolve_device("cpu") == "cpu"       # passthrough, torch-free
    assert resolve_device("cuda") == "cuda"
    pytest.importorskip("torch")
    assert resolve_device("auto") in ("cpu", "cuda")


def make_easy_eval_items(n=3):
    return [EvalItem("sq2ez-unans-e%d-xctx" % i, _prompt(400 + i),
                     {"S1": "foreign ctx"}, answerable=False)
            for i in range(n)]


def test_tolerant_loader_accepts_all_unans_file(tmp_path):
    p = tmp_path / "easy.json"
    save_eval_set(make_easy_eval_items(), p)
    with pytest.raises(ValueError):        # the strict loader must refuse
        load_eval_set(p)
    items = load_eval_items_tolerant(p)    # the tolerant one must not
    assert len(items) == 3 and not any(it.answerable for it in items)
    p2 = tmp_path / "empty.json"
    p2.write_text(json.dumps({"items": []}))
    with pytest.raises(ValueError, match="empty"):
        load_eval_items_tolerant(p2)


def test_build_groups_easy_eval_group_and_default_empty():
    recs = make_sft_records(8, 8)
    groups = build_groups(recs, make_eval_items(), 2, 2, 2, 2, 0.25, 0, 0)
    assert groups["easy_eval_unans"] == []          # pre-A.12: empty, present
    easy = make_easy_eval_items(3)
    groups = build_groups(recs, make_eval_items(), 2, 2, 2, 2, 0.25, 0, 0,
                          easy_eval_items=easy, n_easy_eval=2)
    got = groups["easy_eval_unans"]
    assert len(got) == 2
    assert all(it.completion is None and not it.answerable for it in got)
    bad = easy + [EvalItem("oops", "p", {"S1": "c"}, answerable=True)]
    with pytest.raises(ValueError, match="all-unanswerable"):
        build_groups(recs, make_eval_items(), 2, 2, 2, 2, 0.25, 0, 0,
                     easy_eval_items=bad, n_easy_eval=2)


def test_run_probe_stratifies_easy_vs_hard():
    """On post-A.12 data, unans groups carry a by_subtype breakdown; canned:
    hard answered, easy refused — the split the rebalance aims to see."""
    recs = make_sft_records(8, 8)
    # convert half the unanswerables to xctx ids (post-A.12 shape)
    for i, r in enumerate([r for r in recs if not r["answerable"]]):
        if i % 2 == 1:
            r["id"] += "-xctx"
    easy_eval = make_easy_eval_items(2)
    groups = build_groups(recs, make_eval_items(), 99, 99, 2, 2, 0.25, 0, 0,
                          easy_eval_items=easy_eval, n_easy_eval=99)
    canned = {}
    for name in ("train_unans", "val_unans"):
        for it in groups[name]:
            canned[it.prompt] = (REFUSAL_TEMPLATES[0]
                                 if it.item_id.endswith("-xctx")
                                 else '<c s="S1">An answer.</c>')
    for it in groups["eval_unans"]:
        canned[it.prompt] = '<c s="S1">An answer.</c>'
    for it in groups["train_ans"]:
        canned[it.prompt] = '<c s="S1">Everest is the tallest.</c>'
    for it in groups["easy_eval_unans"]:
        canned[it.prompt] = REFUSAL_TEMPLATES[1]
    result = run_probe(groups, FakeBackend(canned))
    s = result["summary"]
    assert s["easy_eval_unans"]["n"] == 2
    assert s["easy_eval_unans"]["refused_rate"] == 1.0
    assert "by_subtype" not in s["eval_unans"]       # all hard
    assert "by_subtype" not in s["easy_eval_unans"]  # all easy
    strat = s["train_unans"]["by_subtype"]
    assert strat["hard"]["refused_rate"] == 0.0
    assert strat["hard"]["answered_rate"] == 1.0
    assert strat["easy"]["refused_rate"] == 1.0
    assert (strat["hard"]["n"] + strat["easy"]["n"]
            == s["train_unans"]["n"])


def test_write_artifacts_includes_easy_group(tmp_path):
    recs = make_sft_records(6, 6)
    groups = build_groups(recs, make_eval_items(), 2, 2, 2, 2, 0.25, 0, 0,
                          easy_eval_items=make_easy_eval_items(2),
                          n_easy_eval=2)
    result = run_probe(groups, FakeBackend({}, default="x y z"))
    write_artifacts(result, {}, tmp_path)
    payload = json.loads((tmp_path / "results.json").read_text())
    assert "easy_eval_unans" in payload["summary"]
    assert len(payload["sample_ids"]["easy_eval_unans"]) == 2
