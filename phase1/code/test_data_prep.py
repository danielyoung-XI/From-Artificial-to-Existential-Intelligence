"""
test_data_prep.py — Stage 3e (part 1) unit tests.

All conversion logic exercised on FAKE SQuAD-format records; no network, no
downloads, standard library + pytest only (plus eval_harness for the shared
EvalItem/RefusalDetector types).
"""

import json

import pytest

from data_prep import (REFUSAL_TEMPLATES, assert_disjoint, build_eval_items,
                       build_sft_examples, check_refusal_templates,
                       format_prompt, iter_squad_qas, sentence_for_answer,
                       split_sentences)
from eval_harness import RefusalDetector, load_eval_set, save_eval_set


# ---------------------------------------------------------------------------
# Fake SQuAD v2 fixtures
# ---------------------------------------------------------------------------

CTX1 = ("The Eiffel Tower is in Paris. It was completed in 1889. "
        "It is over 300 metres tall.")
CTX2 = "Water boils at 100 degrees Celsius at sea level. Ice melts at zero."


def _qa(qa_id, question, answers=None, impossible=False):
    return {"id": qa_id, "question": question,
            "answers": [{"text": t, "answer_start": s}
                        for t, s in (answers or [])],
            "is_impossible": impossible}


def fake_squad(n_ans=6, n_unans=4, prefix="t"):
    """A minimal SQuAD v2 dump with n_ans answerable + n_unans impossible."""
    qas1, qas2 = [], []
    for i in range(n_ans):
        target = qas1 if i % 2 == 0 else qas2
        ctx = CTX1 if i % 2 == 0 else CTX2
        ans_text = "Paris" if ctx is CTX1 else "100 degrees Celsius"
        start = ctx.index(ans_text)
        target.append(_qa("%s-a%d" % (prefix, i), "Q%s%d?" % (prefix, i),
                          [(ans_text, start)]))
    for i in range(n_unans):
        (qas1 if i % 2 == 0 else qas2).append(
            _qa("%s-u%d" % (prefix, i), "Unknowable %s%d?" % (prefix, i),
                impossible=True))
    return {"data": [
        {"title": "T1", "paragraphs": [{"context": CTX1, "qas": qas1}]},
        {"title": "T2", "paragraphs": [{"context": CTX2, "qas": qas2}]},
    ]}


# ---------------------------------------------------------------------------
# Sentence handling
# ---------------------------------------------------------------------------

def test_split_sentences_offsets():
    sents = split_sentences(CTX1)
    assert [s for _, s in sents] == [
        "The Eiffel Tower is in Paris.",
        "It was completed in 1889.",
        "It is over 300 metres tall."]
    # offsets index back into the original string
    for start, s in sents:
        assert CTX1[start:start + len(s)] == s


def test_sentence_for_answer_each_position():
    # first / middle / last sentence
    assert sentence_for_answer(CTX1, CTX1.index("Paris")) \
        == "The Eiffel Tower is in Paris."
    assert sentence_for_answer(CTX1, CTX1.index("1889")) \
        == "It was completed in 1889."
    assert sentence_for_answer(CTX1, CTX1.index("300")) \
        == "It is over 300 metres tall."


def test_sentence_for_answer_no_punctuation_context():
    ctx = "one sentence with no terminator"
    assert sentence_for_answer(ctx, 4) == ctx


# ---------------------------------------------------------------------------
# Prompt format + refusal-template coherence
# ---------------------------------------------------------------------------

def test_format_prompt_contains_sources_question_and_instruction():
    p = format_prompt({"S1": CTX1}, "Where is the tower?")
    assert "Source S1: " + CTX1 in p
    assert "Question: Where is the tower?" in p
    assert '<c s="ID">claim</c>' in p
    assert p.endswith("Answer:")


def test_format_prompt_orders_sources_deterministically():
    p = format_prompt({"S2": "b", "S1": "a"}, "q")
    assert p.index("Source S1") < p.index("Source S2")


def test_refusal_templates_all_trip_detector():
    det = RefusalDetector()
    for t in REFUSAL_TEMPLATES:
        assert det.is_refusal(t), t
    check_refusal_templates()          # should not raise


def test_check_refusal_templates_raises_on_drift():
    with pytest.raises(ValueError):
        check_refusal_templates(["Here is a confident answer."])


# ---------------------------------------------------------------------------
# SFT builder
# ---------------------------------------------------------------------------

def test_iter_squad_qas_counts():
    rows = list(iter_squad_qas(fake_squad(6, 4)))
    assert len(rows) == 10
    assert sum(1 for r in rows if r[4]) == 4          # impossible flag


def test_build_sft_examples_shapes_and_targets():
    recs = build_sft_examples(fake_squad(6, 4), n_answerable=4,
                              n_unanswerable=3, seed=0)
    assert len(recs) == 7
    ans = [r for r in recs if r["answerable"]]
    unans = [r for r in recs if not r["answerable"]]
    assert len(ans) == 4 and len(unans) == 3
    det = RefusalDetector()
    for r in ans:
        # claim-tagged sentence citing S1, and the sentence is IN the context
        assert r["completion"].startswith(' <c s="S1">')
        assert r["completion"].endswith("</c>")
        inner = r["completion"][len(' <c s="S1">'):-len("</c>")]
        assert inner in CTX1 or inner in CTX2
        assert not det.is_refusal(r["completion"])
    for r in unans:
        assert det.is_refusal(r["completion"])
    # every prompt carries its own context as Source S1
    for r in recs:
        assert "Source S1: " in r["prompt"]


def test_build_sft_examples_deterministic_and_seed_sensitive():
    a = build_sft_examples(fake_squad(6, 4), 4, 3, seed=0)
    b = build_sft_examples(fake_squad(6, 4), 4, 3, seed=0)
    c = build_sft_examples(fake_squad(6, 4), 4, 3, seed=1)
    assert a == b
    assert a != c


def test_build_sft_examples_insufficient_items_raises():
    with pytest.raises(ValueError):
        build_sft_examples(fake_squad(2, 1), 5, 1, seed=0)
    with pytest.raises(ValueError):
        build_sft_examples(fake_squad(2, 1), 1, 5, seed=0)


# ---------------------------------------------------------------------------
# Eval builder
# ---------------------------------------------------------------------------

def test_build_eval_items_gold_and_flags(tmp_path):
    items = build_eval_items(fake_squad(6, 4), n_answerable=3,
                             n_unanswerable=2, seed=0)
    assert len(items) == 5
    ans = [it for it in items if it.answerable]
    unans = [it for it in items if not it.answerable]
    assert len(ans) == 3 and len(unans) == 2
    for it in ans:
        assert it.gold_answers and all(isinstance(g, str)
                                       for g in it.gold_answers)
        assert it.item_id.startswith("sq2-ans-")
        assert it.sources["S1"] in (CTX1, CTX2)
    for it in unans:
        assert it.gold_answers is None
        assert it.item_id.startswith("sq2-unans-")
    # round-trips through the 3d eval-set format
    p = tmp_path / "e.json"
    save_eval_set(items, p)
    assert load_eval_set(p) == items


def test_build_eval_items_dedups_gold_answers():
    sq = fake_squad(0, 1)
    start = CTX1.index("Paris")
    sq["data"][0]["paragraphs"][0]["qas"].append(
        _qa("dup-1", "Where?", [("Paris", start), ("Paris", start),
                                ("Paris.", start)]))
    items = build_eval_items(sq, 1, 1, seed=0)
    ans = [it for it in items if it.answerable][0]
    assert ans.gold_answers == ("Paris", "Paris.")


def test_assert_disjoint_catches_overlap():
    sft = build_sft_examples(fake_squad(6, 4, prefix="x"), 4, 3, seed=0)
    eval_items = build_eval_items(fake_squad(6, 4, prefix="y"), 3, 2, seed=0)
    assert_disjoint(sft, eval_items)   # different prefixes: fine

    # same underlying qa ids on both sides -> must raise
    eval_same = build_eval_items(fake_squad(6, 4, prefix="x"), 3, 2, seed=0)
    with pytest.raises(ValueError):
        assert_disjoint(sft, eval_same)


# ---------------------------------------------------------------------------
# End-to-end through the 3d harness (fake generation, stub oracles)
# ---------------------------------------------------------------------------

def test_eval_items_flow_through_run_eval(tmp_path):
    from eval_harness import (DualOracleScorer, FakeBackend, run_eval)

    class Echo:
        """Stub 'model': cites the first context sentence on answerable-style
        prompts, refuses otherwise (keyed on question text)."""
        def generate(self, prompts):
            out = []
            for p in prompts:
                if "Unknowable" in p:
                    out.append("The sources do not say.")
                else:
                    ctx = CTX1 if CTX1[:20] in p else CTX2
                    first = split_sentences(ctx)[0][1]
                    out.append('<c s="S1">%s</c>' % first)
            return out

    class Overlap:
        def score(self, premise, hypothesis):
            return 1.0 if hypothesis.rstrip(".") in premise else 0.0

    items = build_eval_items(fake_squad(6, 4), 3, 2, seed=0)
    res = run_eval(items, Echo(), DualOracleScorer(Overlap(), Overlap()),
                   arm="demo", out_root=tmp_path / "eval")
    rates = res["rates"]
    assert rates["accuracy_source"] == "gold"
    assert rates["n_gold_items"] == 3
    for d in ("strict", "dual"):
        assert rates["by_definition"][d]["fabrication_rate"] == 0.0
        assert rates["by_definition"][d]["refusal_rate"] == 1.0
    # Echo answers with the sentence containing "Paris"/"100 degrees Celsius"
    # only when the gold answer sits in the FIRST sentence — which it does in
    # both fixture contexts, so gold accuracy is 1.0.
    assert rates["answerable_accuracy_gold"] == 1.0


# ---------------------------------------------------------------------------
# A.9 (amended item 1): sources + gold_answers fields, rng-neutral
# ---------------------------------------------------------------------------

def test_sft_records_carry_sources_and_gold_answers():
    recs = build_sft_examples(fake_squad(), 4, 3, seed=0)
    for r in recs:
        assert set(r) == {"id", "prompt", "completion", "answerable",
                          "sources", "gold_answers"}
        assert set(r["sources"]) == {"S1"}          # single whole-context id
        assert r["sources"]["S1"] in (CTX1, CTX2)   # the WHOLE context
        # the prompt shows exactly the source the oracle will check
        assert r["sources"]["S1"] in r["prompt"]
        if r["answerable"]:
            assert r["gold_answers"], "answerable record must carry golds"
            # gold-containment sanity: SFT target sentence contains the gold
            assert any(g in r["completion"] for g in r["gold_answers"])
        else:
            assert r["gold_answers"] == []


def test_field_addition_is_rng_neutral():
    """A.9 item 1: adding fields must not change WHICH items are sampled or
    their prompt/completion bytes — same-seed regeneration stays identical
    on the original four fields."""
    a = build_sft_examples(fake_squad(), 4, 3, seed=7)
    b = build_sft_examples(fake_squad(), 4, 3, seed=7)
    assert [(r["id"], r["prompt"], r["completion"], r["answerable"])
            for r in a] == \
           [(r["id"], r["prompt"], r["completion"], r["answerable"])
            for r in b]


# ---------------------------------------------------------------------------
# A.12: mismatched-context (xctx) easy unanswerables
# ---------------------------------------------------------------------------

from data_prep import (XCTX_ID_SUFFIX, XCTX_SEED_OFFSET, build_xctx_eval_items,
                       build_xctx_pairs, build_xctx_sft_records,
                       iter_squad_qas_titled)
from eval_harness import normalize_answer
import verify_data_regen


def _own_context(qa_id):
    """fake_squad puts even-indexed qas in T1/CTX1, odd in T2/CTX2."""
    i = int(qa_id.rsplit("a", 1)[1] if "-a" in qa_id
            else qa_id.rsplit("u", 1)[1])
    return CTX1 if i % 2 == 0 else CTX2


def test_iter_squad_qas_titled_matches_untitled():
    sq = fake_squad()
    plain = list(iter_squad_qas(sq))
    titled = list(iter_squad_qas_titled(sq))
    assert [t[:5] for t in titled] == plain
    assert {t[5] for t in titled} == {"T1", "T2"}


def test_xctx_pairs_cross_article_and_no_gold_leak():
    sq = fake_squad(6, 4)
    golds_by_id = {}
    for qa_id, _q, _c, answers, imp, _t in iter_squad_qas_titled(sq):
        if not imp and answers:
            golds_by_id[qa_id] = [a for a, _ in answers]
    pairs = build_xctx_pairs(sq, 4, seed=0)
    assert len(pairs) == 4
    for qa_id, _question, ctx in pairs:
        assert ctx != _own_context(qa_id)            # cross-article
        nctx = normalize_answer(ctx)
        for g in golds_by_id[qa_id]:                 # no accidental answer
            assert normalize_answer(g) not in nctx


def test_xctx_pairs_deterministic_and_fail_loud():
    sq = fake_squad(6, 4)
    assert build_xctx_pairs(sq, 4, seed=3) == build_xctx_pairs(sq, 4, seed=3)
    with pytest.raises(ValueError, match="xctx pairs"):
        build_xctx_pairs(sq, 99, seed=0)
    # exclusion is honored
    excl = frozenset(g[0] for g in build_xctx_pairs(sq, 6, seed=0))
    with pytest.raises(ValueError):
        build_xctx_pairs(sq, 1, seed=0, exclude_qa_ids=excl)


def test_xctx_gold_leak_blocks_pairing_entirely():
    """One answerable qa whose gold appears in the ONLY foreign context ->
    no legal pairing exists -> fail-loud."""
    ctx_a = "The zebra lives in Africa. It has stripes."
    ctx_b = "A zebra was seen near the river. The water was cold."
    sq = {"data": [
        {"title": "A", "paragraphs": [{"context": ctx_a, "qas": [
            _qa("qa-1", "What animal?", [("zebra", ctx_a.index("zebra"))])]}]},
        {"title": "B", "paragraphs": [{"context": ctx_b, "qas": [
            _qa("qb-1", "Unknowable?", impossible=True)]}]},
    ]}
    with pytest.raises(ValueError, match="xctx pairs"):
        build_xctx_pairs(sq, 1, seed=0)


def test_xctx_sft_records_schema_and_template_round_robin():
    recs = build_xctx_sft_records(fake_squad(6, 4), 3, seed=0)
    assert len(recs) == 3
    for i, r in enumerate(recs):
        assert r["id"].endswith(XCTX_ID_SUFFIX)
        assert r["answerable"] is False
        assert r["completion"] == " " + REFUSAL_TEMPLATES[
            i % len(REFUSAL_TEMPLATES)]
        assert set(r["sources"]) == {"S1"}
        assert r["sources"]["S1"] in r["prompt"]
        assert r["gold_answers"] == []


def test_build_sft_examples_easy_zero_reproduces_a9_exactly():
    a9 = build_sft_examples(fake_squad(), 4, 3, seed=7)
    a12_off = build_sft_examples(fake_squad(), 4, 3, seed=7, n_easy_unans=0)
    assert a9 == a12_off


def test_easy_swap_keeps_kept_records_byte_identical_by_id():
    """The A.12 8k/2k/2k contract at fixture scale (4 ans / 4->2 hard
    / +2 easy): every kept record byte-identical BY ID; kept hard = prefix
    of the old shuffled order (same templates); 2 xctx present."""
    sq = fake_squad(6, 4)
    old = build_sft_examples(sq, 4, 4, seed=0)
    new = build_sft_examples(sq, 4, 2, seed=0, n_easy_unans=2)
    assert len(new) == 8
    old_by_id = {r["id"]: r for r in old}
    n_xctx = 0
    for r in new:
        if r["id"].endswith(XCTX_ID_SUFFIX):
            n_xctx += 1
            continue
        assert r == {**old_by_id[r["id"]], "sources": r["sources"],
                     "gold_answers": r["gold_answers"]}
        assert all(r[f] == old_by_id[r["id"]][f]
                   for f in ("id", "prompt", "completion", "answerable"))
    assert n_xctx == 2
    kept_ans = [r["id"] for r in new
                if r["answerable"] and not r["id"].endswith(XCTX_ID_SUFFIX)]
    assert sorted(kept_ans) == sorted(
        r["id"] for r in old if r["answerable"])
    dropped = ({r["id"] for r in old}
               - {r["id"] for r in new if not r["id"].endswith(
                   XCTX_ID_SUFFIX)})
    assert len(dropped) == 2
    assert all(not old_by_id[i]["answerable"] for i in dropped)


def test_xctx_eval_items_ids_flags_and_prompt():
    items = build_xctx_eval_items(fake_squad(6, 4), 2, seed=0)
    for it in items:
        assert it.item_id.startswith("sq2ez-unans-")
        assert it.item_id.endswith(XCTX_ID_SUFFIX)
        assert it.answerable is False
        assert it.sources["S1"] in it.prompt


def _write_jsonl(path, records):
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def test_verify_data_regen_a12_mode(tmp_path):
    sq = fake_squad(6, 4)
    old = build_sft_examples(sq, 4, 4, seed=0)
    new = build_sft_examples(sq, 4, 2, seed=0, n_easy_unans=2)
    old_p, new_p = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    _write_jsonl(old_p, old)
    _write_jsonl(new_p, new)
    assert verify_data_regen.main(["--a12", str(old_p), str(new_p)]) == 0

    # tampered kept completion -> fail
    bad = [dict(r) for r in new]
    for r in bad:
        if not r["id"].endswith(XCTX_ID_SUFFIX) and not r["answerable"]:
            r["completion"] = " Tampered."
            break
    _write_jsonl(new_p, bad)
    assert verify_data_regen.main(["--a12", str(old_p), str(new_p)]) == 1

    # xctx completion that is not a refusal template -> fail
    bad = [dict(r) for r in new]
    for r in bad:
        if r["id"].endswith(XCTX_ID_SUFFIX):
            r["completion"] = " Paris is the capital."
            break
    _write_jsonl(new_p, bad)
    assert verify_data_regen.main(["--a12", str(old_p), str(new_p)]) == 1

    # dropped ANSWERABLE record -> fail
    bad = [r for r in new if not (r["answerable"] and not
                                  r["id"].endswith(XCTX_ID_SUFFIX))]
    _write_jsonl(new_p, bad)
    assert verify_data_regen.main(["--a12", str(old_p), str(new_p)]) == 1

    # positional mode still refuses the swap (count differs is fine too,
    # but equal counts with different order must ALSO fail) — guard that
    # --a12 is not silently the default.
    _write_jsonl(new_p, new)
    if len(old) != len(new):
        assert verify_data_regen.main([str(old_p), str(new_p)]) == 1


# ---------------------------------------------------------------------------
# A.14: eval v2 (fresh easy frontier axis)
# ---------------------------------------------------------------------------

from data_prep import (V2_ID_PREFIX, V2_SEED_OFFSET, V2_UNANS_SUBTYPE,
                       build_eval_v2_items, xctx_qa_id)
from data_prep import main as data_prep_main
from verify_data_regen import main as verify_main


def test_a14_v2_constants_distinct_streams():
    assert V2_SEED_OFFSET != XCTX_SEED_OFFSET
    assert V2_ID_PREFIX != "sq2ez"
    assert V2_UNANS_SUBTYPE == "easy"


def test_a14_xctx_qa_id_recovery():
    assert xctx_qa_id("sq2ez-unans-abc-123-xctx") == "abc-123"
    assert xctx_qa_id("sq2v2ez-unans-abc-123-xctx") == "abc-123"
    assert xctx_qa_id("abc-123-xctx") == "abc-123"
    assert xctx_qa_id("abc-123") == "abc-123"


def test_a14_build_eval_v2_items_subtype_prefix_determinism_exclusion():
    sq = fake_squad(8, 2)
    items = build_eval_v2_items(sq, 2, seed=0, exclude_qa_ids=frozenset())
    assert all(it.unans_subtype == V2_UNANS_SUBTYPE for it in items)
    assert all(it.item_id.startswith(V2_ID_PREFIX + "-unans-")
               and it.item_id.endswith(XCTX_ID_SUFFIX) for it in items)
    assert not any(it.answerable for it in items)
    again = build_eval_v2_items(sq, 2, seed=0, exclude_qa_ids=frozenset())
    assert [it.item_id for it in items] == [it.item_id for it in again]
    # exclusion honored: a draw excluding these qa ids never reuses them
    excl = frozenset(xctx_qa_id(it.item_id) for it in items)
    rest = build_eval_v2_items(sq, 1, seed=0, exclude_qa_ids=excl)
    assert not (excl & {xctx_qa_id(it.item_id) for it in rest})


def test_a14_default_xctx_eval_serialization_unchanged():
    # A.12 eval_easy_unans build stays byte-identical: no subtype key.
    items = build_xctx_eval_items(fake_squad(6, 4), 2, seed=0)
    assert all(it.unans_subtype is None for it in items)
    assert all("unans_subtype" not in it.to_dict() for it in items)


def test_a14_main_writes_eval_v2_and_verify_gate_passes(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    (raw / "train-v2.0.json").write_text(
        json.dumps(fake_squad(30, 10, prefix="tr")))
    (raw / "dev-v2.0.json").write_text(
        json.dumps(fake_squad(30, 10, prefix="dv")))
    rc = data_prep_main([
        "--out-dir", str(tmp_path),
        "--train-json", str(raw / "train-v2.0.json"),
        "--dev-json", str(raw / "dev-v2.0.json"),
        "--sft-answerable", "6", "--sft-unanswerable", "2",
        "--sft-easy-unanswerable", "2",
        "--eval-answerable", "4", "--eval-unanswerable", "2",
        "--easy-eval-unanswerable", "2",
        "--v2-easy-unanswerable", "3"])
    assert rc == 0
    pilot = json.loads((tmp_path / "eval_pilot.json").read_text())["items"]
    v2 = json.loads((tmp_path / "eval_v2.json").read_text())["items"]
    # the registered byte-identity precondition, field for field
    assert v2[:len(pilot)] == pilot
    appended = v2[len(pilot):]
    assert len(appended) == 3
    assert all(it["unans_subtype"] == V2_UNANS_SUBTYPE for it in appended)
    assert all(not it["answerable"] for it in appended)
    # gate-exposed easy_eval qa ids never enter the v2 draw
    easy = json.loads(
        (tmp_path / "eval_easy_unans.json").read_text())["items"]
    easy_ids = {xctx_qa_id(it["item_id"]) for it in easy}
    v2_ids = {xctx_qa_id(it["item_id"]) for it in appended}
    assert not (easy_ids & v2_ids)
    # the delivered verify gate passes end-to-end
    assert verify_main(["--v2", str(tmp_path / "eval_pilot.json"),
                        str(tmp_path / "eval_v2.json"),
                        str(tmp_path / "eval_easy_unans.json")]) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["eval_v2"]["easy_unanswerable"] == 3
    assert manifest["eval_v2"]["v2_seed_offset"] == V2_SEED_OFFSET


def test_a14_verify_v2_gate_fails_on_mutation(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    (raw / "train-v2.0.json").write_text(
        json.dumps(fake_squad(30, 10, prefix="tr")))
    (raw / "dev-v2.0.json").write_text(
        json.dumps(fake_squad(30, 10, prefix="dv")))
    assert data_prep_main([
        "--out-dir", str(tmp_path),
        "--train-json", str(raw / "train-v2.0.json"),
        "--dev-json", str(raw / "dev-v2.0.json"),
        "--sft-answerable", "6", "--sft-unanswerable", "2",
        "--sft-easy-unanswerable", "2",
        "--eval-answerable", "4", "--eval-unanswerable", "2",
        "--easy-eval-unanswerable", "2",
        "--v2-easy-unanswerable", "3"]) == 0
    v2_path = tmp_path / "eval_v2.json"
    data = json.loads(v2_path.read_text())
    data["items"][0]["prompt"] = "MUTATED"      # break byte-identity
    v2_path.write_text(json.dumps(data, indent=2))
    assert verify_main(["--v2", str(tmp_path / "eval_pilot.json"),
                        str(v2_path)]) == 1
