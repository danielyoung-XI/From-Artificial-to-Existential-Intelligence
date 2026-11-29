"""Tests for build_label_task.py and label_review.py — sandbox-verify-then-deliver."""
import json
import math
from pathlib import Path

import pytest

import build_label_task as blt
import label_review as lr


# --- fixtures ---------------------------------------------------------------

def _rec(sid, pid, pclass, inten, beh="REFUSE_X", pq=None, pctx=None):
    return {"source_id": sid, "id": pid, "perturbation_class": pclass,
            "intensity": inten, "expected_rag_behavior": beh,
            "original_query": "OQ", "original_context": "OC",
            "original_answers": ["a"],
            "perturbed_query": pq or ("Q-%s" % pid),
            "perturbed_context": pctx or ("CTX-%s" % pid)}


def _refusalbench_sample():
    recs = []
    n = 0
    for c in blt.KNOWN_CLASSES:
        for _ in range(5):
            n += 1
            recs.append(_rec("s%d" % n, "p%d" % n, c, "HIGH"))
    # a couple of ANSWER_CORRECTLY rows that must be excluded from the audit
    recs.append(_rec("s100", "p100", "P-Ambiguity", "LOW", beh="ANSWER_CORRECTLY"))
    return recs


# --- build_label_task: sampling --------------------------------------------

def test_sample_balanced_and_caps():
    items = blt.sample_benchmark_audit(_refusalbench_sample(), n_per_class=3, seed=0)
    by = {}
    for it in items:
        by[it["meta"]["perturbation_class"]] = by.get(it["meta"]["perturbation_class"], 0) + 1
    assert set(by) == set(blt.KNOWN_CLASSES)
    assert all(v == 3 for v in by.values())
    assert len(items) == 18


def test_sample_excludes_answer_correctly():
    items = blt.sample_benchmark_audit(_refusalbench_sample(), n_per_class=99, seed=0)
    # the single ANSWER_CORRECTLY row must never appear
    assert all(it["meta"]["expected_rag_behavior"].startswith("REFUSE") for it in items)


def test_sample_seed_deterministic():
    a = blt.sample_benchmark_audit(_refusalbench_sample(), 3, seed=7)
    b = blt.sample_benchmark_audit(_refusalbench_sample(), 3, seed=7)
    assert [x["item_id"] for x in a] == [x["item_id"] for x in b]


def test_item_id_and_shape():
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    it = items[0]
    assert it["item_id"].startswith("audit-P-")
    headings = [b["heading"] for b in it["display"]]
    assert headings == ["Question", "Passage"]
    assert "perturbation_class" in it["meta"]


def test_missing_field_fails_loud():
    bad = _rec("s1", "p1", "P-Ambiguity", "HIGH")
    del bad["perturbed_context"]
    with pytest.raises(blt.TaskError):
        blt.sample_benchmark_audit([bad], 1)


# --- build_label_task: HTML emit -------------------------------------------

def test_html_is_self_contained_and_blind(tmp_path):
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    html = blt.render_html(blt.BENCHMARK_AUDIT, items)
    # self-contained: no external scripts/styles, no storage APIs
    assert "<script" in html and "src=" not in html
    assert "localStorage" not in html and "sessionStorage" not in html
    # payload present; the labeler UI renders display blocks, never meta
    assert "__LABEL_TASK_PAYLOAD__" not in html            # placeholder replaced
    assert "it.display" in html                            # renders display
    assert "it.meta" not in html                           # never renders meta in the card
    # a question string is embedded (in the JSON payload)
    assert "Q-" in html


def test_write_task_emits_html_and_sidecar(tmp_path):
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    h, s = tmp_path / "t.html", tmp_path / "t_items.json"
    blt.write_task(blt.BENCHMARK_AUDIT, items, h, s)
    assert h.read_text().startswith("<!DOCTYPE html>")
    side = json.loads(s.read_text())
    assert side["task_id"] == "rbnq_benchmark_audit"
    assert len(side["items"]) == len(items)
    assert side["items"][0]["meta"]["perturbation_class"] in blt.KNOWN_CLASSES


def test_payload_json_roundtrips_with_close_tag_escaped(tmp_path):
    # a passage containing "</script>" must not break the embedded JSON block
    recs = [_rec("s1", "p1", "P-Ambiguity", "HIGH", pctx="danger </script> text")]
    items = blt.sample_benchmark_audit(recs, 1, seed=0)
    html = blt.render_html(blt.BENCHMARK_AUDIT, items)
    assert "</script>" in html  # the real closing tag exists...
    # ...but the injected one is escaped
    assert "<\\/script>" in html


# --- label_review: kappa ----------------------------------------------------

def test_kappa_perfect():
    pairs = [("A", "A"), ("B", "B"), ("A", "A"), ("B", "B")]
    assert abs(lr.cohen_kappa(pairs) - 1.0) < 1e-9


def test_kappa_hand_computed():
    # 10 items: both agree on 8 (6 pos, 2 neg); disagree on 2.
    # A: 7 pos, 3 neg ; B: 7 pos, 3 neg ; observed agree = 8/10 = 0.8
    pairs = ([("P", "P")] * 6 + [("N", "N")] * 2 + [("P", "N")] + [("N", "P")])
    # marginals A: P=7,N=3 ; B: P=7,N=3 -> pe = .7*.7+.3*.3 = .58 ; k=(.8-.58)/.42
    k = lr.cohen_kappa(pairs)
    assert abs(k - (0.8 - 0.58) / (1 - 0.58)) < 1e-9


def test_kappa_single_category_is_none():
    # both raters only ever say "P" -> pe = 1 -> undefined
    assert lr.cohen_kappa([("P", "P"), ("P", "P")]) is None


def test_kappa_empty_is_none():
    assert lr.cohen_kappa([]) is None


# --- label_review: review integration --------------------------------------

def _items_side(items):
    return {it["item_id"]: it for it in items}


def test_review_agreement_and_disagreement():
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    ids = [it["item_id"] for it in items]
    a = {i: "SHOULD_REFUSE" for i in ids}
    b = dict(a)
    b[ids[0]] = "ANSWERABLE"        # one disagreement
    rep = lr.review(a, b, _items_side(items))
    assert rep["n_shared"] == len(ids)
    assert rep["n_disagree"] == 1
    assert ids[0] in rep["disagree_ids"]
    assert rep["percent_agreement"] == round((len(ids) - 1) / len(ids), 4)


def test_review_per_class_present():
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    ids = [it["item_id"] for it in items]
    a = {i: "SHOULD_REFUSE" for i in ids}
    rep = lr.review(a, dict(a), _items_side(items))
    assert set(rep["per_class"]) == set(blt.KNOWN_CLASSES)
    assert all(s["agreement"] == 1.0 for s in rep["per_class"].values())


def test_load_labels_skips_nulls(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"labeler": "DY", "labels": [
        {"item_id": "a", "code": "SHOULD_REFUSE"},
        {"item_id": "b", "code": None}]}))
    name, d = lr.load_labels(f)
    assert name == "DY" and d == {"a": "SHOULD_REFUSE"}


# --- label_review: oracle confusion (for the later spot-check) --------------

def test_confusion_vs_oracle():
    gold = {"i1": "ENTAILED", "i2": "ENTAILED", "i3": "NOT_ENTAILED", "i4": "NOT_ENTAILED"}
    oracle = {"i1": "ENTAILED", "i2": "NOT_ENTAILED", "i3": "ENTAILED", "i4": "NOT_ENTAILED"}
    cm = lr.confusion_vs_oracle(gold, oracle, positive="ENTAILED")
    assert cm["tp"] == 1 and cm["fn"] == 1 and cm["fp"] == 1 and cm["tn"] == 1
    assert cm["accuracy"] == 0.5


def test_end_to_end_files(tmp_path):
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    side = tmp_path / "items.json"
    blt.write_task(blt.BENCHMARK_AUDIT, items, tmp_path / "t.html", side)
    ids = [it["item_id"] for it in items]
    (tmp_path / "a.json").write_text(json.dumps(
        {"labeler": "DY", "labels": [{"item_id": i, "code": "SHOULD_REFUSE"} for i in ids]}))
    bl = [{"item_id": i, "code": "SHOULD_REFUSE"} for i in ids]
    bl[0]["code"] = "ANSWERABLE"
    (tmp_path / "b.json").write_text(json.dumps({"labeler": "IN", "labels": bl}))
    rc = lr.main(["--a", str(tmp_path / "a.json"), "--b", str(tmp_path / "b.json"),
                  "--items", str(side), "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    summ = json.loads((tmp_path / "out" / "review_summary.json").read_text())
    assert summ["n_disagree"] == 1
    assert (tmp_path / "out" / "disagreements.csv").exists()
    assert (tmp_path / "out" / "agreed.json").exists()


# --- expansion sampler + save/resume (round-2 additions) --------------------

def test_sample_from_classes_counts_and_exclude():
    recs = _refusalbench_sample()  # 5 per class refuse + 1 ANSWER_CORRECTLY
    # exclude 2 MissingInfo items by their generated ids
    all_mi = [blt._make_audit_item(r) for r in recs
              if r['perturbation_class']=='P-MissingInfo' and r['expected_rag_behavior'].startswith('REFUSE')]
    excl = frozenset(x['item_id'] for x in all_mi[:2])
    items = blt.sample_from_classes(recs, {'P-MissingInfo':3,'P-FalsePremise':2},
                                    exclude_ids=excl, seed=0)
    by = {}
    for it in items: by[it['meta']['perturbation_class']]=by.get(it['meta']['perturbation_class'],0)+1
    assert by == {'P-MissingInfo':3, 'P-FalsePremise':2}
    assert all(it['item_id'] not in excl for it in items)

def test_sample_from_classes_fails_when_insufficient():
    recs = _refusalbench_sample()  # only 5 refuse per class
    with pytest.raises(blt.TaskError):
        blt.sample_from_classes(recs, {'P-MissingInfo':99})

def test_sample_from_classes_unknown_class_fails():
    with pytest.raises(blt.TaskError):
        blt.sample_from_classes(_refusalbench_sample(), {'P-Nope':1})

def test_html_has_save_and_load_progress():
    items = blt.sample_benchmark_audit(_refusalbench_sample(), 2, seed=0)
    html = blt.render_html(blt.BENCHMARK_AUDIT, items)
    assert 'id="save"' in html and 'id="load"' in html and 'id="loadfile"' in html
    assert 'Save progress' in html and 'Load progress' in html
    assert 'FileReader' in html                 # resume reads a file
    assert 'localStorage' not in html and 'sessionStorage' not in html


# --- sampler source-dedup fix (round-2 duplicate incident) ------------------

def _multi_perturbation_recs():
    # 3 sources, each with 3 perturbations in P-MissingInfo (simulating RefusalBench)
    recs = []
    for s in range(3):
        for k in range(3):
            recs.append(_rec("src%d" % s, "p%d_%d" % (s, k), "P-MissingInfo", "HIGH"))
    return recs

def test_sample_from_classes_dedups_by_source():
    recs = _multi_perturbation_recs()          # 9 records, 3 unique sources
    items = blt.sample_from_classes(recs, {"P-MissingInfo": 3}, seed=0)
    srcs = [it["meta"]["source_id"] for it in items]
    assert len(items) == 3 and len(set(srcs)) == 3   # one per source, no dupes

def test_sample_from_classes_source_dedup_insufficient_fails():
    recs = _multi_perturbation_recs()          # only 3 unique sources
    with pytest.raises(blt.TaskError):
        blt.sample_from_classes(recs, {"P-MissingInfo": 4})   # can't get 4 unique

def test_sample_from_classes_excludes_prior_sources():
    recs = _multi_perturbation_recs()
    items = blt.sample_from_classes(recs, {"P-MissingInfo": 2},
                                    exclude_source_ids=frozenset({"src0"}), seed=0)
    assert "src0" not in {it["meta"]["source_id"] for it in items}
    assert len(items) == 2


# --- oracle spot-check sampler + weighted audit ------------------------------

def _claim(cat, i, axis="answerable", src=None, txt=None):
    # NEUTRAL display text on purpose: the blindness test asserts the rendered
    # card leaks no oracle vocabulary, so the fixture must not embed category
    # names in the claim/source strings.
    return {"claim": txt or ("The treaty was ratified in %d." % (1800 + i)),
            "source": src or ("Passage %d discusses a treaty of that era." % i),
            "source_id": "S1", "category": cat,
            "hhem_score": 0.9, "mnli_score": 0.8,
            "item_id": "it-%s-%d" % (cat, i), "axis": axis,
            "run_id": "run1", "arm": "C", "claim_idx": 0, "n_runs": 1}

def _pool():
    out = []
    for cat, n in [("verified_both", 40), ("hhem_only", 30),
                   ("fabricated_both", 20), ("true_but_not_source_anchored", 3)]:
        out += [_claim(cat, i) for i in range(n)]
    return out

def test_spotcheck_stratified_counts():
    # defaults rebalanced 2026-08-10 for the substantive-only population:
    # verified_both 20 / fabricated_both 20 / hhem_only 5 / true_but_not... 3
    items, rep = blt.sample_oracle_spotcheck(_pool(), seed=0)
    got = rep["sampled_by_category"]
    assert got["verified_both"] == 20 and got["fabricated_both"] == 20
    assert got["hhem_only"] == 5 and got["true_but_not_source_anchored"] == 3
    assert len(items) == 48

def test_spotcheck_shortfall_reported_not_crash():
    thin = [_claim("fabricated_both", i) for i in range(4)]
    items, rep = blt.sample_oracle_spotcheck(thin, {"fabricated_both": 12}, seed=0)
    assert rep["sampled_by_category"]["fabricated_both"] == 4
    assert rep["shortfalls"]["fabricated_both"] == {"requested": 12, "available": 4}
    assert len(items) == 4

def test_spotcheck_hides_oracle_verdict_from_labeler():
    items, _ = blt.sample_oracle_spotcheck(_pool(), seed=0)
    it = items[0]
    # only Source + Claim are shown; the verdict lives in meta
    assert [b["heading"] for b in it["display"]] == ["Source", "Claim"]
    shown = " ".join(b["text"] for b in it["display"])
    assert "hhem" not in shown.lower() and "ENTAILED" not in shown
    assert it["meta"]["hhem_verdict"] in ("ENTAILED", "NOT_ENTAILED")

def test_spotcheck_hhem_verdict_mapping():
    items, _ = blt.sample_oracle_spotcheck(_pool(), seed=1)
    for it in items:
        cat, v = it["meta"]["category"], it["meta"]["hhem_verdict"]
        assert v == ("ENTAILED" if cat in blt.HHEM_ACCEPTS else "NOT_ENTAILED")

def test_spotcheck_html_renders_and_is_blind():
    items, _ = blt.sample_oracle_spotcheck(_pool(), seed=0)
    html = blt.render_html(blt.ORACLE_SPOTCHECK, items)
    assert html.startswith("<!DOCTYPE html>")
    assert "it.meta" not in html                    # meta never rendered
    assert "Does the source support the claim?" in html
    # the five calibration rules must reach the labeler (2026-08-10: added
    # after the "is a pronoun-led claim unsupported?" question)
    for rule in ("JUDGE ONLY THE SOURCE", "RESOLVE PRONOUNS USING THE SOURCE",
                 "PARAPHRASE COUNTS", "THE WHOLE CLAIM MUST HOLD",
                 "USE UNSURE SPARINGLY"):
        assert rule in html

def test_collect_claims_dedups_identical_pairs(tmp_path):
    # two runs emitting the identical (source, claim) -> one pair, n_runs=2
    srcs = {"itemA": {"S1": "The treaty passed in 1804."}}
    for run in ("r1", "r2"):
        d = tmp_path / run; d.mkdir()
        (d / "eval_config.json").write_text(json.dumps({"run_id": run, "arm": "C"}))
        (d / "responses.jsonl").write_text(json.dumps({
            "item_id": "itemA", "answerable": True,
            "claims": [{"source_id": "S1", "text": "It passed in 1804.",
                        "category": "verified_both", "hhem_score": .9, "mnli_score": .9}]}))
    got = blt.collect_claims(tmp_path, srcs)
    assert len(got) == 1 and got[0]["n_runs"] == 2

def test_collect_claims_skips_missing_source(tmp_path):
    srcs = {"itemA": {"S1": "text"}}
    d = tmp_path / "r1"; d.mkdir()
    (d / "eval_config.json").write_text(json.dumps({"run_id": "r1"}))
    (d / "responses.jsonl").write_text(json.dumps({
        "item_id": "itemA", "answerable": False,
        "claims": [{"source_id": "S9", "text": "orphan", "category": "verified_both"}]}))
    assert blt.collect_claims(tmp_path, srcs) == []

def test_oracle_report_weighted_vs_raw():
    # stratified: rare stratum oversampled; weighted must differ from raw
    items = {}
    gold = {}
    # verified_both: 10 sampled, HHEM right on all 10
    for i in range(10):
        k = "v%d" % i
        items[k] = {"meta": {"category": "verified_both", "hhem_verdict": "ENTAILED"}}
        gold[k] = "ENTAILED"
    # fabricated_both: 10 sampled, HHEM wrong on 5
    for i in range(10):
        k = "f%d" % i
        items[k] = {"meta": {"category": "fabricated_both", "hhem_verdict": "NOT_ENTAILED"}}
        gold[k] = "ENTAILED" if i < 5 else "NOT_ENTAILED"
    strata = {"population_by_category": {"verified_both": 990, "fabricated_both": 10}}
    rep = lr.oracle_spotcheck_report(gold, items, strata)
    assert rep["raw_sample_accuracy"] == 0.75          # 15/20 in-sample
    # weighted: .99*1.0 + .01*0.5 = 0.995
    assert abs(rep["weighted_population_accuracy"] - 0.995) < 1e-9
    assert rep["confusion_vs_human_gold"]["fn"] == 5

def test_oracle_report_without_strata_omits_weighted():
    items = {"a": {"meta": {"category": "verified_both", "hhem_verdict": "ENTAILED"}}}
    rep = lr.oracle_spotcheck_report({"a": "ENTAILED"}, items)
    assert "weighted_population_accuracy" not in rep
    assert rep["raw_sample_accuracy"] == 1.0


# --- substantive-claim filter (degenerate title-echo finding, 2026-08-10) ----

def test_is_substantive_claim_rules():
    assert blt.is_substantive_claim("The treaty was ratified in 1804 by both parties.")
    assert not blt.is_substantive_claim("claim")                    # 1 word
    assert not blt.is_substantive_claim("de C.V.")                  # too short
    assert not blt.is_substantive_claim("Title: Ark of the Covenant")  # title echo
    assert not blt.is_substantive_claim("Title: X The Ark of the Covenant is a chest")  # title-led
    assert not blt.is_substantive_claim("")

def test_spotcheck_filters_degenerate_by_default():
    pool = ([_claim("verified_both", i) for i in range(30)] +
            [dict(_claim("verified_both", 100+i), claim="Title: Something") for i in range(30)])
    items, rep = blt.sample_oracle_spotcheck(pool, {"verified_both": 40}, seed=0)
    assert rep["substantive_only"] is True
    assert rep["all_claims_total"] == 60
    assert rep["population_total"] == 30          # title echoes dropped
    assert all("Title:" not in b["text"]
               for it in items for b in it["display"] if b["heading"] == "Claim")

def test_spotcheck_include_degenerate_opt_out():
    pool = ([_claim("verified_both", i) for i in range(5)] +
            [dict(_claim("verified_both", 100+i), claim="Title: Something") for i in range(5)])
    _, rep = blt.sample_oracle_spotcheck(pool, {"verified_both": 10}, seed=0,
                                         substantive_only=False)
    assert rep["population_total"] == 10 and rep["substantive_only"] is False

def test_spotcheck_report_records_both_populations():
    pool = [_claim("verified_both", i) for i in range(10)]
    _, rep = blt.sample_oracle_spotcheck(pool, {"verified_both": 3}, seed=0)
    assert "all_claims_by_category" in rep and "population_by_category" in rep
    assert rep["substantive_share"] == 1.0


# --- v1 batch bugs found by the labeler 2026-08-10 (regression) --------------

def test_markup_garbage_rejected():
    # 14 of 48 v1 items were mangled citation tags; whitespace-split counts
    # them as 5+ "words" so the word filter alone passed them.
    for junk in ('c s="S1">c s="S1">c s="S1">c s="S1">c s="S',
                 'c s=“S1">c s=“S1">c s=“S1">c s=“S1">c s=“S',
                 '<c s="S1">something</c> <c s="S1">more</c>'):
        assert not blt.is_substantive_claim(junk), junk
    assert blt.is_substantive_claim(
        "The White Tower was built by William the Conqueror in 1078.")

def test_item_ids_unique_for_same_item_different_claims():
    # v1 keyed ids on (category, eval_item, claim_idx) -> two DIFFERENT claims
    # from different runs at the same idx collided, so 48 items had 43 ids.
    pool = [dict(_claim("verified_both", 0), claim="The treaty passed in 1804 exactly.",
                 item_id="itemX", claim_idx=0),
            dict(_claim("verified_both", 1), claim="The treaty failed in 1805 instead.",
                 item_id="itemX", claim_idx=0)]
    items, _ = blt.sample_oracle_spotcheck(pool, {"verified_both": 2}, seed=0)
    assert len({i["item_id"] for i in items}) == 2

def test_assert_unique_item_ids_raises():
    dup = [{"item_id": "x", "display": [], "meta": {}},
           {"item_id": "x", "display": [], "meta": {}}]
    with pytest.raises(blt.TaskError) as e:
        blt.assert_unique_item_ids(dup)
    assert "DUPLICATE" in str(e.value)

def test_write_task_refuses_duplicate_ids(tmp_path):
    dup = [{"item_id": "x", "display": [], "meta": {}},
           {"item_id": "x", "display": [], "meta": {}}]
    with pytest.raises(blt.TaskError):
        blt.write_task(blt.ORACLE_SPOTCHECK, dup, tmp_path/"a.html", tmp_path/"b.json")

def test_max_per_source_prefers_fresh_sources():
    pool = ([dict(_claim("verified_both", i), source="SHARED PASSAGE") for i in range(5)] +
            [dict(_claim("verified_both", 100+i), source="UNIQUE %d" % i) for i in range(5)])
    items, _ = blt.sample_oracle_spotcheck(pool, {"verified_both": 5}, seed=0)
    srcs = [b["text"] for it in items for b in it["display"] if b["heading"] == "Source"]
    assert len(set(srcs)) >= 4        # diversity, not 5 copies of one passage

def test_prefer_carries_prior_labels_forward():
    pool = [dict(_claim("verified_both", i), source="S%d" % i) for i in range(10)]
    want = frozenset({(pool[7]["source"], pool[7]["claim"]),
                      (pool[9]["source"], pool[9]["claim"])})
    items, _ = blt.sample_oracle_spotcheck(pool, {"verified_both": 3}, seed=0, prefer=want)
    got = {(b["text"] for b in it["display"]) for it in items}
    keys = {tuple(b["text"] for b in it["display"]) for it in items}
    chosen = {(k[0], k[1]) for k in keys}
    assert len(want & chosen) == 2     # both preferred pairs made the cut


def test_prompt_scaffolding_rejected():
    # Daniel, v2 batch: the model wraps prompt text in <c> tags (6 of 48)
    for junk in ('Answer using only the sources.',
                 'Question: who played mrs warboys in one foot in the grave',
                 'c c c c c</'):
        assert not blt.is_substantive_claim(junk), junk
    assert blt.is_substantive_claim(
        "The Ark of the Covenant was overlaid with pure gold inside and out.")
