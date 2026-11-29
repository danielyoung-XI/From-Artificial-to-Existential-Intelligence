"""
test_calibration_set.py — Stage 3e part 2 tests.

All CPU / stdlib: fake SQuAD records, stub entailment models. Covers pair
construction (construction-defined labels), the rephrase worksheet, the
blind dual-labeling workflow (blindness gates, Cohen's kappa, adjudication),
scoring, and the summary/confusion artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from calibration_set import (
    CLASS_ADDED_FALSE, CLASS_ADDED_TRUE, CLASS_NOT_ENTAILED, CLASS_REPHRASED,
    CLASS_VERBATIM, CLASSES, DEFAULT_COUNTS, LABEL_ENTAILED,
    LABEL_NOT_ENTAILED, CalibrationPair, build_all_pairs, build_squad_pairs,
    cohens_kappa, disagreements, finalize_labels, load_labels, load_pairs,
    main, merge_rephrasings, negate_copula, niche_pairs, pairs_needing_labels,
    proper_nouns, save_pairs, score_pairs, summarize, write_adjudication_template,
    write_labeling_sheet, write_rephrase_worksheet, write_score_artifacts)
from eval_harness import CATEGORIES


# ---------------------------------------------------------------------------
# Fake SQuAD corpus (structure matches iter_squad_qas expectations)
# ---------------------------------------------------------------------------

_TOPICS = [
    ("Alphaville", ["The town of {N} was founded in {Y} by river settlers.",
                    "Granite from the {N} quarry of Karn{J} is its main export.",
                    "The {N} museum was opened by Mayor Voss{J} for the town.",
                    "A rail spur is connected from {N} to the quarry."]),
    ("Betapolis", ["{N} is located on the delta of the Miron{J} river.",
                   "The {N} regatta is hosted on the delta each June.",
                   "The {N} cathedral was completed in {Y} after ninety years.",
                   "The {N} harbor is dredged every spring by the port."]),
    ("Gammaton", ["{N} grew around a copper smelter built in {Y}.",
                  "The {N} chimney is the tallest structure in the county.",
                  "Ore near {N} was exhausted by {Y} and imports began.",
                  "The {N} works whistle is sounded at noon on Saturdays."]),
    ("Deltaburg", ["{N} maintains the oldest ferry charter in the region.",
                   "The {N} charter was granted by the crown in {Y}.",
                   "Ferry tolls at {N} are set by the council each autumn.",
                   "A footbridge at {N} was added beside the crossing."]),
]


def _fake_squad(n_copies: int = 40) -> dict:
    """Enough distinct contexts for the default counts. Every SENTENCE is
    unique across copies (the copy-indexed town name appears in each), so a
    sentence sampled from one context can never occur inside another —
    needed for the exclusion test."""
    articles = []
    for i in range(n_copies):
        for k, (name, sents) in enumerate(_TOPICS):
            town = "%s%d" % (name, i)
            ctx = " ".join(s.format(N=town, Y=str(1500 + 10 * i + k),
                                    J=str(i)) for s in sents)
            articles.append({
                "title": town,
                "paragraphs": [{
                    "context": ctx,
                    "qas": [{"id": "q-%s-%d" % (name, i),
                             "question": "When was it founded?",
                             "answers": [{"text": "x", "answer_start": 0}],
                             "is_impossible": False}],
                }]})
    return {"data": articles}


SMALL_COUNTS = {CLASS_VERBATIM: 3, CLASS_REPHRASED: 3,
                CLASS_NOT_ENTAILED: 4, CLASS_ADDED_TRUE: 2,
                CLASS_ADDED_FALSE: 2}


class ScriptedModel:
    """EntailmentModel stub returning a fixed score per hypothesis text
    (default when unlisted)."""

    def __init__(self, default: float, overrides=None):
        self.default = default
        self.overrides = overrides or {}

    def score(self, premise: str, hypothesis: str) -> float:
        return self.overrides.get(hypothesis, self.default)


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------

def test_negate_copula_basic():
    assert negate_copula("The chimney is the tallest structure.") == \
        "The chimney is not the tallest structure."


def test_negate_copula_skips_existing_negation_and_no_copula():
    assert negate_copula("The ore is not local.") is None
    assert negate_copula("Tolls rose each autumn.") is None


def test_proper_nouns_excludes_sentence_initial():
    nouns = proper_nouns("Granite from the Karn quarry reached Betapolis.")
    assert "Karn" in nouns and "Betapolis" in nouns
    assert "Granite" not in nouns


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------

def test_build_counts_and_construction_labels():
    pairs = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=0)
    by_class = {k: [p for p in pairs if p.klass == k] for k in CLASSES}
    for k, n in SMALL_COUNTS.items():
        assert len(by_class[k]) == n, k
    # construction-defined labels are set; rephrased pending
    for p in by_class[CLASS_VERBATIM]:
        assert p.label == LABEL_ENTAILED and p.label_source == "construction"
        assert p.hypothesis in p.premise          # verbatim by construction
    for p in by_class[CLASS_REPHRASED]:
        assert p.label is None and p.hypothesis is None
    for k in (CLASS_NOT_ENTAILED, CLASS_ADDED_TRUE, CLASS_ADDED_FALSE):
        for p in by_class[k]:
            assert p.label == LABEL_NOT_ENTAILED
            assert p.label_source == "construction"


def test_build_deterministic_under_seed():
    a = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=7)
    b = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=7)
    assert [p.to_dict() for p in a] == [p.to_dict() for p in b]
    c = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=8)
    assert [p.to_dict() for p in a] != [p.to_dict() for p in c]


def test_cross_article_pairs_share_no_proper_nouns():
    pairs = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=1)
    for p in pairs:
        if p.construction == "cross-article":
            assert proper_nouns(p.hypothesis), "hypothesis has a proper noun"
            assert not (proper_nouns(p.hypothesis) & proper_nouns(p.premise))


def test_negation_pairs_contain_not_and_derive_from_premise():
    pairs = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=1)
    negs = [p for p in pairs if p.construction == "negation"]
    assert negs
    for p in negs:
        assert " not " in p.hypothesis
        assert p.hypothesis.replace(" not", "", 1) in p.premise


def test_added_true_appends_same_context_sentence():
    pairs = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=2)
    for p in pairs:
        if p.klass == CLASS_ADDED_TRUE:
            assert p.hypothesis.startswith(p.premise)
            added = p.hypothesis[len(p.premise):].strip()
            assert added and added != p.premise


def test_added_false_appends_negated_sentence():
    pairs = build_squad_pairs(_fake_squad(), set(), SMALL_COUNTS, seed=2)
    for p in pairs:
        if p.klass == CLASS_ADDED_FALSE:
            assert p.hypothesis.startswith(p.premise)
            assert " not " in p.hypothesis[len(p.premise):]


def test_excluded_contexts_never_used():
    squad = _fake_squad()
    all_ctx = [para["context"] for art in squad["data"]
               for para in art["paragraphs"]]
    excluded = set(all_ctx[::2])
    pairs = build_squad_pairs(squad, excluded, SMALL_COUNTS, seed=0)
    for p in pairs:
        for ctx in excluded:
            assert p.premise != ctx
            assert p.premise not in ctx        # sentence premises too


def test_insufficient_contexts_raises():
    tiny = {"data": _fake_squad()["data"][:4]}
    with pytest.raises(ValueError):
        build_squad_pairs(tiny, set(), DEFAULT_COUNTS, seed=0)


# ---------------------------------------------------------------------------
# Niche battery
# ---------------------------------------------------------------------------

def test_niche_battery_shape_and_labels():
    pairs = niche_pairs()
    assert len(pairs) == 15
    assert all(p.niche for p in pairs)
    by_class = {}
    for p in pairs:
        by_class.setdefault(p.klass, []).append(p)
    assert len(by_class[CLASS_VERBATIM]) == 4
    assert len(by_class[CLASS_REPHRASED]) == 4
    assert len(by_class[CLASS_NOT_ENTAILED]) == 4
    assert len(by_class[CLASS_ADDED_FALSE]) == 3
    for p in by_class[CLASS_VERBATIM]:
        assert p.hypothesis == p.premise and p.label == LABEL_ENTAILED
    for p in by_class[CLASS_REPHRASED]:
        assert p.hypothesis and p.label is None     # dual labeling pending
    for p in by_class[CLASS_ADDED_FALSE]:
        assert p.hypothesis.startswith(p.premise)
        assert p.label == LABEL_NOT_ENTAILED


def test_total_set_size_in_a24_range():
    pairs = build_all_pairs(_fake_squad(), set(), seed=0)
    assert 50 <= len(pairs) <= 100
    assert sum(1 for p in pairs if p.niche) == 15


# ---------------------------------------------------------------------------
# Persistence + worksheet
# ---------------------------------------------------------------------------

def _built(tmp_path, counts=SMALL_COUNTS, seed=0):
    pairs = build_squad_pairs(_fake_squad(), set(), counts, seed) + \
        niche_pairs()
    path = tmp_path / "pairs.json"
    save_pairs(pairs, path)
    return pairs, path


def test_save_load_roundtrip(tmp_path):
    pairs, path = _built(tmp_path)
    loaded, meta = load_pairs(path)
    assert [p.to_dict() for p in loaded] == [p.to_dict() for p in pairs]
    assert meta["labels_finalized"] is False


def test_worksheet_lists_only_pending_rephrasings(tmp_path):
    pairs, _ = _built(tmp_path)
    ws = tmp_path / "ws.json"
    n = write_rephrase_worksheet(pairs, ws)
    rows = json.loads(ws.read_text())["rows"]
    assert n == len(rows) == SMALL_COUNTS[CLASS_REPHRASED]
    assert all(r["rephrase"] == "" for r in rows)
    # niche rephrasings are pre-authored, so they are NOT in the worksheet
    assert not any(r["pair_id"].startswith("niche") for r in rows)


def _fill_worksheet(pairs, ws_path, text_fn):
    rows = [{"pair_id": p.pair_id, "premise": p.premise,
             "rephrase": text_fn(p)} for p in pairs
            if p.klass == CLASS_REPHRASED and p.hypothesis is None]
    ws_path.write_text(json.dumps({"rows": rows}))


def test_merge_rephrasings_fills_and_validates(tmp_path):
    pairs, _ = _built(tmp_path)
    ws = tmp_path / "ws.json"
    _fill_worksheet(pairs, ws,
                    lambda p: "Restated entirely differently: facts kept.")
    warnings = merge_rephrasings(pairs, ws)
    assert warnings == []
    assert all(p.hypothesis for p in pairs if p.klass == CLASS_REPHRASED)


def test_merge_rejects_empty_and_identical(tmp_path):
    pairs, _ = _built(tmp_path)
    ws = tmp_path / "ws.json"
    _fill_worksheet(pairs, ws, lambda p: "")
    with pytest.raises(ValueError):
        merge_rephrasings(pairs, ws)
    pairs, _ = _built(tmp_path / "b")
    _fill_worksheet(pairs, ws, lambda p: p.premise)
    with pytest.raises(ValueError):
        merge_rephrasings(pairs, ws)


def test_merge_warns_on_near_verbatim(tmp_path):
    pairs, _ = _built(tmp_path)
    ws = tmp_path / "ws.json"
    # keep all premise tokens, add one word -> Jaccard >= 0.85
    _fill_worksheet(pairs, ws, lambda p: p.premise + " Indeed.")
    warnings = merge_rephrasings(pairs, ws)
    assert len(warnings) == SMALL_COUNTS[CLASS_REPHRASED]


# ---------------------------------------------------------------------------
# Blind dual labeling
# ---------------------------------------------------------------------------

def _ready_for_labels(tmp_path):
    pairs, path = _built(tmp_path)
    ws = tmp_path / "ws.json"
    _fill_worksheet(pairs, ws, lambda p: "A fully fresh restatement here.")
    merge_rephrasings(pairs, ws)
    save_pairs(pairs, path)
    return pairs, path


def test_labeling_sheet_is_blind(tmp_path):
    pairs, _ = _ready_for_labels(tmp_path)
    sheet = tmp_path / "labels_x.json"
    n = write_labeling_sheet(pairs, "x", sheet, tmp_path / "scores")
    data = json.loads(sheet.read_text())
    assert n == len(data["rows"]) == len(pairs_needing_labels(pairs))
    for r in data["rows"]:
        assert set(r) == {"pair_id", "premise", "hypothesis", "label"}
        assert r["label"] is None
    dumped = sheet.read_text()
    assert "klass" not in dumped and "construction" not in dumped


def test_labeling_sheet_order_differs_per_labeler(tmp_path):
    pairs, _ = _ready_for_labels(tmp_path)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_labeling_sheet(pairs, "danny", a, tmp_path / "scores")
    write_labeling_sheet(pairs, "claude", b, tmp_path / "scores")
    ids_a = [r["pair_id"] for r in json.loads(a.read_text())["rows"]]
    ids_b = [r["pair_id"] for r in json.loads(b.read_text())["rows"]]
    assert sorted(ids_a) == sorted(ids_b)
    assert ids_a != ids_b


def test_blindness_gate_refuses_after_scoring(tmp_path):
    pairs, _ = _ready_for_labels(tmp_path)
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "results.jsonl").write_text("{}\n")
    with pytest.raises(RuntimeError):
        write_labeling_sheet(pairs, "x", tmp_path / "s.json", scores)


def test_sheet_refuses_before_rephrasings_merged(tmp_path):
    pairs, _ = _built(tmp_path)     # rephrasings NOT merged
    with pytest.raises(ValueError):
        write_labeling_sheet(pairs, "x", tmp_path / "s.json",
                             tmp_path / "scores")


def _labels(pairs, label_fn):
    return {p.pair_id: label_fn(p) for p in pairs_needing_labels(pairs)}


def test_load_labels_rejects_missing_or_invalid(tmp_path):
    sheet = tmp_path / "s.json"
    sheet.write_text(json.dumps({"rows": [
        {"pair_id": "a", "premise": "p", "hypothesis": "h", "label": None}]}))
    with pytest.raises(ValueError):
        load_labels(sheet)
    sheet.write_text(json.dumps({"rows": [
        {"pair_id": "a", "premise": "p", "hypothesis": "h",
         "label": "maybe"}]}))
    with pytest.raises(ValueError):
        load_labels(sheet)


def test_cohens_kappa_known_values():
    # Worked example: 10 items; agree on p1-5 (entailed) and p8-10
    # (not-entailed); p6, p7 crossed. po = 8/10 = 0.8. Marginals: both
    # labelers say entailed 6/10 -> pe = 0.6*0.6 + 0.4*0.4 = 0.52.
    # kappa = (0.8 - 0.52) / (1 - 0.52) = 0.28/0.48 = 7/12.
    a, b = {}, {}
    for i in range(1, 6):
        a["p%d" % i] = b["p%d" % i] = "entailed"
    a["p6"], b["p6"] = "entailed", "not-entailed"
    a["p7"], b["p7"] = "not-entailed", "entailed"
    for i in (8, 9, 10):
        a["p%d" % i] = b["p%d" % i] = "not-entailed"
    assert abs(cohens_kappa(a, b) - 7.0 / 12.0) < 1e-9


def test_cohens_kappa_edge_cases():
    a = {"x": "entailed", "y": "entailed"}
    assert cohens_kappa(a, dict(a)) == 1.0            # pe==1, perfect
    b = {"x": "entailed", "y": "not-entailed"}
    c = {"x": "entailed", "y": "entailed"}
    # chance-level structure still returns a finite value
    assert -1.0 <= cohens_kappa(b, c) <= 1.0
    with pytest.raises(ValueError):
        cohens_kappa({"x": "entailed"}, {"z": "entailed"})


def test_finalize_agreed_labels(tmp_path):
    pairs, _ = _ready_for_labels(tmp_path)
    la = _labels(pairs, lambda p: LABEL_ENTAILED)
    info = finalize_labels(pairs, la, dict(la), adjudication_path=None)
    assert info["cohens_kappa"] == 1.0
    assert info["n_disagreements"] == 0
    for p in pairs_needing_labels(pairs):
        assert p.label == LABEL_ENTAILED
        assert p.label_source == "dual-agreed"


def test_finalize_requires_adjudication_with_rationale(tmp_path):
    pairs, _ = _ready_for_labels(tmp_path)
    todo = pairs_needing_labels(pairs)
    la = _labels(pairs, lambda p: LABEL_ENTAILED)
    lb = dict(la)
    lb[todo[0].pair_id] = LABEL_NOT_ENTAILED       # one disagreement
    with pytest.raises(ValueError):
        finalize_labels(pairs, la, lb, adjudication_path=None)
    adj = tmp_path / "adj.json"
    write_adjudication_template(disagreements(la, lb), pairs, la, lb, adj)
    with pytest.raises(ValueError):                # rationale still empty
        finalize_labels(pairs, la, lb, adjudication_path=adj)
    data = json.loads(adj.read_text())
    data["rows"][0]["final_label"] = LABEL_NOT_ENTAILED
    data["rows"][0]["rationale"] = "Rewording reversed the causal claim."
    adj.write_text(json.dumps(data))
    info = finalize_labels(pairs, la, lb, adjudication_path=adj)
    assert info["adjudicated_ids"] == [todo[0].pair_id]
    p0 = {p.pair_id: p for p in pairs}[todo[0].pair_id]
    assert p0.label == LABEL_NOT_ENTAILED
    assert p0.label_source == "adjudicated"
    assert p0.meta["adjudication_rationale"]
    assert p0.klass == CLASS_REPHRASED             # provenance preserved


def test_labels_finalized_flag_in_saved_meta(tmp_path):
    pairs, path = _ready_for_labels(tmp_path)
    la = _labels(pairs, lambda p: LABEL_ENTAILED)
    finalize_labels(pairs, la, dict(la), None)
    save_pairs(pairs, path)
    _, meta = load_pairs(path)
    assert meta["labels_finalized"] is True


# ---------------------------------------------------------------------------
# Scoring + summary
# ---------------------------------------------------------------------------

def _finalized(tmp_path):
    pairs, path = _ready_for_labels(tmp_path)
    la = _labels(pairs, lambda p: LABEL_ENTAILED)
    finalize_labels(pairs, la, dict(la), None)
    save_pairs(pairs, path)
    return pairs, path


def test_score_refuses_unfinalized(tmp_path):
    pairs, _ = _ready_for_labels(tmp_path)
    with pytest.raises(ValueError):
        score_pairs(pairs, ScriptedModel(0.9), ScriptedModel(0.9))


def test_score_rows_and_categories(tmp_path):
    pairs, _ = _finalized(tmp_path)
    rows = score_pairs(pairs, ScriptedModel(0.9), ScriptedModel(0.1))
    assert len(rows) == len(pairs)
    for r in rows:
        assert r["hhem_entailed"] is True and r["mnli_entailed"] is False
        assert r["category"] == "hhem_only"
        assert r["category"] in CATEGORIES


def test_confusion_matrices_perfect_models(tmp_path):
    pairs, _ = _finalized(tmp_path)
    # a "perfect strict-entailment" model: entailed iff gold says entailed
    gold = {p.hypothesis: (0.9 if p.label == LABEL_ENTAILED else 0.1)
            for p in pairs}
    perfect = ScriptedModel(0.0, overrides=gold)
    rows = score_pairs(pairs, perfect, perfect)
    summary = summarize(rows)
    for model in ("hhem", "mnli"):
        c = summary["confusion_strict_gold"][model]
        assert c["fn"] == 0 and c["fp"] == 0
        assert c["tp"] == sum(1 for p in pairs if p.label == LABEL_ENTAILED)
        assert c["tn"] == sum(1 for p in pairs
                              if p.label == LABEL_NOT_ENTAILED)


def test_summary_niche_split_and_readout(tmp_path):
    pairs, _ = _finalized(tmp_path)
    # MNLI accepts everything non-niche, rejects everything niche
    # (simulates premise-bound behavior on fiction)
    niche_hyps = {p.hypothesis: 0.1 for p in pairs if p.niche}
    mnli = ScriptedModel(0.9, overrides=niche_hyps)
    rows = score_pairs(pairs, ScriptedModel(0.9), mnli)
    s = summarize(rows)
    assert set(s["by_class"]) <= set(CLASSES)
    assert set(s["by_class_niche"]) <= set(CLASSES)
    ro = s["niche_premise_boundedness"]
    assert ro["mnli_accept_rate_on_not_entailed_non_niche"] == 1.0
    assert ro["mnli_accept_rate_on_not_entailed_niche"] == 0.0


def test_summary_carries_kappa_info(tmp_path):
    pairs, _ = _finalized(tmp_path)
    rows = score_pairs(pairs, ScriptedModel(0.9), ScriptedModel(0.9))
    s = summarize(rows, kappa_info={"cohens_kappa": 1.0})
    assert s["labeling"]["cohens_kappa"] == 1.0


def test_write_score_artifacts(tmp_path):
    pairs, _ = _finalized(tmp_path)
    rows = score_pairs(pairs, ScriptedModel(0.9), ScriptedModel(0.9))
    out = tmp_path / "runs" / "calibration"
    write_score_artifacts(rows, summarize(rows), out)
    assert (out / "results.jsonl").exists()
    assert (out / "confusion.json").exists()
    assert (out / "summary.md").exists()
    lines = (out / "results.jsonl").read_text().strip().splitlines()
    assert len(lines) == len(pairs)
    json.loads(lines[0])


# ---------------------------------------------------------------------------
# CLI end-to-end (fake squad on disk, stub scoring)
# ---------------------------------------------------------------------------

def test_cli_end_to_end(tmp_path, monkeypatch):
    import calibration_set as cs
    base = tmp_path
    monkeypatch.setattr(cs, "_default_paths", lambda _:
                        {"pairs": base / "calibration" / "pairs.json",
                         "worksheet": base / "calibration" / "ws.json",
                         "adjudication": base / "calibration" / "adj.json",
                         "scores": base / "runs" / "calibration"})
    monkeypatch.setattr(cs, "DEFAULT_COUNTS", SMALL_COUNTS)
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps(_fake_squad()))

    assert main(["build", "--dev-json", str(dev),
                 "--eval-set", str(tmp_path / "missing_eval.json")]) == 0
    pairs, meta = load_pairs(base / "calibration" / "pairs.json")
    assert meta["labels_finalized"] is False

    ws = base / "calibration" / "ws.json"
    data = json.loads(ws.read_text())
    for r in data["rows"]:
        r["rephrase"] = "A completely fresh restatement of those facts."
    ws.write_text(json.dumps(data))
    assert main(["merge-rephrasings"]) == 0

    # scoring before labels must refuse
    assert main(["score", "--stub",
                 "--out-dir", str(base / "runs" / "calibration")]) == 2

    assert main(["make-sheets", "--labeler", "danny"]) == 0
    assert main(["make-sheets", "--labeler", "claude"]) == 0
    for name in ("danny", "claude"):
        sheet = base / "calibration" / ("labels_%s.json" % name)
        d = json.loads(sheet.read_text())
        for r in d["rows"]:
            r["label"] = LABEL_ENTAILED
        sheet.write_text(json.dumps(d))

    assert main(["kappa",
                 "--a", str(base / "calibration" / "labels_danny.json"),
                 "--b", str(base / "calibration" / "labels_claude.json")]) == 0
    assert main(["finalize",
                 "--a", str(base / "calibration" / "labels_danny.json"),
                 "--b", str(base / "calibration" / "labels_claude.json")]) == 0
    _, meta = load_pairs(base / "calibration" / "pairs.json")
    assert meta["labels_finalized"] is True
    assert meta["labeling"]["cohens_kappa"] == 1.0

    out = base / "runs" / "calibration"
    assert main(["score", "--stub", "--out-dir", str(out)]) == 0
    summary = json.loads((out / "confusion.json").read_text())
    assert summary["STUB_RUN"] is True
    assert summary["n_pairs"] == len(pairs)
    assert summary["labeling"]["cohens_kappa"] == 1.0
