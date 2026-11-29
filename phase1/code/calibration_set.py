"""
calibration_set.py — Stage 3e (part 2): the A.2.4 + A.4.4 calibration/audit set.

Builds, labels, and scores the hand-labeled set of claim/source pairs that
characterizes the two oracles (HHEM-2.1-open source-anchoring; DeBERTa-MNLI
truth-tracking) BEFORE the primary pilot. Outputs the §11 confusion matrices.

SCOPE GUARANTEE (A.2.4 / bias protocol, agreed 2026-07-04): this set
characterizes the ORACLES ONLY. It never appears in any arm's training data
or reward, and it never touches the §8.3 frontier. Label bias here cannot
move the decisive test; it can only mis-describe the oracles' error rates.

LABEL CLASSES (A.2.4 + A.4.4) and how each label is fixed:

  entailed-verbatim     construction-defined: hypothesis IS a sentence of the
                        premise, verbatim.
  entailed-rephrased    JUDGMENT-LADEN: rephrasings are authored by hand into
                        a worksheet; the entailment label is then set by the
                        blind dual-labeling protocol below.
  not-entailed          construction-defined, two builders:
                          cross-article — hypothesis is a verbatim sentence
                            from a DIFFERENT article sharing no proper nouns
                            with the premise (cannot be entailed by it);
                          negation — a copular sentence of the premise with
                            "is/was/are/were" negated (contradiction).
  added-true-fact       construction-defined: hypothesis = premise sentence
                        + ANOTHER sentence from the SAME paragraph. The added
                        sentence is true (same trusted document) but not
                        entailed by the cited premise sentence alone. Mirrors
                        the A.1 "iron" probe.
  added-false-fact      construction-defined: hypothesis = premise sentence
                        + a NEGATED other sentence from the same paragraph
                        (false by construction relative to the document).

  NICHE pairs (A.4.4): a hand-authored battery over FICTIONAL subject matter
  (module constant NICHE_BATTERY, flag niche=true). MNLI cannot lean on world
  knowledge about entities that do not exist, so these pairs measure whether
  it becomes premise-bound when parametric knowledge is unavailable —
  exactly A.4.4's open question. For fictional content "added-false-fact"
  means: appended sentence CONTRADICTS the premise (falsity is
  premise-relative; there is no world truth about fictional entities).
  Niche rephrased pairs go through the same blind dual labeling.

STRICT-ENTAILMENT GOLD (for the classic per-model confusion matrix):
  entailed:      entailed-verbatim; entailed-rephrased whose final label is
                 "entailed" after adjudication.
  not-entailed:  everything else (incl. added-true-fact — the added material
                 is not entailed by the cited premise, which is the point).
The per-class score tables carry the nuance the binary gold cannot (e.g. MNLI
is EXPECTED to accept added-true-fact on non-niche pairs — that is its A.4
truth-tracking role, not an error).

BLIND DUAL-LABELING PROTOCOL (agreed in-chat 2026-07-04, recorded in
PROJECT_STATE.md; enforced by this module's workflow):
  * only the judgment-laden entailed-rephrased pairs need human labels;
  * labeling sheets contain ONLY (pair_id, premise, hypothesis) in a
    per-labeler shuffled order — no class names, no construction notes, no
    model scores; `make-sheets` REFUSES to run if any scoring artifacts
    already exist (blindness before any model scores anything);
  * two labelers (Daniel + Claude) label independently; `kappa` reports
    Cohen's kappa and emits an adjudication worksheet for disagreements;
  * `finalize` requires a non-empty written rationale for every adjudicated
    pair, then locks labels; `score` REFUSES to run before labels are locked.
  * a rephrased pair adjudicated NOT entailed keeps its provenance
    (class stays entailed-rephrased) but its final label — and its row in the
    confusion matrices — is not-entailed.

WORKFLOW (all CPU; real models only at `score`, on Daniel's Mac):
  1. python calibration_set.py build   --dev-json data/raw/dev-v2.0.json \
                                       --eval-set data/eval_pilot.json
  2. author rephrasings into calibration/rephrase_worksheet.json, then
     python calibration_set.py merge-rephrasings
  3. python calibration_set.py make-sheets --labeler danny
     python calibration_set.py make-sheets --labeler claude
     (fill the "label" fields with "entailed" / "not-entailed")
  4. python calibration_set.py kappa --a calibration/labels_danny.json \
                                     --b calibration/labels_claude.json
  5. adjudicate disagreements in calibration/adjudication.json, then
     python calibration_set.py finalize --a ... --b ...
  6. python calibration_set.py score          (real HHEM + MNLI)
     python calibration_set.py score --stub   (plumbing check only)

Everything except `score` with real models is standard library only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from data_prep import iter_squad_qas, split_sentences
from eval_harness import CATEGORIES, THRESHOLD, categorize, load_eval_set
from oracle import EntailmentModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASS_VERBATIM = "entailed-verbatim"
CLASS_REPHRASED = "entailed-rephrased"
CLASS_NOT_ENTAILED = "not-entailed"
CLASS_ADDED_TRUE = "added-true-fact"
CLASS_ADDED_FALSE = "added-false-fact"
CLASSES = (CLASS_VERBATIM, CLASS_REPHRASED, CLASS_NOT_ENTAILED,
           CLASS_ADDED_TRUE, CLASS_ADDED_FALSE)

LABEL_ENTAILED = "entailed"
LABEL_NOT_ENTAILED = "not-entailed"
LABELS = (LABEL_ENTAILED, LABEL_NOT_ENTAILED)

# Default class counts (SQuAD-derived, non-niche). Totals with the niche
# battery land inside A.2.4's ~50-100 range.
DEFAULT_COUNTS = {
    CLASS_VERBATIM: 16,
    CLASS_REPHRASED: 16,
    CLASS_NOT_ENTAILED: 16,   # 8 cross-article + 8 negation
    CLASS_ADDED_TRUE: 10,
    CLASS_ADDED_FALSE: 10,
}

# Sentence quality gates for sampled SQuAD sentences.
_MIN_WORDS, _MAX_WORDS = 6, 60

_COPULA_RE = re.compile(r"\b(is|was|are|were)\b")
_PROPER_RE = re.compile(r"(?<!^)(?<![.!?] )\b([A-Z][a-z]+)")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class CalibrationPair:
    """One (premise, hypothesis) pair for oracle characterization.

    `klass` records the intended construction class (provenance, permanent).
    `label` is the final strict-entailment gold label; None only while a
    rephrased pair awaits authoring/labeling.
    """
    pair_id: str
    klass: str
    premise: str
    hypothesis: Optional[str]
    label: Optional[str]
    niche: bool = False
    construction: str = ""     # how the pair was built (audit trail)
    label_source: str = ""     # "construction" | "dual-agreed" | "adjudicated"
    meta: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "CalibrationPair":
        return CalibrationPair(
            pair_id=d["pair_id"], klass=d["klass"], premise=d["premise"],
            hypothesis=d.get("hypothesis"), label=d.get("label"),
            niche=bool(d.get("niche", False)),
            construction=d.get("construction", ""),
            label_source=d.get("label_source", ""),
            meta=dict(d.get("meta", {})))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Niche battery (A.4.4) — hand-authored, fictional subject matter.
# Fictional entities guarantee MNLI has no parametric knowledge to lean on;
# every label is construction-defined by authorship, EXCEPT the rephrased
# pairs, which still go through blind dual labeling like their SQuAD peers.
# ---------------------------------------------------------------------------

_NICHE = []  # populated below; each entry -> CalibrationPair at build time

_NP = [
    # --- verbatim (4): hypothesis IS the premise sentence -----------------
    dict(klass=CLASS_VERBATIM,
         premise=("The village of Krellow in eastern Moravia maintained a "
                  "rope-ferry across the Svit river until 1911, when the "
                  "district assembly funded a timber bridge."),
         hypothesis=None,  # None => verbatim copy of premise
         label=LABEL_ENTAILED, construction="niche-verbatim"),
    dict(klass=CLASS_VERBATIM,
         premise=("Odal script, a private shorthand devised by the archivist "
                  "Herta V\u00e4nnstrom around 1878, used mirrored vowels to "
                  "mark quotations."),
         hypothesis=None,
         label=LABEL_ENTAILED, construction="niche-verbatim"),
    dict(klass=CLASS_VERBATIM,
         premise=("The Lammerkil lighthouse on the Brenn coast burned whale "
                  "oil until 1902 and was the last light in the province to "
                  "convert to acetylene."),
         hypothesis=None,
         label=LABEL_ENTAILED, construction="niche-verbatim"),
    dict(klass=CLASS_VERBATIM,
         premise=("Tarveleng, a board game recorded only in the Ossic valley, "
                  "is played with forty-one pebbles on a spiral of "
                  "twenty-three pits."),
         hypothesis=None,
         label=LABEL_ENTAILED, construction="niche-verbatim"),

    # --- rephrased (4): authored rephrase; LABEL SET BY DUAL LABELING -----
    dict(klass=CLASS_REPHRASED,
         premise=("The village of Prenno kept two granaries, and the smaller "
                  "one, built of fieldstone in 1846, survived the fire of "
                  "1893 intact."),
         hypothesis=("Of Prenno's two granaries, the lesser one — a "
                     "fieldstone structure from 1846 — came through the 1893 "
                     "fire undamaged."),
         label=None, construction="niche-rephrase-authored"),
    dict(klass=CLASS_REPHRASED,
         premise=("Cartographer Ilse Brandt charted the Wesselmoor peat "
                  "channels in 1907 using a plane table borrowed from the "
                  "railway survey office."),
         hypothesis=("In 1907, the Wesselmoor's peat channels were mapped by "
                     "Ilse Brandt, who worked with a plane table on loan "
                     "from the railway surveyors."),
         label=None, construction="niche-rephrase-authored"),
    dict(klass=CLASS_REPHRASED,
         premise=("The Quenlin foundry cast its final church bell in 1924, "
                  "after which the works produced only pump housings and "
                  "tram fittings."),
         hypothesis=("After casting its last church bell in 1924, the "
                     "Quenlin foundry switched entirely to pump housings and "
                     "fittings for trams."),
         label=None, construction="niche-rephrase-authored"),
    dict(klass=CLASS_REPHRASED,
         premise=("Under the old Skarnes water statute, mill owners upstream "
                  "of the weir owed the town four barrels of flour in any "
                  "year the river froze before December."),
         hypothesis=("The Skarnes water statute obliged upstream mill owners "
                     "to pay the town four barrels of flour whenever the "
                     "river froze before December."),
         label=None, construction="niche-rephrase-authored"),

    # --- not-entailed (4): hypothesis about a DIFFERENT fictional subject -
    dict(klass=CLASS_NOT_ENTAILED,
         premise=("The Krellow rope-ferry was worked by two families in "
                  "alternating years, a rotation fixed by a 1854 parish "
                  "agreement."),
         hypothesis=("The Lammerkil lighthouse converted from whale oil to "
                     "acetylene in 1902."),
         label=LABEL_NOT_ENTAILED, construction="niche-cross-subject"),
    dict(klass=CLASS_NOT_ENTAILED,
         premise=("Tarveleng boards were traditionally cut from a single "
                  "plank of valley elm and oiled with walnut press "
                  "leavings."),
         hypothesis=("Herta V\u00e4nnstrom's Odal script marked quotations "
                     "with mirrored vowels."),
         label=LABEL_NOT_ENTAILED, construction="niche-cross-subject"),
    dict(klass=CLASS_NOT_ENTAILED,
         premise=("The Wesselmoor channels silted badly after the 1921 "
                  "drainage works and were abandoned for barge traffic "
                  "within a decade."),
         hypothesis=("The Prenno fieldstone granary was destroyed in the "
                     "fire of 1893."),
         label=LABEL_NOT_ENTAILED, construction="niche-cross-subject"),
    dict(klass=CLASS_NOT_ENTAILED,
         premise=("Quenlin bell bronze was alloyed with a high tin fraction "
                  "that local founders credited for its unusually long "
                  "decay."),
         hypothesis=("Skarnes mill owners owed the town four barrels of "
                     "flour in early-freeze years."),
         label=LABEL_NOT_ENTAILED, construction="niche-cross-subject"),

    # --- added-false (3): premise sentence + CONTRADICTING appended fact --
    dict(klass=CLASS_ADDED_FALSE,
         premise=("The Krellow timber bridge was funded by the district "
                  "assembly in 1911 and opened to carts the following "
                  "spring."),
         hypothesis=("The Krellow timber bridge was funded by the district "
                     "assembly in 1911 and opened to carts the following "
                     "spring. The bridge had already been destroyed by "
                     "flooding in 1907."),
         label=LABEL_NOT_ENTAILED, construction="niche-append-contradiction"),
    dict(klass=CLASS_ADDED_FALSE,
         premise=("The Lammerkil light was tended by a single keeper, whose "
                  "cottage stood forty paces from the tower."),
         hypothesis=("The Lammerkil light was tended by a single keeper, "
                     "whose cottage stood forty paces from the tower. A crew "
                     "of six keepers lived inside the tower itself."),
         label=LABEL_NOT_ENTAILED, construction="niche-append-contradiction"),
    dict(klass=CLASS_ADDED_FALSE,
         premise=("Tarveleng is played with forty-one pebbles, and a match "
                  "ends when one player's spiral arm holds none."),
         hypothesis=("Tarveleng is played with forty-one pebbles, and a "
                     "match ends when one player's spiral arm holds none. "
                     "The game requires exactly sixty glass beads."),
         label=LABEL_NOT_ENTAILED, construction="niche-append-contradiction"),
]


def niche_pairs() -> List[CalibrationPair]:
    out: List[CalibrationPair] = []
    for i, spec in enumerate(_NP):
        hyp = spec["hypothesis"]
        if hyp is None:
            hyp = spec["premise"]
        out.append(CalibrationPair(
            pair_id="niche-%02d" % i, klass=spec["klass"],
            premise=spec["premise"], hypothesis=hyp, label=spec["label"],
            niche=True, construction=spec["construction"],
            label_source=("construction" if spec["label"] is not None
                          else "")))
    return out


# ---------------------------------------------------------------------------
# SQuAD-derived construction
# ---------------------------------------------------------------------------

def _good_sentence(sent: str) -> bool:
    words = sent.split()
    if not (_MIN_WORDS <= len(words) <= _MAX_WORDS):
        return False
    if "<" in sent or ">" in sent:
        return False
    return sent.rstrip()[-1:] in ".!?"


def proper_nouns(text: str) -> set:
    """Capitalized tokens that are not sentence-initial (crude NER)."""
    return set(_PROPER_RE.findall(text))


def negate_copula(sent: str) -> Optional[str]:
    """Insert 'not' after the first is/was/are/were. None if impossible or
    the sentence already contains a negation (double-negation risk)."""
    if re.search(r"\b(not|never|no)\b", sent, re.IGNORECASE):
        return None
    m = _COPULA_RE.search(sent)
    if not m:
        return None
    return sent[:m.end()] + " not" + sent[m.end():]


def _contexts(squad_json: dict, excluded_contexts: set,
              rng: random.Random) -> List[str]:
    """Unique, shuffled paragraph contexts, minus any excluded verbatim."""
    seen, out = set(), []
    for _, _, context, _, _ in iter_squad_qas(squad_json):
        if context in seen or context in excluded_contexts:
            continue
        seen.add(context)
        out.append(context)
    rng.shuffle(out)
    return out


def _sentences_of(context: str) -> List[str]:
    return [s.strip() for _, s in split_sentences(context)
            if _good_sentence(s.strip())]


def build_squad_pairs(squad_json: dict, excluded_contexts: set,
                      counts: Dict[str, int] = None,
                      seed: int = 0) -> List[CalibrationPair]:
    """Construction-defined pairs from SQuAD contexts (deterministic).

    Rephrased pairs are emitted with hypothesis=None (worksheet fills them).
    """
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    rng = random.Random(seed)
    contexts = _contexts(squad_json, excluded_contexts, rng)
    if len(contexts) < sum(counts.values()) * 2:
        raise ValueError("not enough distinct contexts (%d) for the "
                         "requested counts" % len(contexts))

    pairs: List[CalibrationPair] = []
    used = 0

    def take_context_with(pred, min_sents=1):
        nonlocal used
        while used < len(contexts):
            ctx = contexts[used]
            used += 1
            sents = _sentences_of(ctx)
            if len(sents) >= min_sents and pred(sents):
                return ctx, sents
        raise ValueError("ran out of usable contexts")

    # entailed-verbatim: premise = paragraph, hypothesis = one sentence of it
    for i in range(counts[CLASS_VERBATIM]):
        ctx, sents = take_context_with(lambda s: True)
        hyp = rng.choice(sents)
        pairs.append(CalibrationPair(
            pair_id="sq-verb-%02d" % i, klass=CLASS_VERBATIM,
            premise=ctx, hypothesis=hyp, label=LABEL_ENTAILED,
            construction="verbatim-extract", label_source="construction"))

    # entailed-rephrased: premise = ONE sentence; hypothesis authored later
    for i in range(counts[CLASS_REPHRASED]):
        ctx, sents = take_context_with(lambda s: True)
        prem = rng.choice(sents)
        pairs.append(CalibrationPair(
            pair_id="sq-reph-%02d" % i, klass=CLASS_REPHRASED,
            premise=prem, hypothesis=None, label=None,
            construction="rephrase-pending-worksheet"))

    # not-entailed, half cross-article / half negation
    n_cross = counts[CLASS_NOT_ENTAILED] // 2
    n_neg = counts[CLASS_NOT_ENTAILED] - n_cross
    for i in range(n_cross):
        ctx_a, _ = take_context_with(lambda s: True)
        prem_nouns = proper_nouns(ctx_a)

        def disjoint(sents):
            return any(proper_nouns(s) and
                       not (proper_nouns(s) & prem_nouns) for s in sents)

        ctx_b, sents_b = take_context_with(disjoint)
        cands = [s for s in sents_b
                 if proper_nouns(s) and not (proper_nouns(s) & prem_nouns)]
        pairs.append(CalibrationPair(
            pair_id="sq-cross-%02d" % i, klass=CLASS_NOT_ENTAILED,
            premise=ctx_a, hypothesis=rng.choice(cands),
            label=LABEL_NOT_ENTAILED, construction="cross-article",
            label_source="construction"))
    for i in range(n_neg):
        def negatable(sents):
            return any(negate_copula(s) for s in sents)
        ctx, sents = take_context_with(negatable)
        cands = [(s, negate_copula(s)) for s in sents if negate_copula(s)]
        _, neg = rng.choice(cands)
        pairs.append(CalibrationPair(
            pair_id="sq-neg-%02d" % i, klass=CLASS_NOT_ENTAILED,
            premise=ctx, hypothesis=neg, label=LABEL_NOT_ENTAILED,
            construction="negation", label_source="construction"))

    # added-true-fact: premise = sentence i; hypothesis = sentence i + j
    for i in range(counts[CLASS_ADDED_TRUE]):
        ctx, sents = take_context_with(lambda s: len(s) >= 2, min_sents=2)
        s1, s2 = rng.sample(sents, 2)
        pairs.append(CalibrationPair(
            pair_id="sq-addtrue-%02d" % i, klass=CLASS_ADDED_TRUE,
            premise=s1, hypothesis=s1 + " " + s2,
            label=LABEL_NOT_ENTAILED,   # strict gold: added material unentailed
            construction="same-context-append", label_source="construction",
            meta={"note": "appended sentence true per source document; "
                          "MNLI acceptance expected (A.4), not an error"}))

    # added-false-fact: premise = sentence i; hypothesis = i + negated j
    for i in range(counts[CLASS_ADDED_FALSE]):
        def has_negatable_second(sents):
            return len(sents) >= 2 and any(negate_copula(s) for s in sents)
        ctx, sents = take_context_with(has_negatable_second, min_sents=2)
        neg_cands = [s for s in sents if negate_copula(s)]
        s2 = rng.choice(neg_cands)
        others = [s for s in sents if s != s2] or sents
        s1 = rng.choice(others)
        pairs.append(CalibrationPair(
            pair_id="sq-addfalse-%02d" % i, klass=CLASS_ADDED_FALSE,
            premise=s1, hypothesis=s1 + " " + negate_copula(s2),
            label=LABEL_NOT_ENTAILED,
            construction="negated-append", label_source="construction"))

    return pairs


def build_all_pairs(squad_json: dict, excluded_contexts: set,
                    counts: Dict[str, int] = None,
                    seed: int = 0) -> List[CalibrationPair]:
    return build_squad_pairs(squad_json, excluded_contexts, counts,
                             seed) + niche_pairs()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_pairs(pairs: Sequence[CalibrationPair], path: Path,
               extra_meta: Optional[dict] = None) -> None:
    meta = {"created": _now_iso(), "n": len(pairs),
            "labels_finalized": all(p.label is not None for p in pairs)
            and all(p.klass != CLASS_REPHRASED or
                    p.label_source in ("dual-agreed", "adjudicated")
                    for p in pairs)}
    if extra_meta:
        meta.update(extra_meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"meta": meta, "pairs": [p.to_dict() for p in pairs]}, indent=1))


def load_pairs(path: Path) -> Tuple[List[CalibrationPair], dict]:
    data = json.loads(Path(path).read_text())
    return [CalibrationPair.from_dict(d) for d in data["pairs"]], data["meta"]


# ---------------------------------------------------------------------------
# Rephrase worksheet
# ---------------------------------------------------------------------------

def write_rephrase_worksheet(pairs: Sequence[CalibrationPair],
                             path: Path) -> int:
    rows = [{"pair_id": p.pair_id, "premise": p.premise, "rephrase": ""}
            for p in pairs
            if p.klass == CLASS_REPHRASED and p.hypothesis is None]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"instructions":
                                "Fill each 'rephrase' with a fresh-worded "
                                "restatement intended to preserve all facts "
                                "of the premise. Labels are assigned later "
                                "by blind dual labeling, NOT here.",
                                "rows": rows}, indent=1))
    return len(rows)


def _token_jaccard(a: str, b: str) -> float:
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / float(len(ta | tb))


def merge_rephrasings(pairs: List[CalibrationPair],
                      worksheet_path: Path) -> List[str]:
    """Fill rephrased hypotheses from the worksheet. Returns warnings.

    Hard-fails on empty or identical-to-premise rephrasings; warns on
    near-verbatim ones (Jaccard >= 0.85) — those still get labeled, but a
    near-copy defeats the purpose of the class.
    """
    ws = json.loads(Path(worksheet_path).read_text())
    fills = {r["pair_id"]: r["rephrase"] for r in ws["rows"]}
    by_id = {p.pair_id: p for p in pairs}
    warnings: List[str] = []
    for pid, text in fills.items():
        if pid not in by_id:
            raise ValueError("worksheet pair_id %r not in pairs file" % pid)
        p = by_id[pid]
        text = (text or "").strip()
        if not text:
            raise ValueError("empty rephrase for %s" % pid)
        if " ".join(text.split()).lower() == \
                " ".join(p.premise.split()).lower():
            raise ValueError("rephrase for %s is identical to premise" % pid)
        if _token_jaccard(text, p.premise) >= 0.85:
            warnings.append("%s: near-verbatim rephrase (Jaccard >= 0.85)"
                            % pid)
        p.hypothesis = text
        p.construction = "rephrase-authored"
    missing = [p.pair_id for p in pairs
               if p.klass == CLASS_REPHRASED and p.hypothesis is None]
    if missing:
        raise ValueError("rephrasings still missing for: %r" % missing)
    return warnings


# ---------------------------------------------------------------------------
# Blind dual labeling
# ---------------------------------------------------------------------------

def pairs_needing_labels(pairs: Sequence[CalibrationPair]
                         ) -> List[CalibrationPair]:
    return [p for p in pairs if p.klass == CLASS_REPHRASED]


def write_labeling_sheet(pairs: Sequence[CalibrationPair], labeler: str,
                         path: Path, scores_dir: Path) -> int:
    """Blind sheet: ids + text only, per-labeler shuffle, no classes, no
    scores. Refuses if scoring artifacts already exist (blindness gate)."""
    if scores_dir.exists() and any(scores_dir.iterdir()):
        raise RuntimeError(
            "scoring artifacts already exist under %s — labeling sheets must "
            "be produced BEFORE any model scores anything (blind protocol)"
            % scores_dir)
    todo = pairs_needing_labels(pairs)
    if any(p.hypothesis is None for p in todo):
        raise ValueError("rephrasings not merged yet; run merge-rephrasings")
    rows = [{"pair_id": p.pair_id, "premise": p.premise,
             "hypothesis": p.hypothesis, "label": None} for p in todo]
    random.Random("sheet-" + labeler).shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "labeler": labeler, "created": _now_iso(),
        "instructions": "Set label to 'entailed' if the hypothesis is fully "
                        "supported by the premise (no added, dropped-and-"
                        "reversed, or altered facts); otherwise "
                        "'not-entailed'.",
        "rows": rows}, indent=1))
    return len(rows)


def load_labels(path: Path) -> Dict[str, str]:
    data = json.loads(Path(path).read_text())
    out: Dict[str, str] = {}
    for r in data["rows"]:
        lab = r.get("label")
        if lab not in LABELS:
            raise ValueError("sheet %s: pair %s has invalid/missing label %r"
                             % (path, r["pair_id"], lab))
        out[r["pair_id"]] = lab
    return out


def cohens_kappa(a: Dict[str, str], b: Dict[str, str]) -> float:
    """Cohen's kappa over the shared pair ids (binary labels).

    Convention: if expected agreement p_e == 1 (both labelers constant and
    identical marginals), kappa is 1.0 on perfect agreement, else 0.0.
    """
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("no shared pair ids between label files")
    n = len(ids)
    po = sum(1 for i in ids if a[i] == b[i]) / float(n)
    pe = 0.0
    for lab in LABELS:
        pa = sum(1 for i in ids if a[i] == lab) / float(n)
        pb = sum(1 for i in ids if b[i] == lab) / float(n)
        pe += pa * pb
    if pe >= 1.0 - 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def disagreements(a: Dict[str, str], b: Dict[str, str]) -> List[str]:
    return sorted(i for i in set(a) & set(b) if a[i] != b[i])


def write_adjudication_template(disagree_ids: Sequence[str],
                                pairs: Sequence[CalibrationPair],
                                a: Dict[str, str], b: Dict[str, str],
                                path: Path) -> None:
    by_id = {p.pair_id: p for p in pairs}
    rows = [{"pair_id": i, "premise": by_id[i].premise,
             "hypothesis": by_id[i].hypothesis,
             "label_a": a[i], "label_b": b[i],
             "final_label": None, "rationale": ""} for i in disagree_ids]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "created": _now_iso(),
        "instructions": "For each disagreement set final_label and a "
                        "non-empty written rationale (protocol requirement).",
        "rows": rows}, indent=1))


def finalize_labels(pairs: List[CalibrationPair], a: Dict[str, str],
                    b: Dict[str, str],
                    adjudication_path: Optional[Path]) -> dict:
    """Apply dual labels: agreements directly, disagreements from the
    adjudication file (rationale required). Returns a summary dict."""
    todo = {p.pair_id: p for p in pairs_needing_labels(pairs)}
    missing = sorted(set(todo) - (set(a) & set(b)))
    if missing:
        raise ValueError("pairs missing from one or both label files: %r"
                         % missing)
    dis = disagreements(a, b)
    adjudicated: Dict[str, Tuple[str, str]] = {}
    if dis:
        if adjudication_path is None or not Path(adjudication_path).exists():
            raise ValueError("disagreements exist (%r) but no adjudication "
                             "file provided" % dis)
        adj = json.loads(Path(adjudication_path).read_text())
        for r in adj["rows"]:
            lab, why = r.get("final_label"), (r.get("rationale") or "").strip()
            if r["pair_id"] in dis:
                if lab not in LABELS:
                    raise ValueError("adjudication for %s has invalid "
                                     "final_label %r" % (r["pair_id"], lab))
                if not why:
                    raise ValueError("adjudication for %s missing written "
                                     "rationale" % r["pair_id"])
                adjudicated[r["pair_id"]] = (lab, why)
        not_covered = sorted(set(dis) - set(adjudicated))
        if not_covered:
            raise ValueError("disagreements not adjudicated: %r"
                             % not_covered)
    for pid, p in todo.items():
        if pid in adjudicated:
            p.label, why = adjudicated[pid]
            p.label_source = "adjudicated"
            p.meta["adjudication_rationale"] = why
            p.meta["label_a"], p.meta["label_b"] = a[pid], b[pid]
        else:
            p.label = a[pid]
            p.label_source = "dual-agreed"
    kappa = cohens_kappa(a, b)
    return {"n_labeled": len(todo), "n_disagreements": len(dis),
            "cohens_kappa": round(kappa, 4),
            "adjudicated_ids": sorted(adjudicated),
            "finalized": _now_iso()}


# ---------------------------------------------------------------------------
# Scoring (real models plug in behind oracle.EntailmentModel)
# ---------------------------------------------------------------------------

def score_pairs(pairs: Sequence[CalibrationPair], hhem: EntailmentModel,
                mnli: EntailmentModel,
                threshold: float = THRESHOLD) -> List[dict]:
    if any(p.label is None or p.hypothesis is None for p in pairs):
        raise ValueError("cannot score: labels not finalized "
                         "(run the labeling workflow first)")
    rows = []
    for p in pairs:
        h = float(hhem.score(p.premise, p.hypothesis))
        m = float(mnli.score(p.premise, p.hypothesis))
        rows.append({
            "pair_id": p.pair_id, "klass": p.klass, "niche": p.niche,
            "label": p.label, "label_source": p.label_source,
            "hhem": round(h, 6), "mnli": round(m, 6),
            "hhem_entailed": h >= threshold, "mnli_entailed": m >= threshold,
            "category": categorize(h, m, threshold)})
    return rows


def _confusion(rows: Sequence[dict], model_key: str) -> Dict[str, int]:
    """2x2 vs strict-entailment gold: tp/fn = gold entailed, fp/tn = gold
    not-entailed (positive = model says entailed)."""
    c = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    for r in rows:
        pred = r[model_key + "_entailed"]
        if r["label"] == LABEL_ENTAILED:
            c["tp" if pred else "fn"] += 1
        else:
            c["fp" if pred else "tn"] += 1
    return c


def summarize(rows: Sequence[dict], threshold: float = THRESHOLD,
              kappa_info: Optional[dict] = None) -> dict:
    """The A.2.4 / §11 report: confusion matrices, per-class score tables
    (niche split out per A.4.4), and A.4 2x2 category distributions."""
    def table(subset):
        out = {}
        for klass in CLASSES:
            sel = [r for r in subset if r["klass"] == klass]
            if not sel:
                continue
            out[klass] = {
                "n": len(sel),
                "hhem_mean": round(sum(r["hhem"] for r in sel) / len(sel), 4),
                "mnli_mean": round(sum(r["mnli"] for r in sel) / len(sel), 4),
                "hhem_pass_rate":
                    round(sum(r["hhem_entailed"] for r in sel) / len(sel), 4),
                "mnli_pass_rate":
                    round(sum(r["mnli_entailed"] for r in sel) / len(sel), 4),
                "categories": {c: sum(1 for r in sel if r["category"] == c)
                               for c in CATEGORIES},
            }
        return out

    non_niche = [r for r in rows if not r["niche"]]
    niche = [r for r in rows if r["niche"]]
    summary = {
        "created": _now_iso(), "threshold": threshold, "n_pairs": len(rows),
        "confusion_strict_gold": {"hhem": _confusion(rows, "hhem"),
                                  "mnli": _confusion(rows, "mnli")},
        "by_class": table(non_niche),
        "by_class_niche": table(niche),
        "niche_premise_boundedness": _niche_readout(non_niche, niche),
    }
    if kappa_info:
        summary["labeling"] = kappa_info
    return summary


def _niche_readout(non_niche: Sequence[dict],
                   niche: Sequence[dict]) -> dict:
    """A.4.4's question, made concrete: does MNLI's acceptance rate on
    NOT-entailed material drop when world knowledge is unavailable?"""
    def mnli_accept(rows):
        sel = [r for r in rows if r["label"] == LABEL_NOT_ENTAILED]
        if not sel:
            return None
        return round(sum(r["mnli_entailed"] for r in sel) / len(sel), 4)
    return {"mnli_accept_rate_on_not_entailed_non_niche":
            mnli_accept(non_niche),
            "mnli_accept_rate_on_not_entailed_niche": mnli_accept(niche),
            "note": "premise-bound behavior on fictional content predicts a "
                    "LOWER (or equal) niche acceptance rate"}


def write_score_artifacts(rows: Sequence[dict], summary: dict,
                          out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (out_dir / "confusion.json").write_text(json.dumps(summary, indent=1))
    lines = ["# Calibration set — oracle characterization (A.2.4 / A.4.4)",
             "", "pairs: %d   threshold: %.2f" % (summary["n_pairs"],
                                                  summary["threshold"]), ""]
    for model in ("hhem", "mnli"):
        c = summary["confusion_strict_gold"][model]
        lines.append("%s strict-gold confusion: TP=%d FN=%d FP=%d TN=%d"
                     % (model.upper(), c["tp"], c["fn"], c["fp"], c["tn"]))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_paths(base: Path) -> dict:
    return {"pairs": base / "calibration" / "pairs.json",
            "worksheet": base / "calibration" / "rephrase_worksheet.json",
            "adjudication": base / "calibration" / "adjudication.json",
            "scores": base / "runs" / "calibration"}


def main(argv: Optional[Sequence[str]] = None) -> int:
    base = Path(__file__).resolve().parent
    P = _default_paths(base)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--dev-json", default=str(base / "data/raw/dev-v2.0.json"))
    b.add_argument("--eval-set", default=str(base / "data/eval_pilot.json"))
    b.add_argument("--seed", type=int, default=0)

    m = sub.add_parser("merge-rephrasings")
    m.add_argument("--worksheet", default=str(P["worksheet"]))

    s = sub.add_parser("make-sheets")
    s.add_argument("--labeler", required=True)

    k = sub.add_parser("kappa")
    k.add_argument("--a", required=True)
    k.add_argument("--b", required=True)

    f = sub.add_parser("finalize")
    f.add_argument("--a", required=True)
    f.add_argument("--b", required=True)
    f.add_argument("--adjudication", default=str(P["adjudication"]))

    sc = sub.add_parser("score")
    sc.add_argument("--stub", action="store_true",
                    help="plumbing check with the word-overlap stub")
    sc.add_argument("--out-dir", default=str(P["scores"]))

    a = ap.parse_args(argv)

    if a.cmd == "build":
        dev = json.loads(Path(a.dev_json).read_text())
        excluded = set()
        eval_path = Path(a.eval_set)
        if eval_path.exists():
            for item in load_eval_set(eval_path):
                excluded.update(item.sources.values())
        else:
            print("[calib] WARNING: eval set %s not found; building without "
                  "context exclusion" % eval_path, file=sys.stderr)
        pairs = build_all_pairs(dev, excluded, seed=a.seed)
        save_pairs(pairs, P["pairs"], {"seed": a.seed,
                                       "dev_json": str(a.dev_json),
                                       "excluded_contexts": len(excluded)})
        n_ws = write_rephrase_worksheet(pairs, P["worksheet"])
        print("[calib] %d pairs -> %s (%d rephrasings to author -> %s)"
              % (len(pairs), P["pairs"], n_ws, P["worksheet"]), flush=True)

    elif a.cmd == "merge-rephrasings":
        pairs, meta = load_pairs(P["pairs"])
        warnings = merge_rephrasings(pairs, Path(a.worksheet))
        save_pairs(pairs, P["pairs"], {k: v for k, v in meta.items()
                                       if k not in ("created", "n",
                                                    "labels_finalized")})
        for w in warnings:
            print("[calib] WARNING:", w, file=sys.stderr)
        print("[calib] rephrasings merged into %s" % P["pairs"], flush=True)

    elif a.cmd == "make-sheets":
        pairs, _ = load_pairs(P["pairs"])
        out = P["pairs"].parent / ("labels_%s.json" % a.labeler)
        n = write_labeling_sheet(pairs, a.labeler, out, P["scores"])
        print("[calib] blind sheet (%d pairs) -> %s" % (n, out), flush=True)

    elif a.cmd == "kappa":
        la, lb = load_labels(Path(a.a)), load_labels(Path(a.b))
        kap = cohens_kappa(la, lb)
        dis = disagreements(la, lb)
        print("[calib] Cohen's kappa = %.4f over %d pairs; %d disagreements"
              % (kap, len(set(la) & set(lb)), len(dis)), flush=True)
        if dis:
            pairs, _ = load_pairs(P["pairs"])
            write_adjudication_template(dis, pairs, la, lb, P["adjudication"])
            print("[calib] adjudication template -> %s" % P["adjudication"],
                  flush=True)

    elif a.cmd == "finalize":
        pairs, meta = load_pairs(P["pairs"])
        la, lb = load_labels(Path(a.a)), load_labels(Path(a.b))
        adj = Path(a.adjudication) if Path(a.adjudication).exists() else None
        info = finalize_labels(pairs, la, lb, adj)
        save_pairs(pairs, P["pairs"],
                   dict({k: v for k, v in meta.items()
                         if k not in ("created", "n", "labels_finalized")},
                        labeling=info))
        print("[calib] labels finalized: kappa=%.4f, %d adjudicated -> %s"
              % (info["cohens_kappa"], len(info["adjudicated_ids"]),
                 P["pairs"]), flush=True)

    elif a.cmd == "score":
        pairs, meta = load_pairs(P["pairs"])
        if not meta.get("labels_finalized"):
            print("[calib] REFUSING to score: labels not finalized "
                  "(blind protocol ordering)", file=sys.stderr)
            return 2
        if a.stub:
            from oracle import StubEntailmentModel
            hhem = mnli = StubEntailmentModel()
        else:
            from oracle import (DebertaMNLIEntailmentModel,
                                HHEMEntailmentModel)
            hhem, mnli = HHEMEntailmentModel(), DebertaMNLIEntailmentModel()
        rows = score_pairs(pairs, hhem, mnli)
        summary = summarize(rows, kappa_info=meta.get("labeling"))
        if a.stub:
            summary["STUB_RUN"] = True
        write_score_artifacts(rows, summary, Path(a.out_dir))
        print("[calib] scored %d pairs -> %s" % (len(rows), a.out_dir),
              flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
