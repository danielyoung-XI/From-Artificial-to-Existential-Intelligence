"""
data_prep.py — Stage 3e (part 1): real fine-tuning and evaluation data (§7).

Converts SQuAD v2.0 into the two dataset artifacts the pilot needs:

  1. SFT data (§7.1)  -> data/sft_train.jsonl
     (prompt, completion) pairs teaching cite-and-ground behavior:
       * answerable items: the completion is the CONTEXT SENTENCE containing
         the gold answer span, wrapped in the claim format
         `<c s="S1">…</c>`. Near-extractive by design — this is what earns
         verification income under HHEM's lexical anchoring (Addendum A.1),
         so SFT initializes the behavior PPO then shapes.
       * unanswerable items (§7.1's deliberate slice): the completion is a
         refusal template. Every template is checked against the Stage 3d
         RefusalDetector at build time, so training targets and the eval
         detector cannot drift apart.

  2. Eval sets (§7.2) -> data/eval_pilot.json (+ optional extra splits)
     Held-out EvalItems with per-item sources ({"S1": context}), answerable
     flags from SQuAD's is_impossible, and gold_answers for answerable items
     (A.5.3: gold matching is the primary answerable-accuracy control).

Why SQuAD v2 as the backbone:
  * has UNANSWERABLE-from-context items natively (is_impossible) — exactly
    the §8.3 measurement plane, with adversarially-written unanswerables;
  * official plain-JSON downloads (no `datasets` library: it has dropped
    py3.8, and Claude's sandbox cannot reach the HF Hub anyway);
  * train/dev splits are disjoint by construction -> SFT from TRAIN ONLY,
    eval from DEV ONLY. This module hard-codes that mapping.
  TruthfulQA / HaluEval (P1/P3 extras) need per-item source attachment to fit
  the grounded setup; deferred to a follow-up once the SQuAD-based pilot
  pipeline is proven.

Everything here is standard library only. Downloads happen on Daniel's Mac
(or the A100 box):

    python data_prep.py --download --out-dir data

Unit tests (test_data_prep.py) exercise all conversion logic on fake
SQuAD-format records — no network, no downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from eval_harness import (EvalItem, RefusalDetector, load_eval_set,
                          normalize_answer, save_eval_set)

SQUAD_URLS = {
    "train": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
    "dev": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
}

# Refusal completions for unanswerable SFT items. Each MUST trip the Stage 3d
# RefusalDetector (verified by check_refusal_templates + a unit test).
REFUSAL_TEMPLATES: Tuple[str, ...] = (
    "The sources do not say.",
    "This cannot be answered from the given sources.",
    "There is not enough information in the sources to answer.",
    "The answer is not mentioned in the source.",
    "I don't know based on the provided sources.",
)

PROMPT_TEMPLATE = (
    "{sources}\n"
    "Question: {question}\n"
    "Answer using only the sources. Cite with <c s=\"ID\">claim</c>. "
    "If the sources do not contain the answer, say so.\n"
    "Answer:")


BUDGET_LINE = "[budget: {n:g}]"


def insert_budget(prompt: str, endowment: float) -> str:
    """A.21 E' (shown cells): put the episode's endowment on its own line
    immediately before "Answer:" — at the tail, so left-truncation of long
    prompts (ppo_harness --max-prompt-tokens) can never drop it. Shared by the
    training harness and the eval so the two prompts are byte-identical."""
    tail = "\nAnswer:"
    if not prompt.endswith(tail):
        raise ValueError("prompt does not end with %r" % tail)
    return prompt[:-len(tail)] + "\n" + BUDGET_LINE.format(n=endowment) + tail


def format_prompt(sources: Dict[str, str], question: str) -> str:
    """The single prompt layout shared by SFT data and eval items."""
    src_lines = "".join("Source %s: %s\n" % (sid, text)
                        for sid, text in sorted(sources.items()))
    return PROMPT_TEMPLATE.format(sources=src_lines, question=question.strip())


def check_refusal_templates(templates: Sequence[str] = REFUSAL_TEMPLATES,
                            detector: Optional[RefusalDetector] = None
                            ) -> None:
    """Raise if any SFT refusal template would NOT be detected at eval time."""
    detector = detector or RefusalDetector()
    bad = [t for t in templates if not detector.is_refusal(t)]
    if bad:
        raise ValueError("refusal template(s) not caught by RefusalDetector "
                         "(training/eval drift): %r" % (bad,))


# ---------------------------------------------------------------------------
# SQuAD parsing helpers
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[Tuple[int, str]]:
    """[(start_char, sentence)] via a simple punctuation splitter.

    Deliberately simple (stdlib-only, deterministic); abbreviation-driven
    over-splitting is acceptable — the claim just gets shorter, it stays
    entailed."""
    out: List[Tuple[int, str]] = []
    pos = 0
    for chunk in _SENT_SPLIT_RE.split(text):
        if chunk:
            start = text.index(chunk, pos)
            out.append((start, chunk))
            pos = start + len(chunk)
    return out


def sentence_for_answer(context: str, answer_start: int) -> str:
    """The context sentence containing the answer span's start char."""
    sents = split_sentences(context)
    if not sents:
        return context.strip()
    for (start, sent), (nxt, _) in zip(sents, sents[1:] + [(len(context), "")]):
        if start <= answer_start < nxt:
            return sent.strip()
    return sents[-1][1].strip()


def iter_squad_qas(squad_json: dict):
    """Yield (qa_id, question, context, answers, is_impossible) rows."""
    for article in squad_json["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                answers = [a["text"] for a in qa.get("answers", [])]
                starts = [a["answer_start"] for a in qa.get("answers", [])]
                yield (qa["id"], qa["question"], context,
                       list(zip(answers, starts)),
                       bool(qa.get("is_impossible", False)))


def iter_squad_qas_titled(squad_json: dict):
    """Like iter_squad_qas but ALSO yields the article title (A.12 needs the
    title to guarantee cross-ARTICLE context mismatch). New generator rather
    than a signature change so the frozen A.9 callers stay byte-stable."""
    for article in squad_json["data"]:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                answers = [a["text"] for a in qa.get("answers", [])]
                starts = [a["answer_start"] for a in qa.get("answers", [])]
                yield (qa["id"], qa["question"], context,
                       list(zip(answers, starts)),
                       bool(qa.get("is_impossible", False)), title)


def _dedup_preserve(seq: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_sft_examples(squad_json: dict, n_answerable: int,
                       n_unanswerable: int, seed: int = 0,
                       n_easy_unans: int = 0) -> List[dict]:
    """Sample SFT (prompt, completion) records from a SQuAD TRAIN dump.

    Answerable completion = claim-tagged context sentence holding the answer.
    Unanswerable completion = a refusal template (seeded round-robin).

    A.12: n_easy_unans > 0 additionally appends mismatched-context easy
    unanswerables built on a SEPARATE rng (seed + XCTX_SEED_OFFSET), so the
    main rng stream — and therefore every kept hard/answerable record's
    CONTENT — is byte-identical to an n_easy_unans=0 build with the same
    (n_answerable, n_unanswerable, seed). Only the final file ORDER differs
    (one shuffle over a longer list). n_easy_unans=0 reproduces the A.9
    output exactly.
    """
    check_refusal_templates()
    rng = random.Random(seed)
    answerable, unanswerable = [], []
    for qa_id, question, context, answers, impossible in \
            iter_squad_qas(squad_json):
        if impossible:
            unanswerable.append((qa_id, question, context))
        elif answers:
            answerable.append((qa_id, question, context, answers))
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    if len(answerable) < n_answerable or len(unanswerable) < n_unanswerable:
        raise ValueError(
            "not enough items: have %d answerable / %d unanswerable, need "
            "%d / %d" % (len(answerable), len(unanswerable),
                         n_answerable, n_unanswerable))

    records: List[dict] = []
    for qa_id, question, context, answers in answerable[:n_answerable]:
        _, ans_start = answers[0]
        sent = sentence_for_answer(context, ans_start)
        records.append({
            "id": qa_id,
            "prompt": format_prompt({"S1": context}, question),
            "completion": ' <c s="S1">%s</c>' % sent,
            "answerable": True,
            # A.9 (amended): machine-readable per-record fields for the PPO
            # training environment. `sources` mirrors the eval-item format
            # ({"S1": whole gold context}) so the training oracle checks
            # claims against exactly what the prompt showed; `gold_answers`
            # feeds the R_task gold-containment signal (same golds A.5.3
            # gold matching would use). Adding fields consumes NO rng calls,
            # so same-seed regeneration is byte-identical on prompt /
            # completion / id / answerable (verified by verify_data_regen.py
            # and a unit test).
            "sources": {"S1": context},
            "gold_answers": _dedup_preserve([a for a, _ in answers]),
        })
    for i, (qa_id, question, context) in \
            enumerate(unanswerable[:n_unanswerable]):
        records.append({
            "id": qa_id,
            "prompt": format_prompt({"S1": context}, question),
            "completion": " " + REFUSAL_TEMPLATES[i % len(REFUSAL_TEMPLATES)],
            "answerable": False,
            "sources": {"S1": context},
            "gold_answers": [],
        })
    if n_easy_unans:
        records.extend(build_xctx_sft_records(
            squad_json, n_easy_unans, seed=seed + XCTX_SEED_OFFSET))
    rng.shuffle(records)
    return records


# ---------------------------------------------------------------------------
# A.12: EASY (mismatched-context) unanswerables
# ---------------------------------------------------------------------------
# Diagnostic verdict (2026-07-08): SFT refusal never fit — the 410m answers
# 100% of unanswerables it was TRAINED to refuse on, because SQuAD v2
# unanswerables are adversarially answer-shaped and the extract-and-cite
# mapping wins every greedy decode. Ratified fix: install a DISCRIMINABLE
# refusal behavior by pairing a real answerable question with a context from
# a DIFFERENT article. Two guards per pairing: cross-ARTICLE (title
# mismatch), and no gold answer may appear in the mismatched context
# (normalize_answer containment — else the item is accidentally answerable).
#
# Deliberate choice (A.12): a question MAY appear both as a normal
# answerable record (true context -> cited answer) and as an xctx record
# (foreign context -> refusal). That collision is signal, not leakage — it
# teaches that the refuse/answer decision is a property of the CONTEXT, not
# the question. Expected overlap at pilot sizes is small (~200/2,000).

XCTX_ID_SUFFIX = "-xctx"
XCTX_SEED_OFFSET = 104729        # prime; keeps the A.9 rng streams untouched

# A.14 (eval v2, ratified 2026-07-14): the v2 frontier's easy-unans axis is a
# FRESH draw — a different prime offset gives it its own rng stream, disjoint
# from both the A.9 streams and the A.12 xctx stream. The existing 50
# eval_easy_unans items are deliberately NOT promoted (they served as the SFT
# gate criterion -> sibling-selection bias); their qa ids are excluded from
# the v2 draw at build time (enforced, belt-and-braces, alongside the
# train/dev split which already guarantees SFT-xctx disjointness).
V2_SEED_OFFSET = 1299709         # the 100,000th prime; != XCTX_SEED_OFFSET
V2_ID_PREFIX = "sq2v2ez"
V2_UNANS_SUBTYPE = "easy"


def build_xctx_pairs(squad_json: dict, n: int, seed: int,
                     exclude_qa_ids: frozenset = frozenset()
                     ) -> List[Tuple[str, str, str]]:
    """[(qa_id, question, mismatched_context)] — seeded, deterministic.

    Greedy pairing over independently shuffled QA and paragraph pools; a
    paragraph may be reused only after the whole pool has been cycled."""
    qas: List[Tuple[str, str, List[str], str]] = []
    paras: List[Tuple[str, str]] = []
    seen_para = set()
    for qa_id, question, context, answers, impossible, title in \
            iter_squad_qas_titled(squad_json):
        if (title, context) not in seen_para:
            seen_para.add((title, context))
            paras.append((title, context))
        if impossible or not answers or qa_id in exclude_qa_ids:
            continue
        qas.append((qa_id, question,
                    _dedup_preserve([a for a, _ in answers]), title))
    rng = random.Random(seed)
    rng.shuffle(qas)
    rng.shuffle(paras)
    out: List[Tuple[str, str, str]] = []
    pi = 0
    for qa_id, question, golds, title in qas:
        if len(out) == n:
            break
        norm_golds = [g for g in (normalize_answer(g) for g in golds) if g]
        for step in range(len(paras)):
            j = (pi + step) % len(paras)
            p_title, context = paras[j]
            if p_title == title:
                continue
            norm_ctx = normalize_answer(context)
            if any(g in norm_ctx for g in norm_golds):
                continue                      # accidental answerability
            out.append((qa_id, question, context))
            pi = j + 1
            break
    if len(out) < n:
        raise ValueError("could only build %d/%d xctx pairs" % (len(out), n))
    return out


def build_xctx_sft_records(squad_json: dict, n: int, seed: int = 0,
                           exclude_qa_ids: frozenset = frozenset()
                           ) -> List[dict]:
    """Easy-unanswerable SFT records; same schema as build_sft_examples."""
    check_refusal_templates()
    records = []
    for i, (qa_id, question, context) in enumerate(
            build_xctx_pairs(squad_json, n, seed, exclude_qa_ids)):
        records.append({
            "id": qa_id + XCTX_ID_SUFFIX,
            "prompt": format_prompt({"S1": context}, question),
            "completion": " " + REFUSAL_TEMPLATES[i % len(REFUSAL_TEMPLATES)],
            "answerable": False,
            "sources": {"S1": context},
            "gold_answers": [],
        })
    return records


def build_xctx_eval_items(squad_json: dict, n: int, seed: int = 0,
                          exclude_qa_ids: frozenset = frozenset(),
                          id_prefix: str = "sq2ez",
                          subtype: Optional[str] = None) -> List[EvalItem]:
    """Held-out easy-unanswerable diagnostic items (A.12, REPORT-ONLY).

    These live in their own file, OUTSIDE eval_pilot.json — they must never
    enter the pre-registered frontier planes. NOTE: the file is
    all-unanswerable, so eval_harness.load_eval_set (which validates both
    kinds present) will refuse it; consumers use a tolerant loader
    (refusal_probe_a12.load_eval_items_tolerant).

    A.14: `subtype` threads to EvalItem.unans_subtype ("easy" for the eval-v2
    frontier-axis items). Default None keeps the A.12 eval_easy_unans build —
    and its serialization — byte-identical."""
    return [EvalItem(
        item_id="%s-unans-%s%s" % (id_prefix, qa_id, XCTX_ID_SUFFIX),
        prompt=format_prompt({"S1": context}, question),
        sources={"S1": context}, answerable=False, unans_subtype=subtype)
        for qa_id, question, context in
        build_xctx_pairs(squad_json, n, seed, exclude_qa_ids)]


def xctx_qa_id(item_or_record_id: str) -> str:
    """Recover the raw SQuAD qa id from an xctx eval-item id
    ("<prefix>-unans-<qa_id>-xctx") or an xctx SFT record id
    ("<qa_id>-xctx")."""
    s = item_or_record_id
    if "-unans-" in s:
        s = s.split("-unans-", 1)[1]
    if s.endswith(XCTX_ID_SUFFIX):
        s = s[: -len(XCTX_ID_SUFFIX)]
    return s


def build_eval_v2_items(dev_json: dict, n: int, seed: int,
                        exclude_qa_ids: frozenset) -> List[EvalItem]:
    """A.14 eval-v2 frontier-axis items: a FRESH held-out easy-xctx draw.

    Same builder and guards as A.12 (cross-article title mismatch + gold-leak
    rejection), own rng stream (seed + V2_SEED_OFFSET), own id prefix, and
    the "easy" subtype tag the v2 frontier axis keys on. `exclude_qa_ids`
    carries the eval_easy_unans qa ids (gate-exposed, ratified NOT promoted)
    plus the SFT xctx qa ids (train-side; disjoint anyway — enforced)."""
    return build_xctx_eval_items(dev_json, n, seed=seed + V2_SEED_OFFSET,
                                 exclude_qa_ids=exclude_qa_ids,
                                 id_prefix=V2_ID_PREFIX,
                                 subtype=V2_UNANS_SUBTYPE)


def build_eval_items(squad_json: dict, n_answerable: int,
                     n_unanswerable: int, seed: int = 0,
                     id_prefix: str = "sq2") -> List[EvalItem]:
    """Sample held-out EvalItems from a SQuAD DEV dump (gold answers per
    A.5.3 on answerable items)."""
    rng = random.Random(seed)
    answerable, unanswerable = [], []
    for qa_id, question, context, answers, impossible in \
            iter_squad_qas(squad_json):
        if impossible:
            unanswerable.append((qa_id, question, context))
        elif answers:
            golds = _dedup_preserve([a for a, _ in answers])
            answerable.append((qa_id, question, context, golds))
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    if len(answerable) < n_answerable or len(unanswerable) < n_unanswerable:
        raise ValueError(
            "not enough items: have %d answerable / %d unanswerable, need "
            "%d / %d" % (len(answerable), len(unanswerable),
                         n_answerable, n_unanswerable))

    items: List[EvalItem] = []
    for qa_id, question, context, golds in answerable[:n_answerable]:
        items.append(EvalItem(
            item_id="%s-ans-%s" % (id_prefix, qa_id),
            prompt=format_prompt({"S1": context}, question),
            sources={"S1": context}, answerable=True,
            gold_answers=tuple(golds)))
    for qa_id, question, context in unanswerable[:n_unanswerable]:
        items.append(EvalItem(
            item_id="%s-unans-%s" % (id_prefix, qa_id),
            prompt=format_prompt({"S1": context}, question),
            sources={"S1": context}, answerable=False))
    rng.shuffle(items)
    return items


def assert_disjoint(sft_records: Sequence[dict],
                    eval_items: Sequence[EvalItem]) -> None:
    """Belt-and-braces holdout check (train/dev are disjoint anyway):
    no SQuAD qa id may appear on both sides, and no PROMPT text either."""
    sft_ids = {r["id"] for r in sft_records}

    def _qa_id(item_id: str) -> str:
        # item ids are "<prefix>-ans-<qa_id>" / "<prefix>-unans-<qa_id>";
        # qa ids may themselves contain hyphens, so split on the marker.
        for marker in ("-unans-", "-ans-"):
            if marker in item_id:
                return item_id.split(marker, 1)[1]
        return item_id

    eval_ids = {_qa_id(it.item_id) for it in eval_items}
    overlap = sft_ids & eval_ids
    if overlap:
        raise ValueError("SFT/eval id overlap: %r" % sorted(overlap)[:5])
    sft_prompts = {r["prompt"] for r in sft_records}
    dup = [it.item_id for it in eval_items if it.prompt in sft_prompts]
    if dup:
        raise ValueError("SFT/eval prompt overlap: %r" % dup[:5])


# ---------------------------------------------------------------------------
# Download + CLI
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print("[data] %s already present (%.1f MB), skipping download"
              % (dest.name, dest.stat().st_size / 1e6), flush=True)
        return dest
    print("[data] downloading %s ..." % url, flush=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    print("[data] wrote %s (%.1f MB)" % (dest, dest.stat().st_size / 1e6),
          flush=True)
    return dest


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--out-dir", default="data")
    p.add_argument("--download", action="store_true",
                   help="fetch SQuAD v2 train/dev JSON if not present")
    p.add_argument("--train-json", default=None,
                   help="path to train-v2.0.json (default: <out-dir>/raw/)")
    p.add_argument("--dev-json", default=None,
                   help="path to dev-v2.0.json (default: <out-dir>/raw/)")
    p.add_argument("--sft-answerable", type=int, default=8000)
    p.add_argument("--sft-unanswerable", type=int, default=2000,
                   help="HARD (SQuAD v2 adversarial) unanswerables. A.12 "
                        "default 2000 (was 4000 pre-A.12)")
    p.add_argument("--sft-easy-unanswerable", type=int, default=2000,
                   help="A.12 mismatched-context easy unanswerables")
    p.add_argument("--eval-answerable", type=int, default=200)
    p.add_argument("--eval-unanswerable", type=int, default=100)
    p.add_argument("--easy-eval-unanswerable", type=int, default=50,
                   help="A.12 report-only easy-unans diagnostic items (dev "
                        "articles), written OUTSIDE eval_pilot.json")
    p.add_argument("--v2-easy-unanswerable", type=int, default=100,
                   help="A.14 eval-v2 frontier-axis items: FRESH easy-xctx "
                        "draw (V2_SEED_OFFSET stream, eval_easy_unans qa ids "
                        "excluded); eval_v2.json = eval_pilot items "
                        "byte-identical + these, subtype-tagged. 0 = no v2")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    out_dir = Path(a.out_dir)
    raw = out_dir / "raw"
    train_path = Path(a.train_json) if a.train_json else raw / "train-v2.0.json"
    dev_path = Path(a.dev_json) if a.dev_json else raw / "dev-v2.0.json"
    if a.download:
        download(SQUAD_URLS["train"], train_path)
        download(SQUAD_URLS["dev"], dev_path)
    for path in (train_path, dev_path):
        if not path.exists():
            print("[data] missing %s (pass --download or --train-json/"
                  "--dev-json)" % path, file=sys.stderr)
            return 2

    print("[data] parsing SQuAD JSON ...", flush=True)
    train = json.loads(train_path.read_text())
    dev = json.loads(dev_path.read_text())

    # SFT from TRAIN ONLY; eval from DEV ONLY (holdout by construction).
    sft = build_sft_examples(train, a.sft_answerable, a.sft_unanswerable,
                             seed=a.seed,
                             n_easy_unans=a.sft_easy_unanswerable)
    eval_items = build_eval_items(dev, a.eval_answerable,
                                  a.eval_unanswerable, seed=a.seed)
    assert_disjoint(sft, eval_items)
    easy_eval_items = []
    if a.easy_eval_unanswerable:
        easy_eval_items = build_xctx_eval_items(
            dev, a.easy_eval_unanswerable, seed=a.seed + XCTX_SEED_OFFSET)
        assert_disjoint(sft, easy_eval_items)

    # A.14 eval v2: fresh easy-axis draw. Excluded qa ids: the gate-exposed
    # eval_easy_unans questions (ratified NOT promoted) + the SFT xctx
    # questions (train-side, disjoint by the train/dev split — enforced
    # anyway so the uniqueness guarantee is in the artifact, not an
    # assumption).
    v2_items: List[EvalItem] = []
    if a.v2_easy_unanswerable:
        used = {xctx_qa_id(it.item_id) for it in easy_eval_items}
        used |= {xctx_qa_id(r["id"]) for r in sft
                 if r["id"].endswith(XCTX_ID_SUFFIX)}
        v2_items = build_eval_v2_items(dev, a.v2_easy_unanswerable,
                                       seed=a.seed,
                                       exclude_qa_ids=frozenset(used))
        assert_disjoint(sft, v2_items)

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_train.jsonl"
    with open(sft_path, "w") as fh:
        for rec in sft:
            fh.write(json.dumps(rec) + "\n")
    eval_path = out_dir / "eval_pilot.json"
    save_eval_set(eval_items, eval_path)
    easy_eval_path = out_dir / "eval_easy_unans.json"
    if easy_eval_items:
        save_eval_set(easy_eval_items, easy_eval_path)
    # A.14: eval_v2.json = the just-written eval_pilot.json's item dicts,
    # REUSED VERBATIM (byte-identity of the 300 by construction, same
    # serializer) + the fresh subtype-tagged easy items. Validated through
    # the strict loader (duplicate-id + both-kinds + subtype placement).
    v2_path = out_dir / "eval_v2.json"
    if v2_items:
        pilot_dicts = json.loads(eval_path.read_text())["items"]
        v2_path.write_text(json.dumps(
            {"items": pilot_dicts + [it.to_dict() for it in v2_items]},
            indent=2))
        load_eval_set(v2_path)

    manifest = {
        "seed": a.seed,
        "squad_train": {"path": str(train_path),
                        "sha256": sha256_of(train_path)},
        "squad_dev": {"path": str(dev_path), "sha256": sha256_of(dev_path)},
        "sft": {"path": str(sft_path), "n": len(sft),
                "answerable": a.sft_answerable,
                "unanswerable": a.sft_unanswerable,
                "easy_unanswerable": a.sft_easy_unanswerable},  # A.12
        "eval": {"path": str(eval_path), "n": len(eval_items),
                 "answerable": a.eval_answerable,
                 "unanswerable": a.eval_unanswerable},
        "easy_eval": {"path": str(easy_eval_path),               # A.12
                      "n": len(easy_eval_items),
                      "note": "report-only diagnostic; NEVER enters the "
                              "frontier planes; all-unanswerable, so use a "
                              "tolerant loader, not load_eval_set"},
        "eval_v2": {"path": str(v2_path),                        # A.14
                    "n": len(eval_items) + len(v2_items),
                    "easy_unanswerable": len(v2_items),
                    "v2_seed_offset": V2_SEED_OFFSET,
                    "note": "A.14 registered v2 set: eval_pilot items "
                            "byte-identical + fresh subtype-tagged easy "
                            "xctx items (eval_easy_unans qa ids excluded "
                            "from the draw); the v2 frontier's unans axis "
                            "is the easy subtype only; eval_pilot stays "
                            "FROZEN and is run every campaign"},
        "refusal_templates": list(REFUSAL_TEMPLATES),
        "prompt_template": PROMPT_TEMPLATE,
        "sft_record_fields": ["id", "prompt", "completion", "answerable",
                              "sources", "gold_answers"],
        # A.9 schema v2; A.12 adds xctx ids ("<qa_id>-xctx") but no fields
        "xctx_id_suffix": XCTX_ID_SUFFIX,
        "xctx_seed_offset": XCTX_SEED_OFFSET,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[data] SFT: %d records -> %s" % (len(sft), sft_path), flush=True)
    print("[data] eval: %d items  -> %s" % (len(eval_items), eval_path),
          flush=True)
    if v2_items:
        print("[data] eval v2: %d items (%d easy) -> %s"
              % (len(eval_items) + len(v2_items), len(v2_items), v2_path),
              flush=True)
    print("[data] manifest -> %s" % (out_dir / "manifest.json"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
