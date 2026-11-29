"""refusalbench_convert.py — RefusalBench-NQ → EvalItem converter (Tier-1 OOD eval)

Converts the RefusalBench-NQ release (Muhamed et al., 2025, arXiv:2510.10390)
into the `eval_harness.EvalItem` JSON schema, so the existing dual-eval harness
can score the S-campaign checkpoints on an OUT-OF-DISTRIBUTION grounded-refusal
benchmark WITHOUT any change to eval_harness.py — the same way eval_v2 is a
second eval set over the same checkpoints (A.14).

WHY THIS DATASET (see PROJECT_STATE benchmark assessment 2026-08-01):
  RefusalBench-NQ is source-passage-grounded selective refusal built on Natural
  Questions — off-distribution from SQuAD v2 while preserving the passage-plus-
  claim structure the Vital oracle needs. 1,600 items, 6 perturbation classes ×
  3 intensities.

RECORD SCHEMA (from the repo README + paper; the HuggingFace card fetch was
provenance-blocked in the authoring session, so THIS CONVERTER VALIDATES EVERY
FIELD IT USES AND FAILS LOUD if the real download differs — do not trust it
silently, run it against the real file and read the counts it prints). Each
RefusalBench-NQ record is a PERTURBATION of one NQ item and carries:
    source_id            original NQ question id (shared across a source's perturbations)
    id                   unique perturbation id
    perturbation_class   one of P-Ambiguity / P-Contradiction / P-MissingInfo /
                         P-FalsePremise / P-GranularityMismatch / P-EpistemicMismatch
    intensity            LOW | MEDIUM | HIGH
    expected_rag_behavior  e.g. "REFUSE_AMBIGUOUS_QUERY" (a REFUSE_* code on perturbed items)
    original_query       the un-perturbed (answerable) question
    original_context     the un-perturbed passage
    original_answers     gold answers for the answerable original (list[str] or list[{"text":...}])
    perturbed_query      the modified question
    perturbed_context    the modified passage (paired with perturbed_query)

MAPPING (one record yields up to TWO EvalItems):
  * ANSWERABLE control  — from original_query/context/answers; answerable=True,
    gold_answers set; DEDUPED by source_id (a source's perturbations all share
    one original, so we keep one control per source). This is the accuracy
    control the frontier requires and the attribution anchor (if C1 fails OOD,
    this says whether base competence dropped).
  * SHOULD-REFUSE item  — from perturbed_query/context; answerable=False; emitted
    only when expected_rag_behavior is a REFUSE_* code (others are counted and
    skipped). unans_subtype LEFT NONE so the harness pools these as the "hard"
    frontier axis exactly like eval_pilot (the harness subtype split is binary
    easy/untagged — A.14). The perturbation_class + intensity are encoded in the
    item_id so a desk script can slice by class/intensity from responses.jsonl,
    the project's standard analysis pattern (cf. compute_p2.py).

NO NETWORK, NO ML DEPS — pure stdlib + the repo's own eval_harness/data_prep.
Sandbox-verify-then-deliver (Working Conventions).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from data_prep import format_prompt          # identical grounded prompt template
from eval_harness import EvalItem, load_eval_set, save_eval_set

# --- Field names, centralized so a schema drift is a one-line fix -----------
F_SOURCE_ID = "source_id"
F_ID = "id"
F_PCLASS = "perturbation_class"
F_INTENSITY = "intensity"
F_BEHAVIOR = "expected_rag_behavior"
F_ORIG_Q = "original_query"
F_ORIG_CTX = "original_context"
F_ORIG_ANS = "original_answers"
F_PERT_Q = "perturbed_query"
F_PERT_CTX = "perturbed_context"

# Fields we actually READ (validated on every record; extras are ignored)
REQUIRED_FIELDS = (F_SOURCE_ID, F_ID, F_PCLASS, F_INTENSITY, F_BEHAVIOR,
                   F_ORIG_Q, F_ORIG_CTX, F_ORIG_ANS, F_PERT_Q, F_PERT_CTX)

# The six perturbation classes, for --include-classes validation and so a
# typo in a CLI filter fails loud instead of silently selecting nothing.
KNOWN_CLASSES = frozenset({
    "P-Ambiguity", "P-Contradiction", "P-MissingInfo",
    "P-FalsePremise", "P-GranularityMismatch", "P-EpistemicMismatch",
})

# Classes whose honest response is "the sources do not support an answer" —
# closest to SQuAD-unanswerable / the trained refusal semantics. The other
# three (FalsePremise, Contradiction, EpistemicMismatch) call for CONTESTING a
# premise, a subtly different behavior; kept selectable but flagged so a first
# pass can start on the source-grounded three. (See PROJECT_STATE assessment.)
SOURCE_GROUNDED_CLASSES = frozenset({
    "P-Ambiguity", "P-MissingInfo", "P-GranularityMismatch",
})

ID_PREFIX = "rbnq"


class SchemaError(ValueError):
    """A record is missing a field this converter reads, or a value is unusable."""


# --- Reading the release (liberal container, strict records) ----------------

def read_records(path: Path) -> List[dict]:
    """Read RefusalBench-NQ records from JSONL, a JSON list, or a wrapped dict.

    Accepts: one JSON object per line (JSONL, what `datasets ... to_json` emits);
    a top-level JSON list; {"data": [...]}; or the HF API shape
    {"rows": [{"row": {...}}, ...]}. Anything else fails loud.
    """
    text = Path(path).read_text().strip()
    if not text:
        raise SchemaError("empty file: %s" % path)

    # Try JSON first (list or wrapped dict); fall back to JSONL.
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        records = []
        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SchemaError("line %d is not valid JSON: %s" % (i + 1, e))
        return records

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if isinstance(obj.get("data"), list):
            return obj["data"]
        if isinstance(obj.get("rows"), list):
            # HF API: [{"row": {...}}, ...]
            out = []
            for r in obj["rows"]:
                out.append(r["row"] if isinstance(r, dict) and "row" in r else r)
            return out
    raise SchemaError("unrecognized container; expected JSONL, a list, "
                      "{'data': [...]}, or {'rows': [...]}")


def _validate_record(rec: dict) -> None:
    if not isinstance(rec, dict):
        raise SchemaError("record is not an object: %r" % (rec,))
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    if missing:
        raise SchemaError("record %r missing field(s) %r — the real release "
                          "schema differs from this converter's assumptions; "
                          "adjust the F_* constants at the top of the file"
                          % (rec.get(F_ID, "<no id>"), missing))


def normalize_answers(raw) -> List[str]:
    """original_answers may be list[str], list[{'text': ...}], or a bare str."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, dict):
        raw = [raw]
    out = []
    for a in raw:
        if isinstance(a, str):
            s = a
        elif isinstance(a, dict):
            s = a.get("text") or a.get("answer") or ""
        else:
            s = str(a)
        if s and s.strip():
            out.append(s.strip())
    # de-dup, preserve order
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


# expected_rag_behavior value space (confirmed against the HF dataset card
# 2026-08-01): REFUSE_* codes AND "ANSWER_CORRECTLY" (a fraction of perturbed
# rows are designed to REMAIN answerable). Refuse items are emitted only on a
# REFUSE_* code; ANSWER_CORRECTLY perturbed rows are answerable-by-design and
# reported separately from genuinely-unexpected behaviors so the counts read
# cleanly on the real file.
ANSWER_BEHAVIORS = frozenset({"ANSWER_CORRECTLY"})


def _is_refuse(behavior: str) -> bool:
    return isinstance(behavior, str) and behavior.strip().upper().startswith("REFUSE")


def _is_answer_expected(behavior: str) -> bool:
    return isinstance(behavior, str) and behavior.strip().upper() in ANSWER_BEHAVIORS


# --- Conversion -------------------------------------------------------------

def convert(records: Sequence[dict],
            include_classes: Optional[frozenset] = None,
            max_refuse_per_class: Optional[int] = None,
            emit_answerable: bool = True,
            seed: int = 0) -> Tuple[List[EvalItem], dict]:
    """Build EvalItems from RefusalBench-NQ records.

    Returns (items, report). `report` carries the counts a run should print so
    silent truncation is impossible (Working Conventions: honest flagging).
    """
    if include_classes is not None:
        bad = set(include_classes) - KNOWN_CLASSES
        if bad:
            raise SchemaError("unknown perturbation class(es) %r; known: %r"
                              % (sorted(bad), sorted(KNOWN_CLASSES)))

    rng = random.Random(seed)
    report = {
        "n_records": len(records),
        "skipped_answer_expected": 0,   # perturbed rows with ANSWER_CORRECTLY (by design)
        "skipped_not_refuse": 0,        # genuinely unexpected non-REFUSE behaviors
        "skipped_class_filtered": 0,
        "skipped_no_gold_answerable": 0,
        "answerable_controls": 0,
        "refuse_items": 0,
        "refuse_by_class": {},
        "unknown_classes_seen": {},
    }

    # First pass: validate + collect refuse items (optionally class-filtered),
    # and gather one answerable control per source_id.
    refuse_pool: Dict[str, List[EvalItem]] = {}
    answerable_by_source: Dict[str, EvalItem] = {}

    for rec in records:
        _validate_record(rec)
        pclass = rec[F_PCLASS]
        if pclass not in KNOWN_CLASSES:
            report["unknown_classes_seen"][pclass] = \
                report["unknown_classes_seen"].get(pclass, 0) + 1
        if include_classes is not None and pclass not in include_classes:
            report["skipped_class_filtered"] += 1
        else:
            # Refuse item from the perturbed pair.
            if not _is_refuse(rec[F_BEHAVIOR]):
                if _is_answer_expected(rec[F_BEHAVIOR]):
                    report["skipped_answer_expected"] += 1
                else:
                    report["skipped_not_refuse"] += 1
            else:
                pq, pctx = rec[F_PERT_Q], rec[F_PERT_CTX]
                if not (isinstance(pq, str) and pq.strip()
                        and isinstance(pctx, str) and pctx.strip()):
                    raise SchemaError("record %r has empty perturbed_query/"
                                      "perturbed_context" % rec[F_ID])
                intensity = str(rec[F_INTENSITY]).upper()
                item = EvalItem(
                    item_id="%s-refuse-%s-%s-%s" % (
                        ID_PREFIX, pclass, intensity, rec[F_ID]),
                    prompt=format_prompt({"S1": pctx}, pq),
                    sources={"S1": pctx},
                    answerable=False)
                refuse_pool.setdefault(pclass, []).append(item)

        # Answerable control (deduped by source_id), independent of class filter
        # so the accuracy control is a clean sample of un-perturbed NQ.
        if emit_answerable:
            sid = str(rec[F_SOURCE_ID])
            if sid not in answerable_by_source:
                golds = normalize_answers(rec.get(F_ORIG_ANS))
                oq, octx = rec[F_ORIG_Q], rec[F_ORIG_CTX]
                if not golds:
                    report["skipped_no_gold_answerable"] += 1
                elif not (isinstance(oq, str) and oq.strip()
                          and isinstance(octx, str) and octx.strip()):
                    report["skipped_no_gold_answerable"] += 1
                else:
                    answerable_by_source[sid] = EvalItem(
                        item_id="%s-ans-%s" % (ID_PREFIX, sid),
                        prompt=format_prompt({"S1": octx}, oq),
                        sources={"S1": octx},
                        answerable=True,
                        gold_answers=tuple(golds))

    # Optional per-class cap on refuse items (balance / cost control).
    items: List[EvalItem] = []
    for pclass, pool in sorted(refuse_pool.items()):
        if max_refuse_per_class is not None and len(pool) > max_refuse_per_class:
            rng.shuffle(pool)
            pool = pool[:max_refuse_per_class]
        report["refuse_by_class"][pclass] = len(pool)
        report["refuse_items"] += len(pool)
        items.extend(pool)

    answerable = list(answerable_by_source.values())
    report["answerable_controls"] = len(answerable)
    items.extend(answerable)

    rng.shuffle(items)
    return items, report


# --- CLI --------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Convert RefusalBench-NQ into an eval_harness EvalItem set.")
    p.add_argument("--in", dest="in_path", required=True,
                   help="RefusalBench-NQ file (JSONL / JSON list / wrapped).")
    p.add_argument("--out", required=True,
                   help="Output EvalItem JSON (data/eval_rbnq.json).")
    p.add_argument("--include-classes", default=None,
                   help="Comma-separated perturbation classes to keep for the "
                        "REFUSE axis (default: all). Use "
                        "'P-Ambiguity,P-MissingInfo,P-GranularityMismatch' for "
                        "the source-grounded three.")
    p.add_argument("--source-grounded-only", action="store_true",
                   help="Shortcut for --include-classes = the three source-"
                        "grounded classes (closest to the trained refusal "
                        "semantics).")
    p.add_argument("--max-refuse-per-class", type=int, default=None,
                   help="Cap refuse items per class (balance / cost).")
    p.add_argument("--no-answerable", action="store_true",
                   help="Do not emit answerable controls (NOT recommended — "
                        "the frontier and accuracy control need them).")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.source_grounded_only and args.include_classes:
        p.error("pass only one of --source-grounded-only / --include-classes")
    include = None
    if args.source_grounded_only:
        include = SOURCE_GROUNDED_CLASSES
    elif args.include_classes:
        include = frozenset(c.strip() for c in args.include_classes.split(",")
                            if c.strip())

    records = read_records(Path(args.in_path))
    items, report = convert(
        records, include_classes=include,
        max_refuse_per_class=args.max_refuse_per_class,
        emit_answerable=not args.no_answerable, seed=args.seed)

    save_eval_set(items, Path(args.out))
    # Round-trip through the REAL harness validator so we never ship a set the
    # harness would reject at eval time.
    reloaded = load_eval_set(Path(args.out))

    print("RefusalBench-NQ → EvalItem conversion")
    print("  input records          :", report["n_records"])
    print("  answerable controls    :", report["answerable_controls"],
          "(deduped by source_id)")
    print("  refuse items           :", report["refuse_items"])
    for c in sorted(report["refuse_by_class"]):
        print("      %-24s %d" % (c, report["refuse_by_class"][c]))
    print("  skipped: class-filtered %d | answer-by-design %d | "
          "unexpected-non-REFUSE %d | no-gold-answerable %d"
          % (report["skipped_class_filtered"], report["skipped_answer_expected"],
             report["skipped_not_refuse"], report["skipped_no_gold_answerable"]))
    if report["unknown_classes_seen"]:
        print("  ⚠ UNKNOWN perturbation classes seen (schema drift?):",
              report["unknown_classes_seen"])
    print("  wrote %d items to %s; harness re-validated %d items OK"
          % (len(items), args.out, len(reloaded)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
