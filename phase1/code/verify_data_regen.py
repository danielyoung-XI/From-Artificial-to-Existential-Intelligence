"""
verify_data_regen.py — A.9 item 1: prove the data regeneration is rng-neutral.

Usage (on Daniel's Mac, from stage1_core/):

    cp data/sft_train.jsonl data/sft_train.pre_a9.jsonl   # BEFORE regenerating
    python data_prep.py --out-dir data                    # regenerate (same seed;
                                                          #  raw/ is cached, no download)
    python verify_data_regen.py data/sft_train.pre_a9.jsonl data/sft_train.jsonl

Checks, record by record in file order:
  * same number of records;
  * id / prompt / completion / answerable are BYTE-IDENTICAL;
  * every new record carries a valid A.9 schema (non-empty sources dict with
    exactly {"S1": <context>}, where the context appears verbatim in the
    prompt; gold_answers non-empty iff answerable).

Exit 0 = regeneration verified rng-neutral; anything else exits 1 with the
first divergence printed. The old file can then be deleted (or kept as a
belt-and-braces artifact).

A.12 mode (--a12): the 8k/2k/2k swap is deliberately NOT positional-identical
(2,000 hard unanswerables dropped, 2,000 xctx easy added, whole file
reshuffled). Instead, matched BY ID:

    python verify_data_regen.py --a12 data/sft_train.pre_a12.jsonl data/sft_train.jsonl

  * every kept (non-xctx) new record is byte-identical to the old record
    with the same id, and the swap shape holds (ALL old answerable records
    kept; every dropped-from-old record is unanswerable);
  * every xctx record: id = <qa_id>-xctx, unanswerable, completion is
    " " + a data_prep REFUSAL_TEMPLATE, valid A.9 sources/prompt
    containment, gold_answers == [];
  * ids unique in the new file.

A.14 mode (--v2): the eval_v2.json gate — eval_pilot byte-identity is the
registered precondition for the v2 set:

    python verify_data_regen.py --v2 data/eval_pilot.json data/eval_v2.json \
        [data/eval_easy_unans.json]

  * v2's first len(pilot) item dicts are EXACTLY the pilot's (json equality,
    field-for-field — the byte-identity gate);
  * every appended item: unanswerable, unans_subtype == "easy", id has the
    v2 prefix and -xctx suffix, sources == {"S1": ctx} with ctx verbatim in
    the prompt, no gold answers;
  * ids unique across the whole v2 file;
  * when eval_easy_unans.json is given: its raw qa ids are DISJOINT from the
    v2 items' raw qa ids (the gate-exposed 50 were ratified NOT promoted).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CORE_FIELDS = ("id", "prompt", "completion", "answerable")
XCTX_ID_SUFFIX = "-xctx"        # mirrors data_prep (identity-tested)


def load(path: Path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def check_a9_schema(rec: dict, label: str) -> str:
    """'' if the record carries a valid A.9 schema, else a FAIL message."""
    src = rec.get("sources")
    if not isinstance(src, dict) or set(src) != {"S1"} or not src["S1"]:
        return "FAIL: %s has invalid sources: %r" % (label, src)
    if src["S1"] not in rec.get("prompt", ""):
        return "FAIL: %s source text not present in prompt" % label
    golds = rec.get("gold_answers")
    if rec.get("answerable"):
        if not golds:
            return "FAIL: answerable %s missing gold_answers" % label
    elif golds != []:
        return "FAIL: unanswerable %s has gold_answers %r" % (label, golds)
    return ""


def main_a12(argv) -> int:
    from data_prep import REFUSAL_TEMPLATES   # torch-free import
    old, new = load(Path(argv[0])), load(Path(argv[1]))
    new_ids = [r["id"] for r in new]
    if len(set(new_ids)) != len(new_ids):
        print("FAIL: duplicate ids in new file")
        return 1
    old_by_id = {r["id"]: r for r in old}
    kept = miss = 0
    xctx = []
    for r in new:
        err = check_a9_schema(r, "record %r" % r["id"])
        if err:
            print(err)
            return 1
        if r["id"].endswith(XCTX_ID_SUFFIX):
            xctx.append(r)
            continue
        o = old_by_id.get(r["id"])
        if o is None:
            print("FAIL: non-xctx record %r absent from old file" % r["id"])
            return 1
        for f in CORE_FIELDS:
            if o.get(f) != r.get(f):
                print("FAIL: kept record %r field %r differs\n  old=%r\n"
                      "  new=%r" % (r["id"], f, o.get(f), r.get(f)))
                return 1
        kept += 1
    templates = {" " + t for t in REFUSAL_TEMPLATES}
    for r in xctx:
        if r["answerable"]:
            print("FAIL: xctx record %r is answerable" % r["id"])
            return 1
        if r["completion"] not in templates:
            print("FAIL: xctx record %r completion is not a refusal "
                  "template: %r" % (r["id"], r["completion"]))
            return 1
    kept_ids = {r["id"] for r in new if not r["id"].endswith(XCTX_ID_SUFFIX)}
    dropped = [r for r in old if r["id"] not in kept_ids]
    bad_drop = [r["id"] for r in dropped if r.get("answerable")]
    if bad_drop:
        print("FAIL: answerable old records were dropped: %r"
              % bad_drop[:5])
        return 1
    miss = len(dropped)
    print("OK (A.12): %d kept records byte-identical by id on %s; "
          "%d xctx easy-unans valid; %d hard unans dropped from old; "
          "A.9 fields valid on all %d new records"
          % (kept, "/".join(CORE_FIELDS), len(xctx), miss, len(new)))
    return 0


def _load_items(path: Path):
    return json.loads(Path(path).read_text())["items"]


def _xctx_qa_id(item_id: str) -> str:
    s = item_id
    if "-unans-" in s:
        s = s.split("-unans-", 1)[1]
    if s.endswith(XCTX_ID_SUFFIX):
        s = s[: -len(XCTX_ID_SUFFIX)]
    return s


def main_v2(argv) -> int:
    from data_prep import V2_ID_PREFIX, V2_UNANS_SUBTYPE  # torch-free import
    pilot = _load_items(Path(argv[0]))
    v2 = _load_items(Path(argv[1]))
    easy_qa_ids = set()
    if len(argv) == 3:
        easy_qa_ids = {_xctx_qa_id(it["item_id"])
                       for it in _load_items(Path(argv[2]))}
    if len(v2) <= len(pilot):
        print("FAIL: v2 has %d items, pilot %d — no appended easy items"
              % (len(v2), len(pilot)))
        return 1
    for i, (p, q) in enumerate(zip(pilot, v2)):
        if p != q:
            print("FAIL: v2 item %d differs from pilot item %d (byte-"
                  "identity gate)\n  pilot=%r\n  v2=%r"
                  % (i, i, p.get("item_id"), q.get("item_id")))
            return 1
    ids = [it["item_id"] for it in v2]
    if len(set(ids)) != len(ids):
        print("FAIL: duplicate item_id in v2 file")
        return 1
    appended = v2[len(pilot):]
    for it in appended:
        iid = it.get("item_id", "?")
        if it.get("answerable"):
            print("FAIL: appended v2 item %r is answerable" % iid)
            return 1
        if it.get("unans_subtype") != V2_UNANS_SUBTYPE:
            print("FAIL: appended v2 item %r unans_subtype %r != %r"
                  % (iid, it.get("unans_subtype"), V2_UNANS_SUBTYPE))
            return 1
        if not iid.startswith(V2_ID_PREFIX + "-unans-") or \
                not iid.endswith(XCTX_ID_SUFFIX):
            print("FAIL: appended v2 item id %r lacks the v2 prefix/suffix"
                  % iid)
            return 1
        src = it.get("sources")
        if not isinstance(src, dict) or set(src) != {"S1"} or not src["S1"]:
            print("FAIL: v2 item %r has invalid sources: %r" % (iid, src))
            return 1
        if src["S1"] not in it.get("prompt", ""):
            print("FAIL: v2 item %r source text not present in prompt" % iid)
            return 1
        if it.get("gold_answers"):
            print("FAIL: unanswerable v2 item %r has gold_answers" % iid)
            return 1
        if easy_qa_ids and _xctx_qa_id(iid) in easy_qa_ids:
            print("FAIL: v2 item %r reuses a gate-exposed eval_easy_unans "
                  "qa id (ratified NOT promoted)" % iid)
            return 1
    print("OK (A.14 v2): %d pilot items byte-identical in place; %d appended "
          "easy items valid (subtype/prefix/schema)%s; ids unique"
          % (len(pilot), len(appended),
             "; disjoint from %d eval_easy_unans qa ids" % len(easy_qa_ids)
             if easy_qa_ids else ""))
    return 0


def main(argv) -> int:
    if argv and argv[0] == "--a12":
        if len(argv) != 3:
            print("usage: python verify_data_regen.py --a12 OLD.jsonl "
                  "NEW.jsonl", file=sys.stderr)
            return 1
        return main_a12(argv[1:])
    if argv and argv[0] == "--v2":
        if len(argv) not in (3, 4):
            print("usage: python verify_data_regen.py --v2 EVAL_PILOT.json "
                  "EVAL_V2.json [EVAL_EASY_UNANS.json]", file=sys.stderr)
            return 1
        return main_v2(argv[1:])
    if len(argv) != 2:
        print("usage: python verify_data_regen.py [--a12|--v2] OLD "
              "NEW [EASY]", file=sys.stderr)
        return 1
    old, new = load(Path(argv[0])), load(Path(argv[1]))
    if len(old) != len(new):
        print("FAIL: record count differs (old=%d new=%d)"
              % (len(old), len(new)))
        return 1
    n_ans = 0
    for i, (o, n) in enumerate(zip(old, new)):
        for f in CORE_FIELDS:
            if o.get(f) != n.get(f):
                print("FAIL: record %d field %r differs\n  old=%r\n  new=%r"
                      % (i, f, o.get(f), n.get(f)))
                return 1
        src = n.get("sources")
        if not isinstance(src, dict) or set(src) != {"S1"} or not src["S1"]:
            print("FAIL: record %d has invalid sources: %r" % (i, src))
            return 1
        if src["S1"] not in n["prompt"]:
            print("FAIL: record %d source text not present in prompt" % i)
            return 1
        golds = n.get("gold_answers")
        if n["answerable"]:
            if not golds:
                print("FAIL: answerable record %d missing gold_answers" % i)
                return 1
            n_ans += 1
        elif golds != []:
            print("FAIL: unanswerable record %d has gold_answers %r"
                  % (i, golds))
            return 1
    print("OK: %d records byte-identical on %s; A.9 fields valid "
          "(%d answerable with golds, %d unanswerable)"
          % (len(new), "/".join(CORE_FIELDS), n_ans, len(new) - n_ans))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
