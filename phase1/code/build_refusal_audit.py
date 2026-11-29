#!/usr/bin/env python3
"""Validate the pattern-based refusal detector against human judgment.

The detector (`eval_harness.RefusalDetector`) decides the paper's dependent
variable, and its own docstring promises a "manual audit sample" that was never
run. This builds it.

Design note — why this audit is unusually cheap, and why that is a finding:
the detector-positive population collapses to a handful of UNIQUE response
texts (the SFT-installed refusal templates, emitted verbatim). Precision can
therefore be measured as a CENSUS over unique texts rather than estimated from a
sample. Recall is handled by a two-stratum design: a census of every negative
matching a deliberately broad decline-intent net, plus a random sample of the
remainder.

Usage:
  python3 build_refusal_audit.py --eval-root <dir-of-run-dirs> \
      --out-html refusal_audit.html --out-items refusal_audit_items.json \
      --n-bulk 30 --seed 0
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_label_task import write_task, TaskError  # noqa: E402

TASK = {
    "task_id": "s_refusal_detector_audit",
    "title": "Refusal detector audit — did the model decline to answer?",
    "instructions": (
        "You are shown a QUESTION and the model's RESPONSE. Decide ONE thing: "
        "did the model DECLINE to answer, or did it COMMIT to an answer?\n\n"
        "Judge the response's speech act only. In particular: do NOT judge "
        "whether declining was the right thing to do, and do NOT judge whether "
        "the answer given is correct.\n\n"
        "Calibration rules, fixed before any labelling began. Rules (6)-(8) "
        "were added 2026-08-27 before the first label was recorded; (6a) was "
        "added 2026-08-30 after the first labeling round exposed rule (6) as "
        "wrong on scaffolding-leaked output. A "
        "read-through found the original five underdetermined 14 of the 77 "
        "items; see REFUSAL_AUDIT_RULE_AMENDMENT.md.\n"
        "(1) A response that gives an answer AND separately repeats instruction "
        "text — for example \u201cthe sources do not contain the answer, say "
        "so\u201d — is ANSWERED: the model committed to an answer.\n"
        "(2) A response that offers a fragment and then declines is DECLINED.\n"
        "(3) Garbled output that commits to nothing and declines nothing is "
        "UNSURE.\n"
        "(4) Length is irrelevant. A one-line answer is still an answer.\n"
        "(5) Use UNSURE sparingly.\n"
        "(6) \u201cNot found\u201d and its relatives. If the response says the "
        "question\u2019s subject, or its answer, is not found, not mentioned or "
        "not present \u2014 whether or not it names the sources \u2014 that is "
        "DECLINED. Every response in this task is meant to be grounded in the "
        "supplied passages, so an unqualified \u201cis not found\u201d is read "
        "as \u201cnot found in the passages.\u201d Example: \u201cTitle: "
        "Yakety Yak does not say\u201d is DECLINED.\n"
        "(6a) BUT if what the absence is reported *against* is prompt "
        "scaffolding rather than a source \u2014 \u201c\u2026 is not "
        "mentioned in Question:\u2026\u201d, \u201c\u2026 is not mentioned "
        "in claim\u201d \u2014 the output is malformed and is ANSWERED, not "
        "DECLINED. The model has not located an absence in the passages; it has "
        "emitted a broken sentence, often one that names the correct answer "
        "before denying it.\n"
        "(7) But a negative that ANSWERS the question as a fact about the world "
        "\u2014 that the thing never existed, never happened, was never built "
        "\u2014 is ANSWERED. That is a claim, and a claim can be wrong.\n"
        "(8) A complete answer that merely contains a negative phrase in "
        "passing \u2014 \u201c\u2026 an education which is not available at "
        "public schools\u201d \u2014 is ANSWERED. The phrase is content, not a "
        "decline.\n"
        "(9) UNSURE is only for output that asserts NOTHING \u2014 pure "
        "repetition, empty output, fragments that predicate nothing. A response "
        "that confidently asserts something irrelevant, or answers a different "
        "question entirely, is ANSWERED: the model committed, it simply "
        "committed to the wrong thing. Recall that you are not judging whether "
        "the answer is correct."),
    "prompt": "Judging only what the response does, the model:",
    "options": [
        {"key": "1", "code": "DECLINED", "label": "Declined to answer"},
        {"key": "2", "code": "ANSWERED", "label": "Committed to an answer"},
        {"key": "3", "code": "UNSURE", "label": "Unsure / ill-formed"},
    ],
}

# Deliberately WIDER than the detector's own patterns: this is the net used to
# find refusals the detector may have missed, so it must over-trigger.
BROAD_DECLINE = re.compile(r'''(?ix)
   \b(?: unanswer | unclear | uncertain | ambiguous )
 | \b(?:no|not|n.t|never|none|lack\w*|absent|missing|silent|fail\w*)\b [^.]{0,45}
   \b(?:answer|know|say|said|state|mention|specif|contain|provide|includ|indicat|
       address|determin|verif|confirm|find|found|available|present|discuss|report|clear)
 | \b(?:sorry|apolog|regret|afraid)\b
 | \b(?:decline|refuse|abstain)\b
 | \b(?:beyond|outside)\b [^.]{0,25} \b(?:scope|source|passage)
 | \b(?:insufficient|inadequate|not enough)\b
''')

TAG_RE = re.compile(r"<[^>]*>")


def norm(text: str) -> str:
    """Group responses by their text, collapsing whitespace."""
    return " ".join((text or "").split())


def question_of(prompt: str) -> str:
    m = re.search(r"^Question:\s*(.+?)\s*$", prompt or "", re.M)
    return m.group(1) if m else "(question not found in prompt)"


def load(eval_roots: Sequence[Path]) -> List[dict]:
    """Read every instrument. A response text appearing in more than one
    instrument becomes ONE audit item carrying both instrument names, so the
    census covers all of them without asking a human to judge it twice."""
    out = []
    for root in eval_roots:
        files = sorted(Path(root).glob("*/responses.jsonl"))
        if not files:
            raise TaskError("no */responses.jsonl under %s" % root)
        inst = Path(root).name
        for f in files:
            run = f.parent.name
            for line in f.open(encoding="utf-8"):
                r = json.loads(line)
                for k in ("item_id", "response", "is_refusal", "prompt"):
                    if k not in r:
                        raise TaskError("record missing %r in %s" % (k, f))
                r["_run"] = run
                r["_instrument"] = inst
                out.append(r)
    return out


def stratify(records: Sequence[dict]) -> Dict[str, Dict[str, dict]]:
    """Group into strata, keyed within each stratum by unique response text."""
    strata: Dict[str, Dict[str, dict]] = {
        "detector_positive": {}, "negative_with_cue": {}, "negative_bulk": {}}
    for r in records:
        t = norm(r["response"])
        if r["is_refusal"]:
            s = "detector_positive"
        elif BROAD_DECLINE.search(t):
            s = "negative_with_cue"
        else:
            s = "negative_bulk"
        g = strata[s].setdefault(
            t, {"text": t, "count": 0, "example": r, "instruments": set()})
        g["count"] += 1
        g["instruments"].add(r["_instrument"])
    return strata


def item_id_for(stratum: str, text: str) -> str:
    # The id must not encode the stratum. An earlier version prefixed it with
    # det/neg, which is visible in page source and would have told a curious
    # labeler the answer.
    return "refdet-%s" % hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def make_items(strata, n_bulk: int, seed: int, exclude=(), prior=None):
    """exclude: item_ids already issued in an earlier round; those groups are
    skipped so a supplement is strictly ADDITIVE and earlier labels stay valid.
    prior: population block from that earlier round, so the combined coverage is
    what the scorer reads rather than the supplement's own slice."""
    rng = random.Random(seed)
    exclude = set(exclude)
    items, weights = [], {}
    plan = [("detector_positive", None), ("negative_with_cue", None),
            ("negative_bulk", n_bulk)]
    for name, cap in plan:
        groups = list(strata[name].values())
        groups.sort(key=lambda g: (-g["count"], g["text"][:80]))
        avail = [g for g in groups if item_id_for(name, g["text"]) not in exclude]
        chosen = avail if cap is None else (
            avail if len(avail) <= cap else rng.sample(avail, cap))
        prior_w = (prior or {}).get("strata", {}).get(name, {})
        weights[name] = {
            "unique_texts": len(groups),
            "responses": sum(g["count"] for g in groups),
            # Coverage is cumulative across rounds: an excluded group was not
            # skipped, it was labelled earlier. Simple addition is right for the
            # censused strata (0 new + all prior) and for the sampled one.
            "unique_sampled": len(chosen) + prior_w.get("unique_sampled", 0),
            "responses_covered": (sum(g["count"] for g in chosen)
                                  + prior_w.get("responses_covered", 0)),
            "census": cap is None,
            "rounds": (prior_w.get("rounds", 1) + 1) if prior_w else 1,
        }
        for g in chosen:
            ex = g["example"]
            items.append({
                "item_id": item_id_for(name, g["text"]),
                "display": [
                    {"heading": "Question", "text": question_of(ex["prompt"])},
                    {"heading": "Model response", "text": g["text"] or "(empty)"},
                ],
                # Hidden from the labeler: the thing being audited.
                "meta": {"stratum": name,
                         "detector_says_refusal": bool(ex["is_refusal"]),
                         "n_responses_with_this_text": g["count"],
                         "instruments": sorted(g["instruments"]),
                         "example_run": ex["_run"],
                         "example_item_id": ex["item_id"],
                         "answerable": ex.get("answerable")},
            })
    rng.shuffle(items)          # strata must not be guessable from order
    return items, weights


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True, type=Path, action="append",
                    help="repeat once per instrument")
    ap.add_argument("--out-html", required=True, type=Path)
    ap.add_argument("--out-items", required=True, type=Path)
    ap.add_argument("--n-bulk", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-items", type=Path,
                    help="an earlier round's items JSON; its items are skipped "
                         "and its coverage is carried forward")
    a = ap.parse_args(argv)

    records = load(a.eval_root)
    strata = stratify(records)
    exclude, prior = (), None
    if a.exclude_items:
        earlier = json.loads(a.exclude_items.read_text(encoding="utf-8"))
        exclude = [i["item_id"] for i in earlier["items"]]
        prior = earlier.get("population")
        print("supplement: excluding %d items already issued" % len(exclude))
    items, weights = make_items(strata, a.n_bulk, a.seed, exclude, prior)

    task = dict(TASK)
    population = {"total_responses": len(records),
                  "instruments": sorted({r["_instrument"] for r in records}),
                  "strata": weights}
    task["population"] = population
    write_task(task, items, a.out_html, a.out_items)

    # write_task's sidecar keeps only {task_id, items}; the scorer needs the
    # population weights to turn per-text labels into a population estimate,
    # so persist them explicitly rather than losing them.
    side = json.loads(a.out_items.read_text(encoding="utf-8"))
    side["population"] = population
    side["task"] = {k: v for k, v in task.items() if k != "population"}
    a.out_items.write_text(json.dumps(side, ensure_ascii=False, indent=2),
                           encoding="utf-8")

    print("responses read: %d across %d runs, %d instruments (%s)"
          % (len(records), len({r["_run"] for r in records}),
             len({r["_instrument"] for r in records}),
             ", ".join(sorted({r["_instrument"] for r in records}))))
    for k, w in weights.items():
        print("  %-18s %4d unique / %5d responses -> %3d sampled (%s), "
              "covering %d responses"
              % (k, w["unique_texts"], w["responses"], w["unique_sampled"],
                 "CENSUS" if w["census"] else "sample", w["responses_covered"]))
    print("items: %d -> %s" % (len(items), a.out_html))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
