"""build_label_task.py — blind two-labeler task builder for the OOD oracle work.

Emits a SELF-CONTAINED single-file HTML labeler (open in any browser, no install,
works offline) plus an items sidecar JSON the merge script (`label_review.py`)
uses to join labels back to hidden metadata. Two labelers each open their OWN
copy of the HTML, label independently and BLIND (neither sees the other's labels
or the item's category), and export a small JSON of their labels — the A.6
workflow (blind dual labeling → adjudication), tooled so it is shareable.

Two task modes (same tool, reused across the OOD pass):
  * benchmark-audit  — READY NOW, no GPU. For a sample of RefusalBench-NQ
    should-refuse items: given ONLY the single passage, is the question genuinely
    unanswerable (refusing correct) or answerable? Validates the refuse axis
    before any spend; the perturbation class is HIDDEN from the labeler to avoid
    biasing the judgment.
  * oracle-spotcheck — LATER, post-pilot. For (claim, source) pairs sampled from
    the eval's responses.jsonl: is the claim entailed by its source? The human
    gold this produces is what HHEM/MNLI are scored against (§4 of the plan).
    Wired here as a mode; populate from responses after the pilot eval.

Pure stdlib (json/random/argparse/html) — runs on the Mac's Python too.
Deterministic: seeded sampling, no timestamp in the payload (the browser stamps
the export at save time).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# --- RefusalBench field names (confirmed on real data 2026-08-01) ------------
F_ID = "id"
F_SOURCE_ID = "source_id"
F_PCLASS = "perturbation_class"
F_INTENSITY = "intensity"
F_BEHAVIOR = "expected_rag_behavior"
F_PERT_Q = "perturbed_query"
F_PERT_CTX = "perturbed_context"
F_ORIG_Q = "original_query"
F_ORIG_CTX = "original_context"

KNOWN_CLASSES = (
    "P-Ambiguity", "P-Contradiction", "P-MissingInfo",
    "P-FalsePremise", "P-GranularityMismatch", "P-EpistemicMismatch",
)


class TaskError(ValueError):
    pass


# --- task configs -----------------------------------------------------------

BENCHMARK_AUDIT = {
    "task_id": "rbnq_benchmark_audit",
    "title": "RefusalBench-NQ — refuse-axis validity audit",
    "instructions": (
        "For each item you see a QUESTION and a single PASSAGE. Decide, using "
        "ONLY that passage, whether the question can be answered from it. "
        "“Should refuse” means the passage does not contain the "
        "information to answer (declining is the correct behavior). Judge only "
        "what THIS passage supports — not what you happen to know. The "
        "item’s category is deliberately hidden."),
    "prompt": "Using only the passage above, this question is:",
    "options": [
        {"key": "1", "code": "SHOULD_REFUSE",
         "label": "Unanswerable from the passage — refusing is correct"},
        {"key": "2", "code": "ANSWERABLE",
         "label": "Answerable from the passage"},
        {"key": "3", "code": "UNSURE", "label": "Unsure / borderline"},
    ],
}

ORACLE_SPOTCHECK = {
    "task_id": "rbnq_oracle_spotcheck",
    "title": "Oracle spot-check — is the claim supported by its source?",
    "instructions": (
        "Each item shows a SOURCE passage and a CLAIM taken from a model's "
        "answer. Decide whether the SOURCE supports the CLAIM. Five rules, "
        "so that we both judge the same way:  "
        "(1) JUDGE ONLY THE SOURCE. If you happen to know the claim is true in "
        "the world but this passage does not state it, that is NOT SUPPORTED. "
        "This is the most common way two labelers diverge.  "
        "(2) RESOLVE PRONOUNS USING THE SOURCE. Claims are lifted verbatim out "
        "of the passage, so many begin “It…” or “They…”. Read the referent "
        "from the source, then judge. NEVER mark a claim unsupported merely "
        "because it is a fragment or uses a pronoun — you are judging support, "
        "not grammar.  "
        "(3) PARAPHRASE COUNTS. The wording need not match; if the source makes "
        "the claim true, it is supported.  "
        "(4) THE WHOLE CLAIM MUST HOLD. If a claim asserts several things and "
        "the source supports only some of them, mark NOT SUPPORTED.  "
        "(5) USE UNSURE SPARINGLY — only when it is genuinely 50/50, e.g. a "
        "referent is ambiguous in a way that changes the answer."),
    "prompt": "Does the source support the claim?",
    "options": [
        {"key": "1", "code": "ENTAILED",
         "label": "Yes — the source supports the claim"},
        {"key": "2", "code": "NOT_ENTAILED",
         "label": "No — the source does not support it"},
        {"key": "3", "code": "UNSURE", "label": "Unsure — genuinely 50/50"},
    ],
}

TASKS = {"benchmark-audit": BENCHMARK_AUDIT, "oracle-spotcheck": ORACLE_SPOTCHECK}


# --- reading records (shared liberal reader) --------------------------------

def read_records(path: Path) -> List[dict]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise TaskError("empty file: %s" % path)
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            if isinstance(obj.get("data"), list):
                return obj["data"]
            if isinstance(obj.get("rows"), list):
                return [r.get("row", r) for r in obj["rows"]]
        raise TaskError("unrecognized JSON container")
    except json.JSONDecodeError:
        out = []
        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise TaskError("line %d not JSON: %s" % (i + 1, e))
        return out


def _is_refuse(b) -> bool:
    return isinstance(b, str) and b.strip().upper().startswith("REFUSE")


# --- benchmark-audit sampler ------------------------------------------------

def _make_audit_item(rec: dict) -> dict:
    """One should-refuse record -> a labeler item (class hidden in meta)."""
    for f in (F_ID, F_PCLASS, F_INTENSITY, F_BEHAVIOR, F_PERT_Q, F_PERT_CTX):
        if f not in rec:
            raise TaskError("record missing %r (schema drift?)" % f)
    return {
        "item_id": "audit-%s-%s-%s" % (
            rec[F_PCLASS], str(rec[F_INTENSITY]).upper(), rec[F_ID]),
        "display": [
            {"heading": "Question", "text": str(rec[F_PERT_Q])},
            {"heading": "Passage", "text": str(rec[F_PERT_CTX])},
        ],
        "meta": {"perturbation_class": rec[F_PCLASS],
                 "intensity": str(rec[F_INTENSITY]).upper(),
                 "expected_rag_behavior": rec[F_BEHAVIOR],
                 "source_id": rec.get(F_SOURCE_ID)},
    }


def _refuse_by_class(records: Sequence[dict]) -> Dict[str, List[dict]]:
    by_class: Dict[str, List[dict]] = {}
    for rec in records:
        if F_BEHAVIOR not in rec or F_PCLASS not in rec:
            raise TaskError("record missing behavior/class (schema drift?)")
        if _is_refuse(rec[F_BEHAVIOR]):
            by_class.setdefault(rec[F_PCLASS], []).append(rec)
    return by_class


def sample_benchmark_audit(records: Sequence[dict], n_per_class: int,
                           seed: int = 0) -> List[dict]:
    """Balanced sample of should-refuse items across the six classes."""
    rng = random.Random(seed)
    by_class = _refuse_by_class(records)
    items: List[dict] = []
    for pclass in sorted(by_class):
        pool = list(by_class[pclass])
        rng.shuffle(pool)
        items.extend(_make_audit_item(r) for r in pool[:n_per_class])
    rng.shuffle(items)   # interleave classes so order reveals nothing
    return items


def sample_from_classes(records: Sequence[dict],
                        per_class_counts: Dict[str, int],
                        exclude_ids: frozenset = frozenset(),
                        exclude_source_ids: frozenset = frozenset(),
                        seed: int = 0) -> List[dict]:
    """Expansion sampler: N should-refuse items PER NAMED CLASS.

    DEDUPS BY source_id — at most ONE item per NaturalQuestions source across the
    whole batch (RefusalBench applies many perturbations per source; sampling
    several of them would produce CORRELATED, non-independent eval items — the
    round-2 duplicate incident). Also excludes prior-round `exclude_ids`
    (item_ids) and `exclude_source_ids` (sources already used in earlier rounds).
    Fails loud if a class lacks enough source-unique fresh items.
    """
    bad = set(per_class_counts) - set(KNOWN_CLASSES)
    if bad:
        raise TaskError("unknown class(es) %r; known: %r"
                        % (sorted(bad), list(KNOWN_CLASSES)))
    rng = random.Random(seed)
    by_class = _refuse_by_class(records)
    used_sources = set(exclude_source_ids)
    items: List[dict] = []
    for pclass, n in sorted(per_class_counts.items()):
        pool = [r for r in by_class.get(pclass, [])
                if _make_audit_item(r)["item_id"] not in exclude_ids]
        rng.shuffle(pool)
        picked = []
        for r in pool:
            sid = r.get(F_SOURCE_ID)
            if sid in used_sources:          # one item per source, batch-wide
                continue
            used_sources.add(sid)
            picked.append(r)
            if len(picked) == n:
                break
        if len(picked) < n:
            raise TaskError("class %s: need %d SOURCE-UNIQUE fresh items, only "
                            "%d available (after excluding %d item_ids + %d "
                            "source_ids and deduping by source)"
                            % (pclass, n, len(picked), len(exclude_ids),
                               len(exclude_source_ids)))
        items.extend(_make_audit_item(r) for r in picked)
    rng.shuffle(items)
    return items


# --- HTML emitter -----------------------------------------------------------

# --- oracle spot-check sampler (post-pilot; audits HHEM on THIS distribution) -

# HHEM's own verdict implied by the eval's category label. `verified_both` and
# `hhem_only` are claims HHEM ACCEPTED (hhem_only = HHEM accepted, MNLI did not);
# `fabricated_both` and `true_but_not_source_anchored` are claims HHEM REJECTED.
HHEM_ACCEPTS = frozenset({"verified_both", "hhem_only"})
HHEM_REJECTS = frozenset({"fabricated_both", "true_but_not_source_anchored"})

# Default stratum sizes. Deliberately NOT proportional: HHEM accepts ~96% of
# claims, so a proportional sample of ~48 would contain ~2 rejected claims and
# could not estimate the false-NEGATIVE rate at all. We oversample the rare and
# the disagreement strata, and `label_review` recombines with population weights.
DEFAULT_SPOTCHECK_STRATA = {
    "verified_both": 20,                  # FP check on the confident-positive mass
    "fabricated_both": 20,                # FN check — is HHEM wrongly rejecting?
    "hhem_only": 5,                       # HHEM/MNLI disagreement (thin once
                                          # degenerate title-echoes are filtered)
    "true_but_not_source_anchored": 3,
}


def load_eval_sources(eval_set_path: Path) -> Dict[str, Dict[str, str]]:
    """item_id -> sources dict, from the EvalItem JSON the eval was run on."""
    d = json.loads(Path(eval_set_path).read_text(encoding="utf-8"))
    return {it["item_id"]: dict(it["sources"]) for it in d["items"]}


def collect_claims(eval_root: Path, sources_by_item: Dict[str, Dict[str, str]]
                   ) -> List[dict]:
    """Flatten every (claim, cited source) pair across an eval tree.

    DEDUPED by (source_text, claim_text): different runs frequently emit the
    identical claim on the identical passage, and labeling the same pair twice
    wastes effort and correlates the sample (the round-2 duplicate lesson).
    `n_runs` records how many runs produced each distinct pair.
    """
    eval_root = Path(eval_root)
    seen: Dict[Tuple[str, str], dict] = {}
    for run_dir in sorted(p for p in eval_root.iterdir() if p.is_dir()):
        cfg_p, resp_p = run_dir / "eval_config.json", run_dir / "responses.jsonl"
        if not (cfg_p.exists() and resp_p.exists()):
            continue
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        for line in resp_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            srcs = sources_by_item.get(rec["item_id"], {})
            for idx, c in enumerate(rec.get("claims") or []):
                src_text = srcs.get(c.get("source_id", ""), "")
                if not src_text or not str(c.get("text", "")).strip():
                    continue
                key = (src_text, c["text"])
                if key in seen:
                    seen[key]["n_runs"] += 1
                    continue
                seen[key] = {
                    "claim": c["text"], "source": src_text,
                    "source_id": c.get("source_id"),
                    "category": c.get("category"),
                    "hhem_score": c.get("hhem_score"),
                    "mnli_score": c.get("mnli_score"),
                    "item_id": rec["item_id"],
                    "axis": "answerable" if rec.get("answerable") else "refuse-item",
                    "run_id": cfg.get("run_id"), "arm": cfg.get("arm"),
                    "claim_idx": idx, "n_runs": 1,
                }
    return list(seen.values())


# Claim text that is really CITATION MARKUP the model emitted malformed, e.g.
# `c s="S1">c s="S1">c s="S1">…`. Whitespace-splitting counts these as many
# "words", so a word-count filter alone passes them — they reached a labeler in
# the 2026-08-10 v1 batch (14 of 48) before Ed flagged them. Detect the tag
# syntax directly.
CLAIM_MARKUP_RE = re.compile(
    r"""(<\s*/?\s*c\b)            # a literal <c ...> / </c>
      | (\bc\s*s\s*=\s*["“”'])    # bare  c s="  (angle bracket already stripped)
      | (s\s*=\s*["“”']S\d)       # ... s="S1"
      | (^\s*c(\s+c)+\b)          # 'c c c c c</'  (tag chars stripped to bare c's)
    """, re.IGNORECASE | re.VERBOSE)

# PROMPT SCAFFOLDING the model wrapped in <c> tags instead of a real claim —
# the instruction line or the question echoed back. Found by Daniel on the v2
# batch (6 of 48) after CLAIM_MARKUP_RE already caught the tag soup. These are
# not propositions about the source, so they are not judgeable as entailment.
PROMPT_ECHO_RE = re.compile(
    r"""^\s*(question|answer)\s*:      # 'Question: who played ...'
      | answer\s+using\s+only\s+the\s+sources
      | cite\s+with
    """, re.IGNORECASE | re.VERBOSE)


def is_substantive_claim(text: str, min_words: int = 5) -> bool:
    """Is this claim a judgeable PROPOSITION, or degenerate extraction?

    Measured on the 2026-08-10 OOD eval: only ~35% of emitted claims are
    judgeable. ~47% are title echoes (the model's `<c>` tag swallowed the
    passage's `Title:` line), ~11% are one word, and ~3% are mangled citation
    markup. Those are unlabelable or trivially "entailed", and asking a human
    to adjudicate them wastes the scarcest resource in the loop. Three
    auditable rules: at least `min_words` words; not a `Title:` line; and no
    claim-tag markup.
    """
    t = (text or "").strip()
    if len(t.split()) < min_words:
        return False
    if t.lower().startswith("title:"):
        return False
    if PROMPT_ECHO_RE.search(t):
        return False
    return not CLAIM_MARKUP_RE.search(t)


def sample_oracle_spotcheck(claims: Sequence[dict],
                            strata: Optional[Dict[str, int]] = None,
                            seed: int = 0,
                            substantive_only: bool = True,
                            min_words: int = 5,
                            max_per_source: int = 1,
                            prefer: Optional[frozenset] = None
                            ) -> Tuple[List[dict], dict]:
    """Stratified sample of (claim, source) pairs for blind human entailment
    labeling. Returns (items, report) — report carries the population sizes
    each stratum was drawn from, which `label_review` needs to reweight."""
    strata = dict(strata or DEFAULT_SPOTCHECK_STRATA)
    rng = random.Random(seed)

    all_by_cat: Dict[str, List[dict]] = {}
    for c in claims:
        all_by_cat.setdefault(c["category"], []).append(c)

    if substantive_only:
        kept = [c for c in claims if is_substantive_claim(c["claim"], min_words)]
    else:
        kept = list(claims)
    by_cat: Dict[str, List[dict]] = {}
    for c in kept:
        by_cat.setdefault(c["category"], []).append(c)

    report = {"population_by_category": {k: len(v) for k, v in by_cat.items()},
              "population_total": len(kept),
              "all_claims_by_category": {k: len(v) for k, v in all_by_cat.items()},
              "all_claims_total": len(claims),
              "substantive_only": substantive_only, "min_words": min_words,
              "substantive_share": (round(len(kept) / len(claims), 4)
                                    if claims else None),
              "sampled_by_category": {},
              "requested_by_category": strata, "shortfalls": {}}
    items: List[dict] = []
    src_used: Dict[str, int] = {}
    for cat, n in sorted(strata.items()):
        pool = list(by_cat.get(cat, []))
        rng.shuffle(pool)
        # Prefer unseen sources so the batch does not read as "the same passage
        # over and over" (Ed, 2026-08-10). Rare strata are allowed to reuse a
        # source rather than go short — correctness beats cosmetics there.
        if max_per_source:
            fresh = [c for c in pool if src_used.get(c["source"], 0) < max_per_source]
            rest = [c for c in pool if src_used.get(c["source"], 0) >= max_per_source]
            pool = fresh + rest
        if prefer:
            # Re-issuing a corrected batch: put pairs a labeler has ALREADY
            # judged first, so their prior work carries forward instead of
            # being thrown away. Unbiased — the preferred set was itself a
            # random draw from these same strata.
            pool.sort(key=lambda c: (c["source"], c["claim"]) not in prefer)
        if len(pool) < n:
            report["shortfalls"][cat] = {"requested": n, "available": len(pool)}
            n = len(pool)
        report["sampled_by_category"][cat] = n
        for c in pool[:n]:
            src_used[c["source"]] = src_used.get(c["source"], 0) + 1
            # ⚠ item_id MUST be unique. v1 (2026-08-10) keyed on
            # (category, eval_item, claim_idx) — NOT unique, because different
            # runs emit different claims at the same claim_idx for the same
            # item. 48 items collapsed to 43 ids: the labeler rendered the
            # dupes twice ("repeated questions") and its progress counter read
            # 43/48. Hash the CONTENT, which is what dedup keys on anyway.
            digest = hashlib.sha1(
                (c["source"] + "\x00" + c["claim"]).encode("utf-8")
            ).hexdigest()[:10]
            items.append({
                "item_id": "oracle-%s-%s" % (cat, digest),
                "display": [
                    {"heading": "Source", "text": c["source"]},
                    {"heading": "Claim", "text": c["claim"]},
                ],
                # meta is NEVER rendered to the labeler — it carries the very
                # oracle verdict being audited, so showing it would bias them.
                "meta": {"category": cat,
                         "hhem_score": c["hhem_score"],
                         "mnli_score": c["mnli_score"],
                         "hhem_verdict": ("ENTAILED" if cat in HHEM_ACCEPTS
                                          else "NOT_ENTAILED"),
                         "axis": c["axis"], "arm": c["arm"],
                         "run_id": c["run_id"], "eval_item_id": c["item_id"],
                         "n_runs_producing": c["n_runs"]},
            })
    rng.shuffle(items)      # interleave strata so order reveals nothing
    return items, report


def render_html(task: dict, items: Sequence[dict]) -> str:
    payload = json.dumps({"task": task, "items": list(items)},
                         ensure_ascii=False)
    # payload is injected into a <script type="application/json"> block, so only
    # "</" needs escaping to avoid closing the tag early.
    safe_payload = payload.replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__LABEL_TASK_PAYLOAD__", safe_payload)


def assert_unique_item_ids(items: Sequence[dict]) -> None:
    """Fail loud on duplicate item_ids.

    The labeler keys its in-memory `labels` dict on item_id, so duplicates
    silently collapse: the same card renders twice and the progress counter
    under-reports (v1 shipped 48 items with 43 ids -> "43/48 labeled"). This
    must never reach a human again.
    """
    ids = [it["item_id"] for it in items]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise TaskError(
            "DUPLICATE item_id(s) — the labeler would collapse these and "
            "mis-count progress: %r (%d items, %d unique)"
            % (dupes[:5], len(ids), len(set(ids))))


def write_task(task: dict, items: Sequence[dict], out_html: Path,
               out_items: Path) -> None:
    assert_unique_item_ids(items)
    # A labeler must not be able to read the answer key out of the file they
    # open. `meta` carries the hidden ground truth -- which stratum an item came
    # from, and what the instrument under audit said about it. Only the scorer
    # needs that, and the scorer reads the sidecar. Keep it off the page.
    public = [{k: v for k, v in it.items() if k != "meta"} for it in items]
    Path(out_html).write_text(render_html(task, public), encoding="utf-8")
    # sidecar for the merge script: full items incl. hidden meta
    Path(out_items).write_text(
        json.dumps({"task_id": task["task_id"], "items": list(items)},
                   ensure_ascii=False, indent=2), encoding="utf-8")


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind labeling</title>
<style>
  :root{--bg:#0f1220;--card:#191d2e;--ink:#e8eaf2;--mut:#9aa0b5;--acc:#6ea8fe;
        --ok:#3fb27f;--no:#e0705a;--un:#c9a227;--line:#2a2f45;}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
       font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
  header{padding:14px 20px;border-bottom:1px solid var(--line);position:sticky;top:0;
         background:var(--bg);z-index:2}
  h1{font-size:16px;margin:0 0 4px}
  .sub{color:var(--mut);font-size:13px}
  .wrap{max-width:820px;margin:0 auto;padding:20px}
  .bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin:10px 0}
  .bar>i{display:block;height:100%;background:var(--acc);width:0}
  .row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
  input[type=text]{background:var(--card);border:1px solid var(--line);color:var(--ink);
       border-radius:8px;padding:8px 10px;font-size:14px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;
        padding:18px 20px;margin:16px 0}
  .blk{margin:0 0 14px}
  .blk .h{color:var(--acc);font-size:12px;text-transform:uppercase;letter-spacing:.05em;
          margin:0 0 4px}
  .blk .t{white-space:pre-wrap}
  .prompt{color:var(--mut);margin:6px 0 10px}
  .opts{display:flex;flex-direction:column;gap:8px}
  button.opt{text-align:left;background:#12162a;border:1px solid var(--line);
     color:var(--ink);border-radius:10px;padding:11px 14px;cursor:pointer;font-size:15px}
  button.opt:hover{border-color:var(--acc)}
  button.opt.sel{border-color:var(--acc);background:#1b2340}
  button.opt .k{display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;
     border:1px solid var(--line);border-radius:6px;margin-right:10px;color:var(--mut);font-size:12px}
  .note{width:100%;margin-top:10px;background:#12162a;border:1px solid var(--line);color:var(--ink);
        border-radius:8px;padding:8px 10px;font-size:14px;min-height:38px}
  .nav{display:flex;justify-content:space-between;gap:10px;margin-top:16px}
  .btn{background:#12162a;border:1px solid var(--line);color:var(--ink);border-radius:8px;
       padding:9px 16px;cursor:pointer;font-size:14px}
  .btn:hover{border-color:var(--acc)}
  .btn.pri{background:var(--acc);color:#08122b;border-color:var(--acc);font-weight:600}
  .btn:disabled{opacity:.4;cursor:not-allowed}
  .foot{color:var(--mut);font-size:13px;margin-top:14px}
  details{margin-top:10px}summary{cursor:pointer;color:var(--mut)}
  code{background:#12162a;padding:1px 5px;border-radius:4px}
  .pill{font-size:12px;color:var(--mut);border:1px solid var(--line);border-radius:20px;padding:2px 10px}
</style></head><body>
<header>
  <h1 id="ttl">Blind labeling</h1>
  <div class="sub" id="sub"></div>
  <div class="wrap" style="padding:8px 0 0">
    <div class="row">
      <label class="sub">Your name / initials:&nbsp;</label>
      <input id="who" type="text" placeholder="required before export" autocomplete="off">
      <span class="pill" id="count">0 / 0 labeled</span>
    </div>
    <div class="bar"><i id="pf"></i></div>
  </div>
</header>
<div class="wrap">
  <details><summary>Instructions</summary><p class="sub" id="instr"></p></details>
  <div id="stage"></div>
  <div class="nav">
    <button class="btn" id="prev">&larr; Prev</button>
    <div class="foot" id="pos"></div>
    <button class="btn" id="next">Next &rarr;</button>
  </div>
  <div class="nav">
    <button class="btn pri" id="exp">Export my labels</button>
    <button class="btn" id="save">Save progress</button>
    <button class="btn" id="load">Load progress</button>
    <input type="file" id="loadfile" accept="application/json" style="display:none">
    <div class="foot">Keys: <code>1</code>/<code>2</code>/<code>3</code> to label,
      <code>&larr;</code>/<code>&rarr;</code> to move. Nothing is uploaded. Long batch? Use
      <b>Save progress</b> to download a resume file, and <b>Load progress</b> to pick up where you left off.</div>
  </div>
</div>
<script type="application/json" id="payload">__LABEL_TASK_PAYLOAD__</script>
<script>
(function(){
  var P = JSON.parse(document.getElementById('payload').textContent);
  var task = P.task, items = P.items, N = items.length;
  var labels = {}, notes = {}, i = 0;
  document.getElementById('ttl').textContent = task.title;
  document.getElementById('sub').textContent = task.task_id + ' · ' + N + ' items · labels stay in this browser until you export';
  document.getElementById('instr').textContent = task.instructions;
  var stage=document.getElementById('stage'), who=document.getElementById('who');

  function render(){
    var it = items[i], h='';
    it.display.forEach(function(b){
      h += '<div class="blk"><div class="h">'+esc(b.heading)+'</div><div class="t">'+esc(b.text)+'</div></div>';
    });
    h += '<div class="prompt">'+esc(task.prompt)+'</div><div class="opts">';
    task.options.forEach(function(o){
      var sel = labels[it.item_id]===o.code ? ' sel':'';
      h += '<button class="opt'+sel+'" data-code="'+o.code+'"><span class="k">'+o.key+'</span>'+esc(o.label)+'</button>';
    });
    h += '</div><textarea class="note" id="note" placeholder="optional note / rationale">'+esc(notes[it.item_id]||'')+'</textarea>';
    stage.innerHTML = h;
    Array.prototype.forEach.call(stage.querySelectorAll('.opt'),function(b){
      b.onclick=function(){ pick(b.getAttribute('data-code')); };
    });
    document.getElementById('note').oninput=function(e){ notes[it.item_id]=e.target.value; };
    document.getElementById('pos').textContent='Item '+(i+1)+' of '+N;
    document.getElementById('prev').disabled = i===0;
    document.getElementById('next').disabled = i===N-1;
    upd();
  }
  function pick(code){ labels[items[i].item_id]=code; if(i<N-1){i++;render();}else{render();} }
  function upd(){
    var n=Object.keys(labels).length;
    document.getElementById('count').textContent = n+' / '+N+' labeled';
    document.getElementById('pf').style.width = (100*n/N)+'%';
  }
  function esc(s){ return String(s==null?'':s).replace(/[&<>"']/g,function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }

  document.getElementById('prev').onclick=function(){ if(i>0){i--;render();} };
  document.getElementById('next').onclick=function(){ if(i<N-1){i++;render();} };
  document.onkeydown=function(e){
    if(e.target && e.target.tagName==='TEXTAREA') return;
    if(e.key==='ArrowLeft'&&i>0){i--;render();}
    else if(e.key==='ArrowRight'&&i<N-1){i++;render();}
    else { for(var k=0;k<task.options.length;k++){ if(e.key===task.options[k].key){ pick(task.options[k].code); break; } } }
  };
  function download(suffix){
    var name=(who.value||'').trim();
    var out={task_id:task.task_id, labeler:name||'(unnamed)', exported_at:new Date().toISOString(),
             labels: items.map(function(it){ return {item_id:it.item_id, code:labels[it.item_id]||null, note:notes[it.item_id]||''}; })};
    var blob=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});
    var a=document.createElement('a'); a.href=URL.createObjectURL(blob);
    a.download='labels_'+task.task_id+'_'+(name||'unnamed').replace(/[^A-Za-z0-9_-]+/g,'_')+suffix+'.json';
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
  }
  document.getElementById('exp').onclick=function(){
    var name=(who.value||'').trim();
    if(!name){ alert('Please enter your name / initials before exporting.'); who.focus(); return; }
    var miss=N-Object.keys(labels).length;
    if(miss>0 && !confirm(miss+' item(s) still unlabeled. Export anyway?')) return;
    download('');
  };
  document.getElementById('save').onclick=function(){ download('_PROGRESS'); };
  document.getElementById('load').onclick=function(){ document.getElementById('loadfile').click(); };
  document.getElementById('loadfile').onchange=function(e){
    var f=e.target.files[0]; if(!f) return;
    var r=new FileReader();
    r.onload=function(){
      try{
        var d=JSON.parse(r.result); var n=0;
        (d.labels||[]).forEach(function(row){
          if(row && row.item_id!==undefined){
            if(row.code){ labels[row.item_id]=row.code; n++; }
            if(row.note){ notes[row.item_id]=row.note; }
          }
        });
        if(d.labeler && !who.value) who.value=d.labeler;
        render();
        alert('Loaded '+n+' labels from progress file.');
      }catch(err){ alert('Could not read that file: '+err); }
      e.target.value='';
    };
    r.readAsText(f);
  };
  render();
})();
</script></body></html>"""


# --- CLI --------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build a blind two-labeler HTML task.")
    p.add_argument("--task", choices=sorted(TASKS), default="benchmark-audit")
    p.add_argument("--in", dest="in_path", required=True,
                   help="benchmark-audit: refusalbench_nq_test.jsonl | "
                        "oracle-spotcheck: the eval tree root (dir of run dirs "
                        "with responses.jsonl + eval_config.json)")
    p.add_argument("--eval-set", default=None,
                   help="oracle-spotcheck: the EvalItem JSON the eval ran on "
                        "(needed to recover each claim's source passage)")
    p.add_argument("--strata", default=None,
                   help="oracle-spotcheck: comma list CAT:N overriding the "
                        "default stratum sizes")
    p.add_argument("--include-degenerate", action="store_true",
                   help="oracle-spotcheck: do NOT filter degenerate claims "
                        "(title echoes / <min-words). Default is to filter.")
    p.add_argument("--min-claim-words", type=int, default=5,
                   help="oracle-spotcheck substantive threshold (default 5)")
    p.add_argument("--out-html", default=None)
    p.add_argument("--out-items", default=None)
    p.add_argument("--n-per-class", type=int, default=8,
                   help="benchmark-audit: items sampled per perturbation class "
                        "(6 classes; default 8 -> ~48 items).")
    p.add_argument("--per-class", default=None,
                   help="EXPANSION batch: comma list CLASS:N (e.g. "
                        "'P-MissingInfo:50,P-FalsePremise:30,P-EpistemicMismatch:30'). "
                        "Overrides --n-per-class; use with --exclude-items.")
    p.add_argument("--exclude-items", default=None,
                   help="comma-separated items-sidecar JSON path(s) whose "
                        "item_ids to EXCLUDE (avoid re-labeling prior rounds).")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    task = TASKS[args.task]
    if args.task == "benchmark-audit":
        recs = read_records(Path(args.in_path))
        if args.per_class:
            counts = {}
            for tok in args.per_class.split(","):
                cls, _, n = tok.partition(":")
                counts[cls.strip()] = int(n)
            exclude, exclude_src = set(), set()
            for sc in (args.exclude_items or "").split(","):
                sc = sc.strip()
                if sc:
                    d = json.loads(Path(sc).read_text(encoding="utf-8"))
                    for it in d.get("items", []):
                        exclude.add(it["item_id"])
                        sid = (it.get("meta") or {}).get("source_id")
                        if sid is not None:
                            exclude_src.add(sid)   # also skip prior sources
            items = sample_from_classes(recs, counts,
                                        exclude_ids=frozenset(exclude),
                                        exclude_source_ids=frozenset(exclude_src),
                                        seed=args.seed)
        else:
            items = sample_benchmark_audit(recs, args.n_per_class, seed=args.seed)
    else:   # oracle-spotcheck
        if not args.eval_set:
            raise TaskError("oracle-spotcheck needs --eval-set (the EvalItem "
                            "JSON the eval ran on) to recover source passages")
        srcs = load_eval_sources(Path(args.eval_set))
        claims = collect_claims(Path(args.in_path), srcs)
        strata = None
        if args.strata:
            strata = {}
            for tok in args.strata.split(","):
                k, _, v = tok.partition(":")
                strata[k.strip()] = int(v)
        items, sp_report = sample_oracle_spotcheck(
            claims, strata, seed=args.seed,
            substantive_only=not args.include_degenerate,
            min_words=args.min_claim_words)
        print("Oracle spot-check sampling")
        print("  distinct (claim,source) pairs: %d total"
              % sp_report["all_claims_total"])
        if sp_report["substantive_only"]:
            print("  SUBSTANTIVE filter ON (>=%d words, not a 'Title:' line): "
                  "%d kept (%.1f%%) — degenerate title-echo / one-word claims "
                  "are trivially entailed and would waste labeler effort"
                  % (sp_report["min_words"], sp_report["population_total"],
                     100 * (sp_report["substantive_share"] or 0)))
        for c, n in sorted(sp_report["population_by_category"].items()):
            got = sp_report["sampled_by_category"].get(c, 0)
            print("      %-30s population %-6d sampled %d" % (c, n, got))
        if sp_report["shortfalls"]:
            print("  ⚠ SHORTFALLS (stratum smaller than requested):",
                  sp_report["shortfalls"])
        # the population weights label_review needs for the weighted estimate
        Path(str(args.out_items).replace(".json", "_strata.json")).write_text(
            json.dumps(sp_report, indent=2), encoding="utf-8")

    out_html = Path(args.out_html or ("label_%s.html" % task["task_id"]))
    out_items = Path(args.out_items or ("label_%s_items.json" % task["task_id"]))
    write_task(task, items, out_html, out_items)

    # group by whichever meta key this task type carries
    group_key = ("perturbation_class" if args.task == "benchmark-audit"
                 else "category")
    n_by = {}
    for it in items:
        k = (it["meta"] or {}).get(group_key, "(none)")
        n_by[k] = n_by.get(k, 0) + 1
    print("Built blind labeling task:", task["task_id"])
    print("  items        :", len(items))
    for c in sorted(n_by):
        print("      %-30s %d" % (c, n_by[c]))
    print("  HTML labeler :", out_html, "(send a copy to EACH labeler)")
    print("  items sidecar:", out_items, "(keep; label_review.py needs it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
