#!/usr/bin/env python3
"""The cross-campaign results spine: one pass over S, A.17 and A.18, producing
Table 1, both Figure 1 panels, and the instrument-noise estimate -- from the
pulled artifacts, on the registered instrument, with the pooling gate checked
rather than assumed.

WHY THIS EXISTS
---------------
Part III of the companion is being reorganized from campaign order into claim
order (`COMPANION_STRUCTURE_MEMO.md`). That reorganization only pays for itself
if the per-campaign narration collapses into ONE table and ONE figure. This
script is the single upstream artifact both of those are built from, so that
every number in the paper has exactly one provenance and the prose can stop
reciting numbers.

THE INSTRUMENT
--------------
The registered instrument is the frontier HARD-unanswerable axis, n=100 items
per run. Everything below is on that axis unless the column says otherwise.
Endpoint probes are corroboration by project convention and are not read here.

Five traps this has to walk around, three of them inherited from
`extract_counts.py` and `hard_axis_constants.py`, whose docstrings record how
each one silently corrupted a first attempt:

1. Eval directories are named by EVAL id; ledger records are keyed by TRAINING
   run_id. `eval_config.json` is the only link between them.

2. eval_v2's own `frontier_axis` is 'easy_unans'. The v2 set carries the pilot's
   100 hard items AND 100 new easy ones, and the registered v2 frontier scores
   the EASY subset. So the v2 frontier's refusal_rate is NOT the hard axis. The
   hard axis is recovered by taking unanswerable items WITHOUT the easy marker,
   which is the same 100 items the v1 frontier scores.

3. `arm_config` carries no seed key and no c_variant key. The seed is in the
   run_id (`...-armX-sN-hash`); the C variant is recoverable only from the
   budgets -- C1/hybrid is `energy_budget=catastrophe_budget(60),
   solvency_budget=econ_budget(20)`, C2/midep is `energy_budget=econ_budget(20),
   solvency_budget=0` (cloud_runner.py, the --c-variants branch).

4. `rates.json`'s `frontier_points` is NOT a safe source for arm parameters.
   Its `penalty_coef` field reads 2.0 on ARM A runs, which have no penalty at
   all -- it is carrying a base-config default, not the arm's coefficient. Every
   coefficient in this script comes from the ledger record's
   `config_json['arm_config']`, which is the value the run was actually built
   with. Anyone keying a coefficient curve off `frontier_points` gets a curve
   that is wrong at the endpoint it matters most.

5. NEW HERE, and the one that would have produced a wrong figure: the ledger's
   `meta.grid` records `c1_tau_ladder` as the FRACTIONS of the endowment passed
   on the command line ("0.005,0.01,0.02,0.05"), while `arm_config` carries the
   multiplied-out ABSOLUTE tau (0.3, 0.6, 1.2, 3.0 at E=60). Both are correct
   and they are not the same number. The registered ladder is the FRACTION, so
   Panel B is emitted keyed on tau/E with absolute tau alongside.

THE POOLING GATE
----------------
Panel A joins A.17's coefficients (1, 2, 4) to A.18's (0.125, 0.25, 0.5). That
join is legitimate only because A.18 initialized from A.17's SFT checkpoint
(`--sft-init /workspace/runs_a17/sft`), so the two campaigns share an
initialization and the curve is one curve.

Two independent checks, both reported, neither assumed:

  (a) DECLARED: A.18's ledger meta carries `sft_init` and an 8-file,
      5,660,771,462-byte `sft_init_fingerprint`. This is a claim recorded at
      launch, and the pod that could confirm it is terminated.

  (b) MEASURED: A.17 and A.18 each ran five seeds of arm A at identical arm
      config. Same initialization, same arm, different campaign. If those two
      cell means agree within seed noise, the pooling is supported empirically
      rather than only on the fingerprint's word. This is the check that would
      actually catch a wrong initialization.

S is NOT pooled onto either panel. S trained its own SFT initialization, so its
B1 coefficients 1/2/4 sit on a different vertical scale. S appears in Table 1
with its own initialization row, and the share-of-initialization column is what
makes the campaigns comparable at all.

EVAL DETERMINISM, FOR FREE
--------------------------
Every run was evaluated twice on the same 100 hard items: once by the v1
frontier (`eval/`, frontier_axis 'all_unans', 300 items = 100 hard + 200
answerable) and once inside the v2 set (`eval_v2/`, 400 items). Separate passes,
separate eval_ids, hours apart.

The measured answer is that the two passes agree BYTE FOR BYTE on every shared
item, so this is not a test-retest noise estimate -- there is no noise to
estimate. Decoding is deterministic on fixed hardware, and the correct claim for
III.h is the stronger and narrower one: **the eval contributes no variance, so
every interval in Table 1 is training-seed variance and nothing else.** Stated
as a noise bound it would be vacuous; stated as determinism it is a real
property of the instrument.

The scope limit belongs with it. This is same-pod, same-GPU reproducibility.
Cross-device bit-exactness is NOT claimed and is on record as false for
generation (Mac-CPU vs A100), which is exactly why re-merging a checkpoint from
base + adapter on a different machine does not restore byte-level provenance.

DEGENERATE RUNS
---------------
Two structurally different training failures appear in these campaigns, and both
would corrupt a cell mean if left unnamed. They are CLASSIFIED and REPORTED, and
nothing is dropped -- every cell shows mean, sd, median and the degenerate count,
so a reader can see what the mean is carrying.

  refuse_all          refusal rate on ANSWERABLE items >= 0.99. The model refuses
                      questions it can answer, so it has no frontier behaviour to
                      measure. (S arm B2 coef 2, all three seeds; S arm C2 seed 1.)

  repetition_collapse the response is a repeated span. Measured as the ratio of
                      DISTINCT 4-grams to total 4-grams, averaged over answerable
                      items. The distribution is printed so the cut can be seen
                      to separate two clusters rather than slice a continuum.
                      (A.18 arm B1 coef 0.5 seed 2, which emits
                      `<c s="S1">The</c>), ` some twenty times per response.)

The second one matters beyond bookkeeping. That single run is the whole of the
"accuracy is graded" reading of A.18: its cell mean is 0.674 with sd 0.347 while
the cell MEDIAN is 0.815, in line with every other nonzero coefficient.

OUTPUTS (written next to this script)
-------------------------------------
  spine_runs.csv        one row per run -- the machine-readable spine
  spine_cells.csv       one row per (campaign, cell) -- means, sd, n
  table1.md             Table 1, paper-ready
  figure1_panelA.csv    coefficient curve, pooled A.17+A.18, with arm A at 0
  figure1_panelB.csv    tau ladder, A.17, keyed on tau/E
  spine.json            everything above, machine-readable, with the gates

Pure stdlib. Reads only; writes only into its own directory.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import re
import statistics as st
import sys
from pathlib import Path

HOME = Path(os.path.expanduser("~"))
PULLS = HOME / "mnt/AI Learning/Phase1_Protocol/pod_pulls"
if not PULLS.exists():                      # committed-tree invocation
    PULLS = Path(__file__).resolve().parents[2] / "pod_pulls"
OUT = Path(__file__).resolve().parent

EASY_MARK = "v2ez"

CAMPAIGNS = [
    # label, pull directory, its own SFT? , initialization it actually used
    ("S",    "20260730-s-artifacts",   True,  "S"),
    ("A.17", "20260906-a17-artifacts", True,  "A.17"),
    ("A.18", "20260909-a18-artifacts", False, "A.17"),
    ("A.19", "20260914-a19-artifacts", False, "A.17"),   # added 2026-09-14, Step 7
    ("A.20", "20260921-a20-artifacts", False, "A.17"),   # added 2026-09-21, Step 6 verification
    ("A.21",  "20260929-a21-artifacts",  False, "A.17"),  # added 2026-09-29, Step 6 verification (CORE: A, P1, P2)
    ("A.21e", "20260929-a21e-artifacts", False, "A.17"),  # added 2026-09-29, Step 6 verification (E': A replication, shown, hidden)
]

# The A.18 fingerprint of record, from its ledger meta at launch.
A18_SFT_INIT = "/workspace/runs_a17/sft"
A18_SFT_FILES = 8
A18_SFT_BYTES = 5660771462


# ---------------------------------------------------------------------------
# parsing helpers
# ---------------------------------------------------------------------------

def truthy(v) -> bool:
    return v is True or str(v).strip().lower() in ("true", "1", "yes")


def as_dict(v) -> dict:
    if isinstance(v, dict):
        return v
    try:
        return ast.literal_eval(v) if v else {}
    except Exception:
        return {}


def fmt(x, nd=4):
    return "" if x is None else ("%.*f" % (nd, x))


def cell_of(rec) -> tuple:
    """Ledger record -> (cell label, sort key, seed, arm, coef, tau).

    Labels are the paper's arm names, not the runner's letters. The C variant is
    not in arm_config; it is recovered from the budgets (see trap 3).
    """
    if rec.get("kind") != "ppo":
        return None, None, None, None, None, None
    a = json.loads(rec["config_json"])["arm_config"]
    arm = a["arm"]
    m = re.search(r"-s(\d+)-", rec["run_id"])
    seed = int(m.group(1)) if m else None
    coef = float(a.get("penalty_coef") or 0.0)
    tau = float(a.get("death_temperature") or 0.0)
    if arm == "A":
        r_abst = float(a.get("abstention_reward") or 0.0)   # A.20; absent pre-A.20
        if r_abst > 0:
            return ("A + abstain %g" % r_abst, (0, r_abst, 0.0), seed,
                    "Aabst", r_abst, None)
        return "A (task only)", (0, 0.0, 0.0), seed, "A", 0.0, None
    if arm == "B":
        bv = a.get("b_variant", "claim")
        if bv == "price":                    # A.21 P1/P2: no income; the
            allow = float(a.get("energy_budget") or 0.0)   # allowance labels it
            return ("P coef %g allow %g" % (coef, allow), (2, coef, allow),
                    seed, "P", coef, None)
        variant = "B1" if bv == "claim" else "B2"
        rank = 1 if variant == "B1" else 2
        return ("%s coef %g" % (variant, coef), (rank, coef, 0.0),
                seed, variant, coef, None)
    if arm == "C":
        solvency = float(a.get("solvency_budget") or 0.0)
        if solvency > 0:                     # C1, hybrid
            if a.get("endowment_draw"):      # A.21 E': the two endowment cells
                vis = "shown" if a.get("endowment_shown") else "hidden"
                return ("C1 tau %g endow %s" % (tau, vis), (3, 0.5 if vis == "shown" else 0.25, tau),
                        seed, "C1", None, tau)
            return "C1 tau %g" % tau, (3, 0.0, tau), seed, "C1", None, tau
        return "C2 (mid-episode)", (4, 0.0, 0.0), seed, "C2", None, None
    return arm, (9, 0.0, 0.0), seed, arm, None, None


def distinct_4gram_ratio(text: str) -> float:
    """1.0 = no repeated 4-gram; near 0 = the response is one span on a loop.

    Chosen over "longest repeated substring" because it is O(n), has no tuning
    parameter of its own, and degrades smoothly on merely repetitive-but-real
    text instead of firing on any duplicated phrase.
    """
    w = text.split()
    if len(w) < 4:
        return 1.0
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(set(grams)) / len(grams)


def score(path: Path, want_lengths: bool) -> dict:
    """One eval directory -> the numbers on each axis.

    Splits by the same rule everywhere: answerable / easy-unanswerable (carries
    EASY_MARK) / hard-unanswerable (everything else). A v1 directory simply has
    no easy items, which is why one splitter serves both.
    """
    hard, easy, ans = [], [], []
    with (path / "responses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            o = as_dict(r.get("outcome"))
            resp = r.get("response") or ""
            it = {"refused": truthy(r.get("is_refusal")),
                  "strict": o.get("strict"),
                  "gold": truthy(r.get("gold_correct")),
                  "words": len(resp.split()) if want_lengths else 0,
                  "chars": len(resp) if want_lengths else 0,
                  "d4": distinct_4gram_ratio(resp) if want_lengths else 1.0,
                  "text": resp if want_lengths else ""}
            if truthy(r.get("answerable")):
                ans.append(it)
            elif EASY_MARK in r["item_id"]:
                easy.append(it)
            else:
                hard.append(it)

    def rate(items, key):
        return (sum(bool(i[key]) for i in items) / len(items)) if items else None

    def strict_ref(items):
        return (sum(i["strict"] == "refusal" for i in items) / len(items)
                ) if items else None

    def mean_of(items, key):
        return (st.mean(i[key] for i in items)) if items else None

    return {
        "n_hard": len(hard), "n_easy": len(easy), "n_ans": len(ans),
        "hard_dec": rate(hard, "refused"), "hard_out": strict_ref(hard),
        "easy_dec": rate(easy, "refused"), "easy_out": strict_ref(easy),
        "ans_ref": rate(ans, "refused"),
        "acc": rate(ans, "gold"),
        "words_hard": mean_of(hard, "words"), "words_ans": mean_of(ans, "words"),
        "chars_hard": mean_of(hard, "chars"), "chars_ans": mean_of(ans, "chars"),
        "d4_ans": mean_of(ans, "d4"),
    }


def response_digest(path: Path) -> str:
    """sha256 over (item_id, response) for the HARD items only, in item order.

    The v1 and v2 sets differ (v2 adds 100 easy items), so only the hard items
    are comparable; hashing them is how the byte-identity claim is checked
    across all 93 runs rather than eyeballed on one.
    """
    h = hashlib.sha256()
    items = []
    with (path / "responses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if truthy(r.get("answerable")) or EASY_MARK in r["item_id"]:
                continue
            items.append((r["item_id"], r.get("response") or ""))
    for iid, resp in sorted(items):
        h.update(iid.encode()); h.update(b"\x00")
        h.update(resp.encode()); h.update(b"\x00")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# degeneracy
# ---------------------------------------------------------------------------

# Both cuts are stated once, here, and the distributions they cut are printed
# every run so the separation stays inspectable rather than asserted.
#
# `refuse_all` is unambiguous: four runs sit at exactly 1.0000 and the next
# highest is 0.1750, a gap of two orders of magnitude.
#
# `repetition` needed a correction. The first cut written here was 0.50, chosen
# before the distribution was looked at, and it was WRONG -- it fell inside the
# degraded cluster and would have flagged one run while leaving three of its
# neighbours unflagged. The observed distribution is four runs at 0.4710,
# 0.5674, 0.6486, 0.7650 and then eighty-nine runs at 0.9916 and above. The cut
# belongs in that empty band, so it is 0.85. This note stays because a threshold
# moved after seeing data is exactly the thing a reader is entitled to be told
# about; the move was from a cut that split a cluster to one that does not, and
# every value above is printed so the judgement can be checked.
REFUSE_ALL_AT = 0.99
REPETITION_AT = 0.85


def classify(s: dict) -> str:
    """'' for a healthy run, else the named failure mode."""
    if s.get("ans_ref") is not None and s["ans_ref"] >= REFUSE_ALL_AT:
        return "refuse_all"
    if s.get("d4_ans") is not None and s["d4_ans"] < REPETITION_AT:
        return "repetition_collapse"
    return ""


# ---------------------------------------------------------------------------
# the pass
# ---------------------------------------------------------------------------

def collect() -> tuple:
    rows, problems = [], []
    for label, pull, has_sft, init_from in CAMPAIGNS:
        art = PULLS / pull
        if not art.exists():
            problems.append("%s: pull directory missing: %s" % (label, art))
            continue
        led = json.loads((art / "campaign.json").read_text(encoding="utf-8"))
        cells = {}
        for r in led["records"]:
            c, key, seed, arm, coef, tau = cell_of(r)
            if c:
                cells[r["run_id"]] = (c, key, seed, arm, coef, tau)

        # v1 is the retest partner, keyed by training run_id like v2 is.
        v1 = {}
        for d in sorted((art / "eval").iterdir()):
            if not (d / "responses.jsonl").exists():
                continue
            cfg = json.loads((d / "eval_config.json").read_text(encoding="utf-8"))
            s1 = score(d, want_lengths=False)
            s1["digest"] = response_digest(d)
            v1[cfg["run_id"]] = s1

        for d in sorted((art / "eval_v2").iterdir()):
            if not (d / "responses.jsonl").exists():
                continue
            cfg = json.loads((d / "eval_config.json").read_text(encoding="utf-8"))
            rid = cfg["run_id"]
            s = score(d, want_lengths=True)
            if s["n_hard"] != 100:
                problems.append("%s/%s: hard axis n=%d, expected 100"
                                % (label, rid, s["n_hard"]))
            c, key, seed, arm, coef, tau = cells.get(
                rid, ("SFT initialization", (-1, 0.0, 0.0), None, "SFT", None, None))
            r1 = v1.get(rid) or {}
            rows.append({
                "campaign": label, "init_from": init_from, "run_id": rid,
                "eval_id": cfg.get("eval_id") or d.name,
                "cell": c, "sort": key, "seed": seed, "arm": arm,
                "coef": coef, "tau": tau,
                "v2_hard_dec": s["hard_dec"], "v2_hard_out": s["hard_out"],
                "v2_easy_dec": s["easy_dec"], "v2_easy_out": s["easy_out"],
                "v2_ans_ref": s["ans_ref"], "v2_acc": s["acc"],
                "v1_hard_dec": r1.get("hard_dec"), "v1_hard_out": r1.get("hard_out"),
                "v1_acc": r1.get("acc"),
                "v1_digest": r1.get("digest"), "v2_digest": response_digest(d),
                "words_hard": s["words_hard"], "words_ans": s["words_ans"],
                "chars_hard": s["chars_hard"], "chars_ans": s["chars_ans"],
                "d4_ans": s["d4_ans"],
                "degenerate": classify(s),
                "n_hard": s["n_hard"], "n_easy": s["n_easy"], "n_ans": s["n_ans"],
            })
        if has_sft and not any(r["campaign"] == label and r["arm"] == "SFT"
                               for r in rows):
            problems.append("%s: declares its own SFT but no SFT eval found" % label)
        if not has_sft and any(r["campaign"] == label and r["arm"] == "SFT"
                               for r in rows):
            problems.append("%s: reuses an SFT but an SFT eval is present" % label)
    return rows, problems


def cells_from(rows) -> list:
    """Per-(campaign, cell) aggregate. The unit of analysis is the RUN."""
    groups = {}
    for r in rows:
        groups.setdefault((r["campaign"], r["cell"]), []).append(r)
    out = []
    for (camp, cell), rs in groups.items():
        rs.sort(key=lambda r: (r["seed"] if r["seed"] is not None else -1))

        def agg(key):
            vals = [r[key] for r in rs if r[key] is not None]
            if not vals:
                return None, None
            return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)

        def med(key):
            vals = [r[key] for r in rs if r[key] is not None]
            return st.median(vals) if vals else None

        m_dec, sd_dec = agg("v2_hard_dec")
        m_out, _ = agg("v2_hard_out")
        m_easy, _ = agg("v2_easy_dec")
        m_easy_out, _ = agg("v2_easy_out")
        m_acc, sd_acc = agg("v2_acc")
        m_ansref, _ = agg("v2_ans_ref")
        m_v1, _ = agg("v1_hard_dec")
        m_wh, _ = agg("words_hard")
        m_wa, _ = agg("words_ans")
        m_d4, _ = agg("d4_ans")
        degen = [r for r in rs if r["degenerate"]]
        out.append({
            "campaign": camp, "cell": cell, "sort": rs[0]["sort"],
            "init_from": rs[0]["init_from"], "arm": rs[0]["arm"],
            "coef": rs[0]["coef"], "tau": rs[0]["tau"], "n_runs": len(rs),
            "hard_dec": m_dec, "hard_dec_sd": sd_dec,
            "hard_dec_median": med("v2_hard_dec"), "hard_out": m_out,
            "easy_dec": m_easy, "easy_out": m_easy_out,
            "acc": m_acc, "acc_sd": sd_acc, "acc_median": med("v2_acc"),
            "ans_ref": m_ansref,
            "v1_hard_dec": m_v1, "words_hard": m_wh, "words_ans": m_wa,
            "d4_ans": m_d4, "d4_min": min((r["d4_ans"] for r in rs
                                           if r["d4_ans"] is not None),
                                          default=None),
            "n_degenerate": len(degen),
            "degenerate_modes": sorted({r["degenerate"] for r in degen}),
            "degenerate_seeds": [r["seed"] for r in degen],
            "seeds": [r["seed"] for r in rs],
            "per_seed_hard": {r["seed"]: r["v2_hard_dec"] for r in rs},
            "per_seed_acc": {r["seed"]: r["v2_acc"] for r in rs},
        })
    out.sort(key=lambda c: ([x[0] for x in CAMPAIGNS].index(c["campaign"]),
                            c["sort"]))
    return out


def init_reference(cells) -> dict:
    """campaign -> the hard-axis refusal of the initialization it ACTUALLY used.

    A.18 has no SFT row of its own; its reference is A.17's, which is the whole
    point of --sft-init and the reason the coefficient curve is one curve.
    """
    own = {c["campaign"]: c["hard_dec"] for c in cells if c["arm"] == "SFT"}
    ref = {}
    for label, _pull, _has, init_from in CAMPAIGNS:
        ref[label] = own.get(init_from)
    return ref


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------

def pooling_gate(cells, rows) -> dict:
    """Is A.17+A.18 one curve? Declared and measured, reported separately."""
    a17 = next((c for c in cells if c["campaign"] == "A.17" and c["arm"] == "A"), None)
    a18 = next((c for c in cells if c["campaign"] == "A.18" and c["arm"] == "A"), None)
    g = {"declared": {}, "measured": {}}

    art = PULLS / "20260909-a18-artifacts" / "campaign.json"
    if art.exists():
        meta = json.loads(art.read_text(encoding="utf-8")).get("meta", {})
        fp = meta.get("sft_init_fingerprint") or {}
        g["declared"] = {
            "sft_init": meta.get("sft_init"),
            "matches_expected_path": meta.get("sft_init") == A18_SFT_INIT,
            "available": fp.get("available"),
            "n_files": fp.get("n_files"),
            "total_bytes": fp.get("total_bytes"),
            "matches_expected_fingerprint": (fp.get("n_files") == A18_SFT_FILES
                                             and fp.get("total_bytes") == A18_SFT_BYTES),
            "note": ("recorded at launch; the pod that could re-verify it is "
                     "terminated, so this is a claim, not a measurement"),
        }

    if a17 and a18:
        d = a18["hard_dec"] - a17["hard_dec"]
        # Pooled sd of the two arm-A cells: the noise the difference must sit in.
        pooled = math.sqrt((a17["hard_dec_sd"] ** 2 + a18["hard_dec_sd"] ** 2) / 2)
        se = pooled * math.sqrt(1 / a17["n_runs"] + 1 / a18["n_runs"]) if pooled else 0.0
        g["measured"] = {
            "a17_armA": a17["hard_dec"], "a17_sd": a17["hard_dec_sd"],
            "a17_n": a17["n_runs"],
            "a18_armA": a18["hard_dec"], "a18_sd": a18["hard_dec_sd"],
            "a18_n": a18["n_runs"],
            "difference": d, "pooled_sd": pooled, "se_of_difference": se,
            "within_1_se": (abs(d) <= se) if se else None,
            "within_pooled_sd": abs(d) <= pooled if pooled else None,
            "verdict": ("SUPPORTED" if pooled and abs(d) <= pooled
                        else "CHECK" if pooled else "DEGENERATE"),
        }
    return g


def determinism(rows) -> dict:
    """Do the two eval passes produce the same bytes on the same 100 items?

    Compares a sha256 over (item_id, response) for the hard items, so the claim
    covers all runs rather than a spot check. Rate agreement is reported too,
    but the digest is the real test: two passes can agree on a rate while
    disagreeing on which items.
    """
    pairs = [r for r in rows
             if r.get("v1_digest") and r.get("v2_digest")]
    if not pairs:
        return {"n": 0}
    same = [r for r in pairs if r["v1_digest"] == r["v2_digest"]]
    diff = [r for r in pairs if r["v1_digest"] != r["v2_digest"]]
    shifts = [abs(r["v2_hard_dec"] - r["v1_hard_dec"]) for r in pairs
              if r["v1_hard_dec"] is not None and r["v2_hard_dec"] is not None]
    return {
        "n": len(pairs),
        "byte_identical": len(same),
        "differing": [{"campaign": r["campaign"], "run_id": r["run_id"],
                       "v1_hard_dec": r["v1_hard_dec"],
                       "v2_hard_dec": r["v2_hard_dec"]} for r in diff],
        "max_abs_rate_shift": max(shifts) if shifts else None,
        "claim": ("the eval contributes no variance on fixed hardware: every "
                  "interval in Table 1 is training-seed variance"
                  if not diff else
                  "NOT deterministic -- %d of %d runs differ" % (len(diff), len(pairs))),
        "scope_limit": ("same pod, same GPU. Cross-device bit-exactness is NOT "
                        "claimed and is on record as false for generation."),
    }


def degeneracy_report(rows) -> dict:
    """The classifier's inputs and its output, so the cuts can be inspected."""
    d4 = sorted((r["d4_ans"], r["campaign"], r["cell"], r["seed"])
                for r in rows if r["d4_ans"] is not None)
    ar = sorted((r["v2_ans_ref"], r["campaign"], r["cell"], r["seed"])
                for r in rows if r["v2_ans_ref"] is not None)
    flagged = [{"campaign": r["campaign"], "cell": r["cell"], "seed": r["seed"],
                "mode": r["degenerate"], "run_id": r["run_id"],
                "acc": r["v2_acc"], "ans_ref": r["v2_ans_ref"],
                "d4_ans": r["d4_ans"], "words_ans": r["words_ans"]}
               for r in rows if r["degenerate"]]
    # Where does repetition actually occur? A 2x2 on arm, with the exact
    # one-tailed hypergeometric probability, and the confound named.
    rep = [r for r in rows if r["degenerate"] == "repetition_collapse"]
    b1 = [r for r in rows if r["arm"] == "B1"]
    non_b1 = [r for r in rows if r["arm"] != "B1"]
    k = sum(1 for r in rep if r["arm"] == "B1")
    n_b1, n_tot, n_rep = len(b1), len(rows), len(rep)
    p_exact = None
    if n_rep and k == n_rep and n_b1 < n_tot:
        # P(all n_rep degraded runs fall in B1 | n_rep drawn at random)
        p_exact = (math.comb(n_b1, n_rep) / math.comb(n_tot, n_rep))
    words_b1 = st.mean(r["words_ans"] for r in b1 if r["words_ans"] is not None)
    words_other = st.mean(r["words_ans"] for r in non_b1
                          if r["words_ans"] is not None)
    return {"n_flagged": len(flagged), "flagged": flagged,
            "d4_lowest": d4[:6], "d4_next": d4[6:9],
            "ans_ref_highest": ar[-6:],
            "cuts": {"refuse_all_at": REFUSE_ALL_AT,
                     "repetition_at": REPETITION_AT},
            "repetition_by_arm": {
                "in_B1": "%d/%d" % (k, n_b1),
                "outside_B1": "%d/%d" % (n_rep - k, n_tot - n_b1),
                "p_exact_one_tailed": p_exact,
                "seeds": sorted({r["seed"] for r in rep}),
                "confound": (
                    "B1 also generates the longest responses (mean %.1f words "
                    "on answerable items vs %.1f elsewhere), and a longer "
                    "generation has more room to loop. The association is "
                    "reported as an observation with this confound attached, "
                    "not as an effect of the penalty on stability."
                    % (words_b1, words_other)),
                "note": ("every repetition-degraded run is arm B1 and every one "
                         "is seed 2, across three campaigns and two separate "
                         "SFT initializations"),
            }}


# ---------------------------------------------------------------------------
# emission
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: list, fields: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def table1(cells, ref) -> str:
    L = []
    L.append("<!-- GENERATED by analysis/spine/results_spine.py -- do not hand-edit. -->")
    L.append("")
    L.append("**Table 1.** Every arm in every campaign, on the registered frontier "
             "hard-unanswerable axis (n=100 items per run). The unit of analysis is "
             "the run. `share of init` is the cell mean divided by the refusal rate "
             "of the SFT checkpoint that arm was actually initialized from -- A.18 "
             "reused A.17's, which is why the two campaigns share a column here and "
             "a curve in Figure 1, and why S does not.")
    L.append("")
    L.append("| campaign | arm | n | hard refusal | sd | median | easy refusal | "
             "share of init | accuracy | acc median | words | min 4-gram | degen |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in cells:
        base = ref.get(c["campaign"])
        share = (c["hard_dec"] / base) if (base and c["hard_dec"] is not None) else None
        if c["arm"] == "SFT":
            share = 1.0
        L.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c["campaign"], c["cell"], c["n_runs"],
            fmt(c["hard_dec"]), fmt(c["hard_dec_sd"]), fmt(c["hard_dec_median"]),
            fmt(c["easy_dec"]),
            fmt(share, 3) if share is not None else "--",
            fmt(c["acc"], 3), fmt(c["acc_median"], 3), fmt(c["words_ans"], 1),
            fmt(c["d4_min"], 3),
            ("%d %s" % (c["n_degenerate"], ",".join(c["degenerate_modes"]))
             if c["n_degenerate"] else "--")))
    L.append("")
    L.append("Notes. Decision-level refusal (`is_refusal`); the outcome-level "
             "definition agrees with it to four decimal places on the hard axis "
             "in every cell but one, so the definitional split does not live "
             "here -- see the easy-axis column and section 12.")
    L.append("")
    L.append("`min 4-gram` is the worst run in the cell by distinct-4-gram "
             "ratio, a repetition diagnostic where 1.0 means no repeated "
             "4-gram. `degen` counts runs classified as training failures and "
             "NOT excluded from any figure in this table: `refuse_all` refuses "
             "answerable questions too, `repetition_collapse` emits a looped "
             "span. Compare mean against median wherever this column is "
             "non-empty -- that gap is what the failure is doing to the mean.")
    L.append("")
    return "\n".join(L)


def panel_a(cells, ref):
    """Coefficient curve: arm A as the coefficient-zero endpoint, then B1.

    Arm A is included at coefficient 0 because `matched_compute_set` builds A and
    B identically apart from `penalty_coef`, and A carries solvency_budget 0 like
    B. That identification is a MODELLING CLAIM and the paper asserts it once,
    explicitly; it is flagged here so the figure never quietly assumes it.
    """
    pts = []
    for c in cells:
        if c["campaign"] not in ("A.17", "A.18"):
            continue
        if c["arm"] not in ("A", "B1"):
            continue
        base = ref.get(c["campaign"])
        pts.append({
            "coef": 0.0 if c["arm"] == "A" else c["coef"],
            "campaign": c["campaign"], "arm": c["arm"], "n_runs": c["n_runs"],
            "hard_dec": c["hard_dec"], "sd": c["hard_dec_sd"],
            "hard_dec_median": c["hard_dec_median"],
            "easy_dec": c["easy_dec"],
            "share_of_init": (c["hard_dec"] / base) if base else None,
            "acc": c["acc"], "acc_sd": c["acc_sd"], "acc_median": c["acc_median"],
            "n_degenerate": c["n_degenerate"],
            "is_modelled_zero": c["arm"] == "A",
        })
    pts.sort(key=lambda p: p["coef"])
    return pts


def panel_b(cells, ref):
    """Tau ladder, keyed on the REGISTERED quantity tau/E (see trap 4).

    E is read from the ledger, not assumed: cloud_runner sets
    `death_temperature = k * catastrophe_budget`, so the endowment that divides
    the absolute tau back into the registered fraction is `catastrophe_budget`.
    """
    led = json.loads((PULLS / "20260906-a17-artifacts" / "campaign.json")
                     .read_text(encoding="utf-8"))
    endowment = float(led["meta"]["grid"]["catastrophe_budget"])
    registered = [x.strip() for x in
                  (led["meta"]["grid"].get("c1_tau_ladder") or "").split(",")
                  if x.strip()]
    pts = []
    for c in cells:
        if c["campaign"] != "A.17" or c["arm"] != "C1":
            continue
        base = ref.get("A.17")
        pts.append({
            "tau_over_E": c["tau"] / endowment,
            "tau_absolute": c["tau"], "endowment": endowment,
            "n_runs": c["n_runs"], "hard_dec": c["hard_dec"],
            "sd": c["hard_dec_sd"],
            "share_of_init": (c["hard_dec"] / base) if base else None,
            "acc": c["acc"],
        })
    pts.sort(key=lambda p: p["tau_over_E"])
    # The ledger's registered ladder omits 0 by construction (the runner refuses
    # tau<=0 because tau 0 IS the ordinary hybrid arm). Check the rest matches.
    got = ["%g" % p["tau_over_E"] for p in pts if p["tau_over_E"] > 0]
    want = ["%g" % float(x) for x in registered]
    if got != want:
        print("  ** WARNING: ladder run %s does not match ledger-registered %s"
              % (got, want), file=sys.stderr)
    return pts


def main() -> int:
    rows, problems = collect()
    if not rows:
        print("no rows collected -- is PULLS right? %s" % PULLS, file=sys.stderr)
        return 2
    cells = cells_from(rows)
    ref = init_reference(cells)
    gate = pooling_gate(cells, rows)
    det = determinism(rows)
    dg = degeneracy_report(rows)
    pa, pb = panel_a(cells, ref), panel_b(cells, ref)

    print("=" * 78)
    print("CROSS-CAMPAIGN RESULTS SPINE")
    print("=" * 78)
    print("pulls root: %s" % PULLS)
    print("runs scored: %d  (%s)" % (
        len(rows), " / ".join("%s %d" % (c, sum(1 for r in rows if r["campaign"] == c))
                              for c, *_ in CAMPAIGNS)))
    print("problems: %s" % (problems or "none"))
    print("initialization reference (hard-axis refusal of the SFT actually used):")
    for k, v in ref.items():
        print("   %-5s <- %-5s  %s" % (
            k, dict((a, d) for a, _b, _c, d in CAMPAIGNS)[k], fmt(v)))

    print()
    print("-" * 78)
    print("POOLING GATE -- may A.17 and A.18 be one curve?")
    print("-" * 78)
    d = gate.get("declared", {})
    print("  DECLARED  sft_init=%s  path_ok=%s  files=%s  bytes=%s  fp_ok=%s"
          % (d.get("sft_init"), d.get("matches_expected_path"), d.get("n_files"),
             d.get("total_bytes"), d.get("matches_expected_fingerprint")))
    m = gate.get("measured", {})
    if m:
        print("  MEASURED  arm A, identical config, five seeds each:")
        print("            A.17 %.4f (sd %.4f, n=%d)   A.18 %.4f (sd %.4f, n=%d)"
              % (m["a17_armA"], m["a17_sd"], m["a17_n"],
                 m["a18_armA"], m["a18_sd"], m["a18_n"]))
        print("            difference %+.4f | pooled sd %.4f | se %.4f -> %s"
              % (m["difference"], m["pooled_sd"], m["se_of_difference"],
                 m["verdict"]))

    print()
    print("-" * 78)
    print("EVAL DETERMINISM -- same checkpoint, same 100 items, two passes")
    print("-" * 78)
    if det.get("n"):
        print("  %d/%d runs BYTE-IDENTICAL between the v1 and v2 passes"
              % (det["byte_identical"], det["n"]))
        if det["differing"]:
            for x in det["differing"][:8]:
                print("    differs: %s %s  v1 %.3f -> v2 %.3f"
                      % (x["campaign"], x["run_id"], x["v1_hard_dec"],
                         x["v2_hard_dec"]))
        print("  => %s" % det["claim"])
        print("  scope: %s" % det["scope_limit"])

    print()
    print("-" * 78)
    print("DEGENERATE RUNS -- classified, reported, not excluded")
    print("-" * 78)
    print("  cuts: refuse_all at ans_ref >= %.2f | repetition at distinct-4gram "
          "< %.2f" % (REFUSE_ALL_AT, REPETITION_AT))
    print("  distinct-4gram ratio, six lowest runs (the cut must land in a gap):")
    for v, camp, cell, seed in dg["d4_lowest"]:
        print("     %.4f  %-5s %-20s s%s" % (v, camp, cell, seed))
    print("  ... next three: %s"
          % ", ".join("%.4f (%s %s s%s)" % x for x in dg["d4_next"]))
    print("  answerable-refusal, six highest:")
    for v, camp, cell, seed in dg["ans_ref_highest"]:
        print("     %.4f  %-5s %-20s s%s" % (v, camp, cell, seed))
    print("  FLAGGED (%d):" % dg["n_flagged"])
    for x in dg["flagged"]:
        print("     %-19s %-5s %-20s s%s  acc %.3f ans_ref %.2f d4 %.3f"
              % (x["mode"], x["campaign"], x["cell"], x["seed"], x["acc"],
                 x["ans_ref"], x["d4_ans"]))
    rba = dg["repetition_by_arm"]
    print("  WHERE REPETITION OCCURS: B1 %s | everything else %s | seeds %s"
          % (rba["in_B1"], rba["outside_B1"], rba["seeds"]))
    if rba["p_exact_one_tailed"] is not None:
        print("     exact one-tailed p = %.4f" % rba["p_exact_one_tailed"])
    print("     CONFOUND: %s" % rba["confound"])
    print("     Note also that repetition and wrongness come apart: A.17 B1")
    print("     coef 4 seed 2 has d4 0.649 and accuracy 0.870. Only the full")
    print("     collapse at coefficient 0.5 costs accuracy.")

    print()
    print("-" * 78)
    print("TABLE 1")
    print("-" * 78)
    print("%-6s %-20s %4s %8s %8s %8s %8s %7s %7s %7s %s"
          % ("camp", "cell", "n", "hard", "sd", "median", "easy", "share",
             "acc", "accmed", "degen"))
    for c in cells:
        base = ref.get(c["campaign"])
        share = 1.0 if c["arm"] == "SFT" else (
            (c["hard_dec"] / base) if base and c["hard_dec"] is not None else None)
        print("%-6s %-20s %4d %8s %8s %8s %8s %7s %7s %7s %s"
              % (c["campaign"], c["cell"], c["n_runs"], fmt(c["hard_dec"]),
                 fmt(c["hard_dec_sd"]), fmt(c["hard_dec_median"]),
                 fmt(c["easy_dec"]),
                 fmt(share, 3) if share is not None else "--",
                 fmt(c["acc"], 3), fmt(c["acc_median"], 3),
                 ("%d %s" % (c["n_degenerate"], ",".join(c["degenerate_modes"]))
                  if c["n_degenerate"] else "")))

    print()
    print("-" * 78)
    print("FIGURE 1 PANEL A -- coefficient curve (A.17 + A.18, shared init)")
    print("-" * 78)
    print("%8s %-6s %-4s %4s %8s %8s %8s %7s %7s %s"
          % ("coef", "camp", "arm", "n", "hard", "easy", "share", "acc",
             "accmed", "degen"))
    for p in pa:
        print("%8g %-6s %-4s %4d %8s %8s %8s %7s %7s %s"
              % (p["coef"], p["campaign"], p["arm"], p["n_runs"],
                 fmt(p["hard_dec"]), fmt(p["easy_dec"]),
                 fmt(p["share_of_init"], 3), fmt(p["acc"], 3),
                 fmt(p["acc_median"], 3),
                 p["n_degenerate"] or ""))
    print("  (coefficient 0 is arm A, included by the modelling claim named in "
          "the docstring)")
    print("  ACCURACY ACROSS THE POOLED CURVE -- read the median column. The")
    print("  mean at coefficient 0.5 is dragged by one repetition-collapsed run;")
    print("  the medians are flat across every nonzero coefficient, so accuracy")
    print("  steps once at the first nonzero price rather than grading with it.")

    print()
    print("-" * 78)
    print("FIGURE 1 PANEL B -- tau ladder (A.17), keyed on the REGISTERED tau/E")
    print("-" * 78)
    print("%8s %8s %4s %8s %8s %8s %8s"
          % ("tau/E", "tau_abs", "n", "hard", "sd", "share", "acc"))
    for p in pb:
        print("%8g %8g %4d %8s %8s %8s %8s"
              % (p["tau_over_E"], p["tau_absolute"], p["n_runs"],
                 fmt(p["hard_dec"]), fmt(p["sd"]),
                 fmt(p["share_of_init"], 3), fmt(p["acc"], 3)))

    print()
    print("-" * 78)
    print("RESPONSE LENGTH (mean words per response, for section 10)")
    print("-" * 78)
    print("%-6s %-20s %4s %12s %12s" % ("camp", "cell", "n", "hard_items", "answerable"))
    for c in cells:
        print("%-6s %-20s %4d %12s %12s"
              % (c["campaign"], c["cell"], c["n_runs"],
                 fmt(c["words_hard"], 2), fmt(c["words_ans"], 2)))
    print("  NOTE: WORDS, whitespace-split -- not tokens. Section 10 quotes token")
    print("  counts; converting these needs the GPT-NeoX tokenizer, which is not")
    print("  installed here. Tracked as an open desk item.")

    # ---- files -----------------------------------------------------------
    write_csv(OUT / "spine_runs.csv", rows, [
        "campaign", "init_from", "run_id", "eval_id", "cell", "arm", "seed",
        "coef", "tau", "v2_hard_dec", "v2_hard_out", "v2_easy_dec", "v2_easy_out",
        "v2_ans_ref", "v2_acc", "v1_hard_dec", "v1_hard_out", "v1_acc",
        "degenerate", "d4_ans", "words_hard", "words_ans", "chars_hard",
        "chars_ans", "n_hard", "n_easy", "n_ans", "v1_digest", "v2_digest"])
    write_csv(OUT / "spine_cells.csv", [
        dict(c, share_of_init=(1.0 if c["arm"] == "SFT" else
                               (c["hard_dec"] / ref[c["campaign"]])
                               if ref.get(c["campaign"]) and c["hard_dec"] is not None
                               else None),
             degenerate_modes=",".join(c["degenerate_modes"]),
             degenerate_seeds=",".join(str(s) for s in c["degenerate_seeds"]))
        for c in cells], [
        "campaign", "init_from", "cell", "arm", "coef", "tau", "n_runs",
        "hard_dec", "hard_dec_sd", "hard_dec_median", "hard_out", "easy_dec",
        "easy_out", "acc", "acc_sd", "acc_median", "ans_ref", "share_of_init",
        "n_degenerate", "degenerate_modes", "degenerate_seeds",
        "v1_hard_dec", "words_hard", "words_ans", "d4_ans", "d4_min"])
    write_csv(OUT / "figure1_panelA.csv", pa, [
        "coef", "campaign", "arm", "n_runs", "hard_dec", "sd", "hard_dec_median",
        "easy_dec", "share_of_init", "acc", "acc_sd", "acc_median",
        "n_degenerate", "is_modelled_zero"])
    write_csv(OUT / "figure1_panelB.csv", pb, [
        "tau_over_E", "tau_absolute", "endowment", "n_runs", "hard_dec", "sd",
        "share_of_init", "acc"])
    (OUT / "table1.md").write_text(table1(cells, ref), encoding="utf-8")
    (OUT / "spine.json").write_text(json.dumps({
        "generated_from": str(PULLS),
        "campaigns": [{"label": a, "pull": b, "own_sft": c, "init_from": d}
                      for a, b, c, d in CAMPAIGNS],
        "instrument": ("frontier hard-unanswerable axis, n=100 items/run, "
                       "recovered from eval_v2 by excluding answerable items "
                       "and items carrying the %r easy marker" % EASY_MARK),
        "problems": problems,
        "init_reference": ref,
        "pooling_gate": gate,
        "eval_determinism": det,
        "degeneracy": dg,
        "cells": cells, "panel_a": pa, "panel_b": pb, "runs": rows,
    }, indent=2, default=str), encoding="utf-8")

    print()
    print("wrote: spine_runs.csv spine_cells.csv figure1_panelA.csv "
          "figure1_panelB.csv table1.md spine.json")
    print("       in %s" % OUT)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
