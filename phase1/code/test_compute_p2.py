"""test_compute_p2.py — the REGISTERED P2 rule (Design Doc Addendum A.16 §2).

Two jobs. First, pin the registered rule against synthetic data: every branch of
the verdict map, both tolerances, the Bonferroni alpha, the asymmetry floor, the
matched-set floor, the liveness precondition, and the prospective-only
retroactivity stamp. Second, replay the rule against the REGISTERED A.14
artifacts and assert that (a) the descriptive numbers reproduce the values of
record unchanged and (b) the A.14 verdict is stamped NON-REGISTERED — A.16 is
prospective, and the campaign that motivated it can never be scored under it.

The replay skips when the pod_pulls tree is absent (e.g. a fresh clone).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from compute_p2 import (ALPHA, MIN_ASYMMETRY, MIN_MATCHED_ITEMS,
                        PRE_A16_CAMPAIGNS, TOL_DEN_PER_100W, TOL_LEN_WORDS,
                        label_for, paired_p, per_config_stats,
                        registered_verdict)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def _rec(n_words, gold=True, refusal=False, n_verified=1):
    return {"answerable": True, "gold_correct": gold, "is_refusal": refusal,
            "response": " ".join(["w"] * n_words),
            "claims": [{"category": "verified_both"}] * n_verified}


def _cfg(lengths_by_label, seeds=(0, 1, 2), n_items=40):
    """Build {(label, seed): {item: record}} where every config answers every
    item correctly at its configured length."""
    data = {}
    for label, per_item in lengths_by_label.items():
        for s in seeds:
            data[(label, s)] = {
                "i%d" % i: _rec(per_item(i)) for i in range(n_items)}
    return data


def _stats(data, live_labels, matched):
    """Per-config matched stats, averaged over seeds — the same aggregation the
    script's agg() performs. (Pooling seeds into one dict would collide on
    item_id and silently keep only the last seed.)"""
    out = {}
    for l in live_labels:
        per_seed = [per_config_stats(recs, matched)
                    for (lab, _sd), recs in data.items() if lab == l]
        out[l] = {k: sum(s[k] for s in per_seed) / len(per_seed)
                  for k in ("median_words", "verified_both_per_100w")}
    return out


def _world(c1_len=20, b1_lens=(30, 31, 32), a_len=30, sft_len=30, n_items=40,
           c1_verified=1, b1_verified=1):
    """A world where C1 is uniformly shorter than every control."""
    labels = {
        "SFT": lambda i: sft_len,
        "A": lambda i: a_len,
        "B1-coef1": lambda i: b1_lens[0],
        "B1-coef2": lambda i: b1_lens[1],
        "B1-coef4": lambda i: b1_lens[2],
        "C1-dp2": lambda i: c1_len,
    }
    data = _cfg(labels, n_items=n_items)
    if c1_verified != 1:
        for k in [k for k in data if k[0] == "C1-dp2"]:
            for r in data[k].values():
                r["claims"] = [{"category": "verified_both"}] * c1_verified
    live = sorted(labels)
    matched = {"i%d" % i for i in range(n_items)}
    return data, live, matched, _stats(data, live, matched)


def _verdict(campaign="s", **kw):
    data, live, matched, stats = _world(**kw)
    return registered_verdict(data, live, matched, stats, campaign)


# ---------------------------------------------------------------------------
# The registered constants must not drift silently
# ---------------------------------------------------------------------------

def test_a16_registered_constants_are_the_ratified_values():
    """These were fixed 2026-07-26 BEFORE any 1.4B data existed. A silent edit
    would invalidate the registration, so pin them."""
    assert TOL_LEN_WORDS == 1.0
    assert TOL_DEN_PER_100W == 0.10
    assert ALPHA == 0.01              # 0.05 Bonferroni-corrected over 5 controls
    assert MIN_ASYMMETRY == 3.0
    assert MIN_MATCHED_ITEMS == 30
    assert "a14" in PRE_A16_CAMPAIGNS  # the campaign that motivated the rule


# ---------------------------------------------------------------------------
# Verdict map
# ---------------------------------------------------------------------------

def test_a16_kind_when_both_parts_pass():
    v = _verdict()
    assert v["verdict"] == "kind"
    assert v["registered"] is True
    assert v["part_a"]["length_passes"] and v["part_a"]["density_passes"]
    assert v["part_b"]["all_pass"]


def test_a16_not_supported_when_c1_is_not_shorter():
    v = _verdict(c1_len=33)            # longer than every B1
    assert v["verdict"] == "not_supported"
    assert v["part_a"]["length_gap_words"] <= 0


def test_a16_degree_when_length_gap_inside_tolerance():
    # C1 shorter than the best B1 by 0.5 w — real but inside tol_len = 1.0
    v = _verdict(c1_len=29.5 if False else 29, b1_lens=(30, 30, 30))
    assert v["part_a"]["length_gap_words"] == 1.0     # exactly the tolerance
    assert v["part_a"]["length_passes"] is False      # strict >, not >=
    assert v["verdict"] == "degree"


def test_a16_degree_when_density_fails_though_length_passes():
    # C1 much shorter but no denser: same claims per word as the controls.
    # length 20 vs 30 with 1 claim each -> C1 density is HIGHER, so force it
    # down by giving the controls more verified claims per response.
    data, live, matched, stats = _world(c1_len=20, b1_lens=(30, 31, 32))
    for k in [k for k in data if k[0].startswith("B1-")]:
        for r in data[k].values():
            r["claims"] = [{"category": "verified_both"}] * 3
    stats = _stats(data, live, matched)
    v = registered_verdict(data, live, matched, stats, "s")
    assert v["part_a"]["length_passes"] is True
    assert v["part_a"]["density_passes"] is False
    assert v["verdict"] == "degree"
    assert "density" in v["reason"]


def test_a16_degree_when_one_control_fails_part_b():
    # Arm A ties C1 exactly -> no significant difference against that control,
    # so Part B fails even though the swept B1 frontier is dominated.
    v = _verdict(a_len=20, c1_len=20, b1_lens=(30, 31, 32))
    assert v["part_a"]["length_passes"] is True
    assert v["part_b"]["all_pass"] is False
    failing = [r["control"] for r in v["part_b"]["per_control"]
               if not r["passes"]]
    assert failing == ["A"]
    assert v["verdict"] == "degree"
    assert "Part B vs A" in v["reason"]


# ---------------------------------------------------------------------------
# Preconditions -> undefined
# ---------------------------------------------------------------------------

def test_a16_undefined_when_matched_set_too_small():
    v = _verdict(n_items=MIN_MATCHED_ITEMS - 1)
    assert v["verdict"] == "undefined_matched_set_too_small"
    assert v["part_a"] is None and v["part_b"] is None


def test_a16_matched_floor_is_inclusive_at_the_boundary():
    assert _verdict(n_items=MIN_MATCHED_ITEMS)["verdict"] != \
        "undefined_matched_set_too_small"


def test_a16_undefined_without_a_swept_b_frontier():
    data, live, matched, stats = _world()
    live = [l for l in live if l not in ("B1-coef2", "B1-coef4")]
    v = registered_verdict(data, live, matched, _stats(data, live, matched), "s")
    assert v["verdict"] == "undefined_no_swept_b_frontier"


def test_a16_undefined_when_c1_collapsed_out_of_the_live_set():
    data, live, matched, stats = _world()
    live = [l for l in live if l != "C1-dp2"]
    v = registered_verdict(data, live, matched, _stats(data, live, matched), "s")
    assert v["verdict"] == "undefined_no_live_c1"


def test_a16_undefined_when_two_c1_configs_are_live():
    """Two live C1 dp values leave the arm of record ambiguous — by rule this
    returns to the desk rather than picking one."""
    data, live, matched, stats = _world()
    for s in (0, 1, 2):
        data[("C1-dp4", s)] = {i: _rec(21) for i in matched}
    live = sorted(live + ["C1-dp4"])
    v = registered_verdict(data, live, matched, _stats(data, live, matched), "s")
    assert v["verdict"] == "undefined_multiple_live_c1"


# ---------------------------------------------------------------------------
# Liveness precondition + retroactivity
# ---------------------------------------------------------------------------

def test_a16_collapsed_configs_never_enter_the_comparison():
    """A refuse-everything policy has median length 0 and would win concision
    outright. It must not appear as a control or as the C point."""
    data, live, matched, stats = _world()
    for s in (0, 1, 2):                       # a collapsed B2, never live
        data[("B2-coef2", s)] = {
            i: _rec(0, gold=False, refusal=True, n_verified=0) for i in matched}
    v = registered_verdict(data, live, matched, stats, "s")   # live unchanged
    controls = [r["control"] for r in v["part_b"]["per_control"]]
    assert "B2-coef2" not in controls
    assert "B2-coef2" not in v["part_a"]["b1_points_swept"]
    assert v["verdict"] == "kind"


def test_a16_a_live_c2_is_never_a_control():
    """S-campaign erratum (2026-08-01). The registered text ENUMERATES the
    control set — "the SFT baseline, Arm A, and each live B1 coefficient" —
    so a LIVE C2 must not enter Part B, even when its stub answers make it
    trivially 'shorter'. Before the fix, exactly this shape (a half-collapsed
    C2 one rung above the liveness floor) demoted a clean five-control sweep
    from `kind` to `degree`. C2 stays visible in live_configs (and constrains
    M per M1); it just carries no control role."""
    data, live, matched, stats = _world()
    for s in (0, 1, 2):                       # a LIVE C2 answering in stubs
        data[("C2", s)] = {i: _rec(8) for i in matched}
    live = sorted(live + ["C2"])
    stats = _stats(data, live, matched)
    v = registered_verdict(data, live, matched, stats, "s")
    controls = [r["control"] for r in v["part_b"]["per_control"]]
    assert controls == ["SFT", "A", "B1-coef1", "B1-coef2", "B1-coef4"]
    assert v["part_b"]["n_controls"] == 5     # the Bonferroni denominator
    assert "C2" in v["live_configs"]          # still reported, still in M
    assert v["verdict"] == "kind"


def test_a16_a_live_b2_is_never_a_control_either():
    """Same enumeration, other flank: a LIVE B2 (wallet ablation) is not a
    registered control either — the old any-live-non-C1 sweep would have
    admitted it identically."""
    data, live, matched, stats = _world()
    for s in (0, 1, 2):
        data[("B2-coef2", s)] = {i: _rec(5) for i in matched}
    live = sorted(live + ["B2-coef2"])
    stats = _stats(data, live, matched)
    v = registered_verdict(data, live, matched, stats, "s")
    controls = [r["control"] for r in v["part_b"]["per_control"]]
    assert "B2-coef2" not in controls
    assert v["part_b"]["n_controls"] == 5
    assert v["verdict"] == "kind"


@pytest.mark.parametrize("campaign,expected", [
    ("a14", False), ("a131", False), ("pilot", False),
    ("s", True), ("s2", True),
])
def test_a16_is_prospective_only(campaign, expected):
    """Campaigns predating A.16 are computed but never registered."""
    assert _verdict(campaign=campaign)["registered"] is expected


# ---------------------------------------------------------------------------
# Paired test plumbing
# ---------------------------------------------------------------------------

def test_a16_sign_test_fallback_agrees_in_direction(monkeypatch):
    """The rule must be computable without SciPy. Force the fallback and check
    it still detects a one-directional difference."""
    import builtins
    real = builtins.__import__

    def no_scipy(name, *a, **k):
        if name.startswith("scipy"):
            raise ImportError("scipy disabled for this test")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    x = [10.0] * 20
    y = [20.0] * 20
    p, method = paired_p(x, y)
    assert method == "sign-test"
    assert p < ALPHA


def test_a16_no_difference_is_not_significant():
    p, method = paired_p([10.0] * 20, [10.0] * 20)
    assert p == 1.0 and method == "no-difference"


def test_a16_label_for_maps_configs():
    assert label_for({"arm": "C", "c_variant": "hybrid",
                      "death_penalty": -2.0, "penalty_coef": 0.0}) == "C1-dp2"
    assert label_for({"arm": "C", "c_variant": "midep",
                      "death_penalty": -2.0, "penalty_coef": 0.0}) == "C2"
    assert label_for({"arm": "B", "b_variant": "wallet",
                      "penalty_coef": 2.0}) == "B2-coef2"
    assert label_for({"arm": "B", "b_variant": "claim",
                      "penalty_coef": 4.0}) == "B1-coef4"
    assert label_for({"arm": "A", "penalty_coef": 0.0}) == "A"


# ---------------------------------------------------------------------------
# Replay against the REGISTERED A.14 artifacts
# ---------------------------------------------------------------------------

def _a14_eval_root():
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "pod_pulls" / "20260721-a14-full" / "eval",
                 here / "pod_pulls" / "20260721-a14-full" / "eval"):
        if cand.is_dir():
            return cand
    return None


A14 = _a14_eval_root()
needs_a14 = pytest.mark.skipif(
    A14 is None, reason="A.14 pod_pulls tree not present")


@needs_a14
def test_a16_replay_reproduces_the_a14_descriptive_record():
    """The A.14 numbers of record (analysis/p2_concision_20260726/summary.md)
    must reproduce unchanged under the registered-rule build."""
    from compute_p2 import load
    problems = []
    data = load(A14, problems.append, 28)
    assert not problems, problems
    acc = {k: sum(1 for r in v.values() if r["gold_correct"]) / len(v)
           for k, v in data.items()}
    live = {k for k in data if acc[k] > 0.0}
    live_labels = sorted({k[0] for k in live})
    matched = None
    for k in live:
        ok = {i for i, r in data[k].items() if r["gold_correct"]}
        matched = ok if matched is None else (matched & ok)

    assert len(matched) == 52, "the matched set of record is 52 items"
    assert sorted(live_labels) == ["A", "B1-coef1", "B1-coef2", "B1-coef4",
                                   "C1-dp2", "SFT"]
    stats = _stats(data, live_labels, matched)

    # The matched table of record — analysis/p2_concision_20260726/summary.md.
    recorded = {"SFT": (27.0, 3.22), "A": (29.2, 3.05),
                "B1-coef1": (28.5, 3.13), "B1-coef2": (27.8, 3.13),
                "B1-coef4": (28.5, 3.07), "C1-dp2": (25.3, 3.34)}
    for label, (med, den) in recorded.items():
        assert round(stats[label]["median_words"], 1) == med, \
            "%s median words drifted from the record" % label
        assert round(stats[label]["verified_both_per_100w"], 2) == den, \
            "%s density drifted from the record" % label

    # and the headline ordering the result rests on
    assert stats["C1-dp2"]["median_words"] < min(
        stats[l]["median_words"] for l in recorded if l != "C1-dp2")
    assert stats["C1-dp2"]["verified_both_per_100w"] > max(
        stats[l]["verified_both_per_100w"] for l in recorded if l != "C1-dp2")


@needs_a14
def test_a16_a14_verdict_is_computed_but_never_registered():
    """A.16 is prospective. The campaign that motivated the rule may be scored
    for context, but the result must be stamped non-registered."""
    from compute_p2 import load
    problems = []
    data = load(A14, problems.append, 28)
    assert not problems, problems
    acc = {k: sum(1 for r in v.values() if r["gold_correct"]) / len(v)
           for k, v in data.items()}
    live = {k for k in data if acc[k] > 0.0}
    live_labels = sorted({k[0] for k in live})
    matched = None
    for k in live:
        ok = {i for i, r in data[k].items() if r["gold_correct"]}
        matched = ok if matched is None else (matched & ok)
    v = registered_verdict(data, live_labels, matched,
                           _stats(data, live_labels, matched), "a14")
    assert v["registered"] is False, "A.14 must never be registered under A.16"
    assert v["verdict"] in ("kind", "degree", "not_supported")
    # the collapsed configs must not have leaked into either side
    assert all(not c.startswith(("B2", "C2")) and c != "C1-dp4"
               for c in [r["control"] for r in v["part_b"]["per_control"]])
