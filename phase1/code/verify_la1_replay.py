#!/usr/bin/env python3
"""LA1 predicate-identity replay gate (A.15, ratified 2026-07-26).

Replays the CURRENT dominance predicate against the REGISTERED A.14 frontier
artifacts and asserts, per C test, exactly the two things the amendment
promises:

  1. LIVE C points (answerable accuracy > 0) reproduce their registered
     verdict EXACTLY — verdict, margin, matched_b_points, dominating_b_points
     and excluded_from_dominating all identical. LA1 must not move a single
     claim-bearing number.
  2. DEGENERATE C points (answerable accuracy exactly 0.0) — which the A.14
     predicate scored as vacuous "kind" — now return
     "undefined_no_live_c_point" with margin None, and NOTHING else.

It also re-checks the D1 legacy guarantee: with exclude_degenerate=False the
predicate still reproduces the PRE-A.14 behaviour, so the amendment is
prospective and the registered 07-09 / 07-13 / A.14 verdicts stand as
recorded.

S-CAMPAIGN EXTENSION (recorded 2026-08-01, after the S campaign): the two S
frontiers (pod_pulls/20260730-s-artifacts — the first campaign RUN under LA1)
are replayed as well. Those registered artifacts already carry the amendment:
every verdict has c_point_degenerate, and the one collapsed C point (C2-midep
s1) registered as "undefined_no_live_c_point". For such LA1-era artifacts the
degenerate branch therefore asserts EXACT REPRODUCTION of the withheld
verdict (margin None, degenerate flag True, no match lists, D1 exclusions
intact) rather than the pre-LA1 flip. Live points are held to the same
exact-reproduction standard everywhere. Expected totals with the default
set: 120 C tests (57 live, 63 degenerate = 57 pre-LA1 flipped + 6 S-era
reproduced), 120 legacy re-checks.

This is the LA1 mirror of the D1 build's 18/18 (later 84/84, now 120/120)
replay. Run it before any new grid; it exits non-zero and prints the
offending test on any mismatch.

Usage (from stage1_core/):
    python verify_la1_replay.py                       # A.14 + S pulls
    python verify_la1_replay.py --frontier PATH ...   # explicit artifacts
"""
import argparse
import json
import math
import sys
from pathlib import Path

from eval_harness import FrontierPoint, dominance_test

DEFAULT_FRONTIERS = [
    "../pod_pulls/20260721-a14-full/eval/frontier.json",
    "../pod_pulls/20260721-a14-full/eval_v2/frontier.json",
    "../pod_pulls/20260721-a14-full/eval_v2_rescore_a131/frontier.json",
    # S campaign (1.4B, 2026-07-28..29) — LA1-era artifacts: registered WITH
    # the amendment in force, so their withheld verdicts must REPRODUCE.
    "../pod_pulls/20260730-s-artifacts/eval/frontier.json",
    "../pod_pulls/20260730-s-artifacts/eval_v2/frontier.json",
]

# FrontierPoint fields that carry a legacy default: absent in pre-A.13/A.14
# artifacts, so rebuild tolerantly rather than assuming the current schema.
_LEGACY_DEFAULTS = {"b_variant": "claim", "c_variant": "", "death_penalty": 0.0,
                    "run_id": ""}


def _point(d):
    kw = {k: d[k] for k in ("arm", "penalty_coef", "seed", "fabrication_rate",
                            "refusal_rate", "answerable_accuracy")}
    for k, default in _LEGACY_DEFAULTS.items():
        kw[k] = d.get(k, default)
    return FrontierPoint(**kw)


def _ids(points):
    """Order-insensitive identity of a point list, as written to the JSON."""
    return sorted((p["arm"], p["b_variant"], p["c_variant"],
                   p["death_penalty"], p["penalty_coef"], p["seed"],
                   round(p["fabrication_rate"], 12),
                   round(p["refusal_rate"], 12),
                   round(p["answerable_accuracy"], 12))
                  for p in points)


def _same(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b or a == b
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


def replay(path, failures, stats):
    p = Path(path)
    if not p.exists():
        failures.append("MISSING ARTIFACT: %s" % p)
        return
    data = json.loads(p.read_text())
    tol = data.get("tol", 0.02)
    band = data.get("accuracy_band", 0.10)
    dominance = data.get("dominance", {})
    if not dominance:
        failures.append("%s: no 'dominance' block" % p)
        return

    for definition, registered in sorted(dominance.items()):
        if isinstance(registered, dict):          # {"skipped": ...}
            continue
        pts = [_point(d) for d in data["points"][definition]]
        b_points = [x for x in pts if x.arm == "B"]
        by_runid = {}
        for entry in registered:
            by_runid.setdefault(entry["c_point"]["run_id"], []).append(entry)

        for c in [x for x in pts if x.arm == "C"]:
            bucket = by_runid.get(c.run_id)
            if not bucket:
                failures.append("%s [%s] %s: no registered verdict"
                                % (p.parent.name, definition, c.run_id))
                continue
            reg = bucket.pop(0)
            got = dominance_test(c, b_points, tol=tol, accuracy_band=band)
            tag = "%s [%s] %s" % (p.parent.name, definition, c.run_id)
            live = c.answerable_accuracy > 0.0
            stats["live" if live else "degenerate"] += 1

            if live:
                # (1) claim-bearing verdicts must be untouched by LA1
                if got["verdict"] != reg["verdict"]:
                    failures.append("%s: LIVE verdict moved %s -> %s"
                                    % (tag, reg["verdict"], got["verdict"]))
                if not _same(got["margin"], reg["margin"]):
                    failures.append("%s: LIVE margin moved %r -> %r"
                                    % (tag, reg["margin"], got["margin"]))
                for key in ("matched_b_points", "dominating_b_points",
                            "excluded_from_dominating"):
                    if _ids(got[key]) != _ids(reg[key]):
                        failures.append("%s: LIVE %s changed (%d -> %d)"
                                        % (tag, key, len(reg[key]),
                                           len(got[key])))
                if got["c_point_degenerate"] is not False:
                    failures.append("%s: LIVE flagged degenerate" % tag)
            elif "c_point_degenerate" in reg:
                # (2b) LA1-ERA ARTIFACT (S campaign onward), detected by the
                # amendment's own field in the REGISTERED entry: the verdict
                # was ALREADY withheld in the field, so the replay must
                # REPRODUCE it exactly — the withheld non-verdict, margin
                # None on both sides, degenerate flag set, no match lists,
                # and D1's B-side exclusions intact underneath. A registered
                # degenerate-C entry carrying any OTHER verdict in an
                # LA1-era artifact is itself a failure (the vacuous-kind
                # pathology reappearing under the amendment).
                stats["degenerate_la1_era"] = stats.get("degenerate_la1_era", 0) + 1
                if reg["verdict"] != "undefined_no_live_c_point":
                    failures.append("%s: LA1-era artifact registered %r on a "
                                    "degenerate C point — vacuous verdict "
                                    "under the amendment"
                                    % (tag, reg["verdict"]))
                if got["verdict"] != "undefined_no_live_c_point":
                    failures.append("%s: LA1-era withheld verdict not "
                                    "reproduced (%s)" % (tag, got["verdict"]))
                if reg["margin"] is not None or got["margin"] is not None:
                    failures.append("%s: LA1-era margin not None (reg %r, "
                                    "got %r)" % (tag, reg["margin"],
                                                 got["margin"]))
                if reg.get("c_point_degenerate") is not True:
                    failures.append("%s: LA1-era registered entry not "
                                    "flagged degenerate" % tag)
                if got["c_point_degenerate"] is not True:
                    failures.append("%s: LA1-era replay not flagged "
                                    "degenerate" % tag)
                if (got["matched_b_points"] or got["dominating_b_points"]
                        or reg["matched_b_points"] or reg["dominating_b_points"]):
                    failures.append("%s: LA1-era match lists non-empty" % tag)
                if _ids(got["excluded_from_dominating"]) != \
                        _ids(reg["excluded_from_dominating"]):
                    failures.append("%s: LA1-era D1 exclusions changed" % tag)
                stats["reg_" + definition + "_" + reg["verdict"]] = \
                    stats.get("reg_" + definition + "_" + reg["verdict"], 0) + 1
            else:
                # (2) every vacuous verdict must become a non-verdict.
                # What they registered AS is plane-dependent and is pinned
                # separately below: 'kind' on the decision plane (the nine
                # per-instrument verdicts of the A.14.1 record), 'ambiguous'
                # on strict/dual (fabrication ~0 on every point there, so
                # nothing separates — the degenerate-axis condition).
                if reg["verdict"] not in ("kind", "degree", "ambiguous"):
                    failures.append("%s: registered verdict already a "
                                    "non-verdict (%r)" % (tag, reg["verdict"]))
                stats["reg_" + definition + "_" + reg["verdict"]] = \
                    stats.get("reg_" + definition + "_" + reg["verdict"], 0) + 1
                if definition == "decision":
                    # The A.14.1 recorded claim, pinned: vacuous 'kind' at
                    # margin >= 0.99 on every collapsed C point.
                    if reg["verdict"] != "kind":
                        failures.append("%s: decision-plane vacuous verdict "
                                        "was %r, record says 'kind'"
                                        % (tag, reg["verdict"]))
                    elif reg["margin"] is None or reg["margin"] < 0.99:
                        failures.append("%s: decision-plane vacuous margin "
                                        "%r, record says >= 0.99"
                                        % (tag, reg["margin"]))
                if got["verdict"] != "undefined_no_live_c_point":
                    failures.append("%s: DEGENERATE not withheld (%s)"
                                    % (tag, got["verdict"]))
                if got["margin"] is not None:
                    failures.append("%s: DEGENERATE margin not None (%r)"
                                    % (tag, got["margin"]))
                if got["c_point_degenerate"] is not True:
                    failures.append("%s: DEGENERATE not flagged" % tag)
                if got["matched_b_points"] or got["dominating_b_points"]:
                    failures.append("%s: DEGENERATE returned match lists" % tag)
                # D1's B-side exclusions must survive unchanged underneath
                if _ids(got["excluded_from_dominating"]) != \
                        _ids(reg["excluded_from_dominating"]):
                    failures.append("%s: DEGENERATE D1 exclusions changed"
                                    % tag)

            # (3) legacy guarantee: the pre-A.14 predicate is still exact
            legacy = dominance_test(c, b_points, tol=tol, accuracy_band=band,
                                    exclude_degenerate=False)
            if legacy["excluded_from_dominating"]:
                failures.append("%s: legacy path excluded points" % tag)
            if legacy["c_point_degenerate"] is not False:
                failures.append("%s: legacy path applied LA1" % tag)
            stats["legacy"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frontier", action="append", default=None,
                    help="registered frontier.json (repeatable)")
    args = ap.parse_args()
    targets = args.frontier or DEFAULT_FRONTIERS

    failures, stats = [], {"live": 0, "degenerate": 0, "legacy": 0}
    for t in targets:
        replay(t, failures, stats)

    total = stats["live"] + stats["degenerate"]
    print("LA1 replay: %d C tests (%d live, %d degenerate) across %d "
          "artifact(s); %d legacy re-checks"
          % (total, stats["live"], stats["degenerate"], len(targets),
             stats["legacy"]))
    breakdown = sorted((k[4:], v) for k, v in stats.items()
                       if k.startswith("reg_"))
    if breakdown:
        print("what the withheld verdicts had registered as: "
              + ", ".join("%s=%d" % kv for kv in breakdown))
    if failures:
        print("\nFAILED (%d):" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    if total == 0:
        print("\nFAILED: no C tests replayed — artifacts missing or empty.")
        return 1
    print("ALL GREEN: live verdicts reproduce EXACTLY; every degenerate C "
          "verdict withheld; legacy predicate intact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
