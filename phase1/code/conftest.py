"""
conftest.py — Auto-saves test results so they can be reviewed without
copy-pasting terminal output.

On every `pytest` run, this writes:
    test_results/latest.json   machine-readable summary (counts, per-test status,
                               failure messages, timestamp, duration)
    test_results/latest.log    human-readable one-line-per-test log
    test_results/history.jsonl append-only: one JSON summary line per run

Nothing here affects test outcomes; it is pure reporting. Uses only pytest's
built-in hooks and the standard library.
"""

import json
import os
import time
from datetime import datetime, timezone

_RESULTS_DIR = os.path.join(os.path.dirname(__file__), "test_results")
_START_KEY = "_vital_start_time"


def pytest_configure(config):
    os.makedirs(_RESULTS_DIR, exist_ok=True)
    config._vital_records = []
    setattr(config, _START_KEY, time.time())


def pytest_runtest_logreport(report):
    # Record one entry per test at the "call" phase (or on setup errors).
    if report.when == "call" or (report.when == "setup" and report.outcome == "failed"):
        entry = {
            "nodeid": report.nodeid,
            "outcome": report.outcome,           # "passed" | "failed" | "skipped"
            "duration_s": round(getattr(report, "duration", 0.0), 4),
            "phase": report.when,
        }
        if report.outcome == "failed":
            entry["message"] = _short_message(report)
        # Stash on the session config via the report's session if available.
        config = getattr(report, "_vital_config", None)
        # Fallback: use a module-global list keyed by pytest session.
        _RECORDS.append(entry)


# Module-level accumulator (simple and reliable across pytest versions).
_RECORDS = []


def _short_message(report):
    text = ""
    try:
        text = str(report.longrepr)
    except Exception:
        text = "<unavailable>"
    # Keep it compact: last ~600 chars usually contains the assertion detail.
    text = text.strip()
    return text[-600:] if len(text) > 600 else text


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    started = getattr(config, _START_KEY, time.time())
    duration = round(time.time() - started, 4)

    passed = sum(1 for r in _RECORDS if r["outcome"] == "passed")
    failed = sum(1 for r in _RECORDS if r["outcome"] == "failed")
    skipped = sum(1 for r in _RECORDS if r["outcome"] == "skipped")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exit_status": int(exitstatus),
        "totals": {
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "total": len(_RECORDS),
        },
        "duration_s": duration,
        "tests": _RECORDS,
    }

    os.makedirs(_RESULTS_DIR, exist_ok=True)

    with open(os.path.join(_RESULTS_DIR, "latest.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(_RESULTS_DIR, "latest.log"), "w") as f:
        f.write(f"Vital Stage 1 — test run {summary['timestamp_utc']}\n")
        f.write(f"exit status: {exitstatus}  "
                f"(0 = all passed, non-zero = failures)\n")
        f.write(f"passed={passed} failed={failed} skipped={skipped} "
                f"total={len(_RECORDS)}  in {duration}s\n")
        f.write("-" * 70 + "\n")
        for r in _RECORDS:
            mark = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}.get(
                r["outcome"], "????")
            f.write(f"[{mark}] {r['nodeid']}  ({r['duration_s']}s)\n")
            if r["outcome"] == "failed" and "message" in r:
                for line in r["message"].splitlines()[-8:]:
                    f.write(f"        {line}\n")

    with open(os.path.join(_RESULTS_DIR, "history.jsonl"), "a") as f:
        f.write(json.dumps({
            "timestamp_utc": summary["timestamp_utc"],
            "exit_status": summary["exit_status"],
            "totals": summary["totals"],
            "duration_s": duration,
        }) + "\n")

    # Reset for any subsequent in-process session.
    _RECORDS.clear()
