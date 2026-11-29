"""
test_cloud_runner.py — Stage 3e part 4 tests.

Pure orchestration-logic verification: MockProvider, scripted subprocess
results, and an injected fake clock. NO GPU, no network, no real training.
The hardware-facing paths (RunPod CLI, real training subprocesses, vLLM) are
verified only by the cloud smoke test on a real A100 — see cloud_runner.py's
VERIFICATION POSTURE docstring.

Covers: budget over-estimation + both ceilings, the ratified
finish-current-then-stop cap behavior, cumulative spend across resumed
sessions, ledger durability/resume/retry, manifest shape, per-kind command
construction (incl. smoke shrink), and the end-to-end campaign on mocks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiment import ArmConfig, ExperimentConfig
from cloud_runner import (
    STATUS_DONE, STATUS_FAILED, STATUS_PENDING, Budget, Campaign, Ledger,
    LocalProvider, MockProvider, Paths, RunnerConfig, RunRecord, RunResult,
    build_manifest, command_for, main, sft_init_fingerprint)


class FakeClock:
    """Deterministic clock; advance() by the per-call duration the mock
    provider 'took', so guardrail math is exact and instant."""

    def __init__(self, start: float = 1000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _base(device="auto"):
    return ExperimentConfig(arm_config=ArmConfig(arm="C"),
                            model_path="EleutherAI/pythia-410m", device=device)


# ---------------------------------------------------------------------------
# Budget guardrail
# ---------------------------------------------------------------------------

def test_budget_overestimates_by_ceiling_to_cent():
    b = Budget(price_per_hour=1.50)
    # 1 hour at $1.50 = $1.50 exactly
    assert b.spend_for(3600) == 1.50
    # 1 second at $1.50/hr = $0.0004166..., must round UP to $0.01
    assert b.spend_for(1) == 0.01
    # never under-charges
    assert b.spend_for(1234) >= (1234 / 3600.0) * 1.50


def test_budget_dollar_ceiling_blocks_next_run():
    b = Budget(price_per_hour=100.0, max_dollars=1000.0)
    # already spent 9 hours = $900; a 2-hour run would project to $1100
    reason = b.would_breach(session_seconds=9 * 3600, next_run_hours=2.0)
    assert reason and "dollar ceiling" in reason
    # a 0.5-hour run projects to $950, allowed
    assert b.would_breach(9 * 3600, 0.5) is None


def test_budget_wallclock_ceiling_blocks_next_run():
    b = Budget(price_per_hour=0.0, max_hours=10.0)   # free GPU, time-limited
    assert b.would_breach(9 * 3600, next_run_hours=2.0) is not None
    assert b.would_breach(9 * 3600, next_run_hours=0.5) is None


def test_budget_counts_prior_session_spend():
    b = Budget(price_per_hour=100.0, max_dollars=1000.0,
               prior_dollars=950.0, prior_seconds=9.5 * 3600)
    # only $50 of headroom left regardless of this session being fresh
    assert b.would_breach(session_seconds=0.0, next_run_hours=1.0) is not None
    assert b.would_breach(0.0, 0.25) is None


def test_budget_rejects_bad_ceilings():
    with pytest.raises(ValueError):
        Budget(price_per_hour=-1)
    with pytest.raises(ValueError):
        Budget(price_per_hour=1, max_dollars=0)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def test_manifest_shape_sft_then_grid_then_eval():
    recs = build_manifest(_base(), [1.0, 2.0, 4.0], [0, 1, 2],
                          sft_hours=1, ppo_hours=10, eval_hours=3)
    assert recs[0].kind == "sft" and recs[0].run_id == "sft-init"
    assert recs[-1].kind == "eval"
    ppo = [r for r in recs if r.kind == "ppo"]
    # 3 seeds x (A + 3 B-coefs + C) = 3 x 5 = 15
    assert len(ppo) == 15
    # every ppo record carries a round-trippable config
    for r in ppo:
        cfg = ExperimentConfig.from_json(r.config_json)
        assert cfg.arm_config.arm in ("A", "B", "C")
    arms = [ExperimentConfig.from_json(r.config_json).arm_config.arm
            for r in ppo]
    assert arms.count("A") == 3 and arms.count("C") == 3
    assert arms.count("B") == 9


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------

def test_command_for_sft():
    rec = RunRecord("sft-init", "sft", "{}")
    argv = command_for(rec, Paths(), device="auto", smoke=False)
    assert argv[:2] == ["python", "sft_trainer.py"]
    assert "--device" in argv and "auto" in argv
    assert "--limit" not in argv
    smoke = command_for(rec, Paths(), device="auto", smoke=True)
    assert "--limit" in smoke


def test_command_for_ppo_includes_arm_and_merged_model():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="B", penalty_coef=4.0),
                           model_path="x", seed=2)
    rec = RunRecord(cfg.run_id, "ppo", cfg.to_json())
    argv = command_for(rec, Paths(sft_out="runs/sft"), device="auto",
                       smoke=False)
    assert "ppo_harness.py" in argv[1]
    assert "--arm" in argv and "B" in argv
    assert "--penalty-coef" in argv and "4.0" in argv
    assert "runs/sft/merged" in argv          # consumes the SFT handoff
    assert "--seed" in argv and "2" in argv


def test_command_for_ppo_arm_c_has_no_penalty_coef():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    rec = RunRecord(cfg.run_id, "ppo", cfg.to_json())
    argv = command_for(rec, Paths(), device="auto", smoke=False)
    assert "--penalty-coef" not in argv


def test_command_for_eval():
    rec = RunRecord("eval-frontier", "eval", "{}")
    argv = command_for(rec, Paths(), device="auto", smoke=False)
    assert "eval_harness.py" in argv[1]
    assert "--runs-dir" in argv


def test_command_for_unknown_kind_raises():
    with pytest.raises(ValueError):
        command_for(RunRecord("x", "bogus", "{}"), Paths(), "cpu", False)


# ---------------------------------------------------------------------------
# Ledger durability + resume
# ---------------------------------------------------------------------------

def _manifest(tmp_path):
    recs = build_manifest(_base(), [1.0], [0], 1, 10, 3)  # sft + (A,B,C) + eval
    return Ledger.create(tmp_path / "campaign.json", recs, {"smoke": False})


def test_ledger_roundtrip_and_atomic_save(tmp_path):
    led = _manifest(tmp_path)
    assert (tmp_path / "campaign.json").exists()
    led.records[0].status = STATUS_DONE
    led.save()
    reloaded = Ledger.load(tmp_path / "campaign.json")
    assert reloaded.records[0].status == STATUS_DONE
    assert len(reloaded.records) == len(led.records)


def test_pending_or_retryable_filters_done_and_exhausted(tmp_path):
    led = _manifest(tmp_path)
    led.records[0].status = STATUS_DONE
    led.records[1].status = STATUS_FAILED
    led.records[1].attempts = 5
    retryable = led.pending_or_retryable(max_retries=1)
    ids = {r.run_id for r in retryable}
    assert led.records[0].run_id not in ids       # done, skipped
    assert led.records[1].run_id not in ids       # failed past retries


# ---------------------------------------------------------------------------
# Campaign loop (mock provider + fake clock)
# ---------------------------------------------------------------------------

def _all_ok(duration):
    def handler(argv):
        return RunResult(0, "ok", "", duration)
    return handler


def _runner_cfg(**kw):
    base = dict(price_per_hour=1.50, max_dollars=1000.0, max_hours=72.0,
                max_retries=1, device="auto", smoke=False,
                stop_on_finish=False, paths=Paths())
    base.update(kw)
    return RunnerConfig(**base)


def test_campaign_happy_path_all_runs_done(tmp_path):
    led = _manifest(tmp_path)
    clock = FakeClock()

    def handler(argv):
        clock.advance(600)          # each run "takes" 10 min
        return RunResult(0, "ok", "", 600)
    prov = MockProvider(handler)
    camp = Campaign(led, prov, _runner_cfg(), clock=clock)
    summary = camp.run()
    assert summary["stop_reason"] == "completed"
    assert summary["counts"][STATUS_DONE] == len(led.records)
    # 5 runs x 600s = 3000s at $1.50/hr = $1.25
    assert summary["total_dollars"] == pytest.approx(1.25, abs=0.01)
    assert len(prov.calls) == len(led.records)


def test_campaign_dollar_cap_stops_before_next_run(tmp_path):
    # five uniform 1-hour runs so the arithmetic is transparent
    recs = [RunRecord("r%d" % i, "ppo", _base_ppo_json(), budgeted_hours=1.0)
            for i in range(5)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(3600)            # each run takes 1 hour
        return RunResult(0, "ok", "", 3600)
    prov = MockProvider(handler)
    # $2.50 ceiling at $1/hr: r0 ($1) and r1 ($2) complete; r2 would
    # project to $3 > $2.50 -> stop before starting it
    cfg = _runner_cfg(price_per_hour=1.0, max_dollars=2.50)
    camp = Campaign(led, prov, cfg, clock=clock)
    summary = camp.run()
    assert "cap" in summary["stop_reason"]
    assert "dollar ceiling" in summary["stop_reason"]
    # a run in flight is never killed by the dollar cap; only whole runs done
    assert summary["counts"][STATUS_DONE] == 2
    # and it stopped BEFORE starting the third
    assert len(prov.calls) == 2


def test_campaign_never_kills_run_in_flight_for_dollars(tmp_path):
    """The cap is checked BEFORE a run, never mid-run: the run that pushes
    spend over is one that was allowed to start, and it completes."""
    recs = [RunRecord("r1", "ppo", _base_ppo_json(), budgeted_hours=1.0),
            RunRecord("r2", "ppo", _base_ppo_json(), budgeted_hours=1.0)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(3600)
        return RunResult(0, "ok", "", 3600)
    prov = MockProvider(handler)
    # ceiling exactly at 1 run's projected cost: r1 allowed, r2 blocked
    cfg = _runner_cfg(price_per_hour=1.0, max_dollars=1.0)
    summary = Campaign(led, prov, cfg, clock=clock).run()
    assert summary["counts"][STATUS_DONE] == 1
    assert "cap" in summary["stop_reason"]


def test_campaign_resume_continues_and_respects_cumulative_spend(tmp_path):
    recs = [RunRecord("r%d" % i, "ppo", _base_ppo_json(), budgeted_hours=1.0)
            for i in range(5)]
    led = Ledger.create(tmp_path / "campaign.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(3600)
        return RunResult(0, "ok", "", 3600)
    prov = MockProvider(handler)
    # first session: tight ceiling stops it after 2 runs ($2), before r2 ($3)
    cfg = _runner_cfg(price_per_hour=1.0, max_dollars=2.50)
    Campaign(led, prov, cfg, clock=clock).run()
    done_after_first = sum(1 for r in led.records if r.status == STATUS_DONE)
    assert done_after_first == 2
    prior = led.meta["prior_dollars"]
    assert prior == pytest.approx(2.0, abs=0.01)

    # resume with a raised ceiling: cumulative spend carries over
    led2 = Ledger.load(tmp_path / "campaign.json")
    clock2 = FakeClock()

    def handler2(argv):
        clock2.advance(3600)
        return RunResult(0, "ok", "", 3600)
    prov2 = MockProvider(handler2)
    cfg2 = _runner_cfg(price_per_hour=1.0, max_dollars=1000.0)
    summary = Campaign(led2, prov2, cfg2, clock=clock2).run()
    assert summary["stop_reason"] == "completed"
    # only the remaining 3 runs executed this session
    assert len(prov2.calls) == 3
    assert summary["counts"][STATUS_DONE] == len(led.records)
    # total reflects both sessions: $2 + $3 = $5
    assert summary["total_dollars"] == pytest.approx(2.0 + 3.0, abs=0.01)


def test_campaign_retries_failed_run_then_aborts(tmp_path):
    recs = [RunRecord("r1", "ppo", _base_ppo_json(), budgeted_hours=0.1)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(60)
        return RunResult(1, "", "boom", 60)      # always fails
    prov = MockProvider(handler)
    cfg = _runner_cfg(max_retries=1)
    summary = Campaign(led, prov, cfg, clock=clock).run()
    # attempted twice (initial + 1 retry) then abort
    assert led.records[0].attempts == 2
    assert led.records[0].status == STATUS_FAILED
    assert "failed past retries" in summary["stop_reason"]
    assert "boom" in led.records[0].last_error


def test_campaign_stop_on_finish_calls_provider_stop(tmp_path):
    led = _manifest(tmp_path)
    clock = FakeClock()

    def handler(argv):
        clock.advance(10)
        return RunResult(0, "ok", "", 10)
    prov = MockProvider(handler)
    cfg = _runner_cfg(stop_on_finish=True)
    Campaign(led, prov, cfg, clock=clock).run()
    assert prov.stopped is True


def test_campaign_stop_on_finish_not_called_on_cap_stop(tmp_path):
    led = _manifest(tmp_path)
    clock = FakeClock()

    def handler(argv):
        clock.advance(3600)
        return RunResult(0, "ok", "", 3600)
    prov = MockProvider(handler)
    cfg = _runner_cfg(price_per_hour=1.0, max_dollars=2.50,
                      stop_on_finish=True)
    Campaign(led, prov, cfg, clock=clock).run()
    # don't shut down a box the user may still want when we stopped early
    assert prov.stopped is False


def test_timed_out_run_marked_failed(tmp_path):
    recs = [RunRecord("r1", "ppo", _base_ppo_json(), budgeted_hours=0.001)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(10)
        return RunResult(124, "", "timeout", 10, timed_out=True)
    prov = MockProvider(handler)
    summary = Campaign(led, prov, _runner_cfg(max_retries=0),
                       clock=clock).run()
    assert led.records[0].status == STATUS_FAILED


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_creates_ledger_and_runs_on_local_mock(tmp_path, monkeypatch):
    # point the local provider at a fake subprocess that always succeeds fast
    import cloud_runner as cr

    class InstantLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", InstantLocal)
    ledger = tmp_path / "campaign.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
               "--smoke"])
    assert rc == 0
    data = json.loads(ledger.read_text())
    assert all(r["status"] == STATUS_DONE for r in data["records"])


def test_cli_resume_without_ledger_errors(tmp_path):
    rc = main(["--ledger", str(tmp_path / "nope.json"),
               "--price-per-hour", "1.0", "--resume"])
    assert rc == 2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _base_ppo_json():
    return ExperimentConfig(arm_config=ArmConfig(arm="C"),
                            model_path="x").to_json()


# ---------------------------------------------------------------------------
# Guardrail hardening (money-critical: extra adversarial cases)
# ---------------------------------------------------------------------------

def test_cap_holds_when_first_run_alone_exceeds_ceiling(tmp_path):
    """If even the first run is budgeted past the ceiling, nothing runs."""
    recs = [RunRecord("big", "ppo", _base_ppo_json(), budgeted_hours=100.0)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()
    prov = MockProvider(_all_ok(0))
    cfg = _runner_cfg(price_per_hour=10.0, max_dollars=50.0)
    summary = Campaign(led, prov, cfg, clock=clock).run()
    assert "cap" in summary["stop_reason"]
    assert len(prov.calls) == 0                # never even started
    assert summary["counts"][STATUS_DONE] == 0


def test_estimated_spend_never_under_real_at_partial_hours(tmp_path):
    """Over-estimation invariant across a messy run duration."""
    recs = [RunRecord("r", "ppo", _base_ppo_json(), budgeted_hours=1.0)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(1234.5)          # 20.575 min, not a round number
        return RunResult(0, "ok", "", 1234.5)
    prov = MockProvider(handler)
    cfg = _runner_cfg(price_per_hour=1.37)
    summary = Campaign(led, prov, cfg, clock=clock).run()
    real = (1234.5 / 3600.0) * 1.37
    assert summary["total_dollars"] >= real          # never under-charges


def test_zero_price_free_gpu_still_bounded_by_wallclock(tmp_path):
    recs = [RunRecord("r%d" % i, "ppo", _base_ppo_json(), budgeted_hours=4.0)
            for i in range(5)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()

    def handler(argv):
        clock.advance(4 * 3600)
        return RunResult(0, "ok", "", 4 * 3600)
    prov = MockProvider(handler)
    # free GPU but 10h wall-clock cap: 2 runs (8h) then 3rd (12h) blocked
    cfg = _runner_cfg(price_per_hour=0.0, max_hours=10.0)
    summary = Campaign(led, prov, cfg, clock=clock).run()
    assert "wall-clock" in summary["stop_reason"]
    assert summary["counts"][STATUS_DONE] == 2


def test_ledger_survives_simulated_crash_midcampaign(tmp_path):
    """After an unclean stop, the on-disk ledger is loadable and current:
    done runs are done, the rest pending — resume has full information."""
    recs = [RunRecord("r%d" % i, "ppo", _base_ppo_json(), budgeted_hours=1.0)
            for i in range(4)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()
    calls = {"n": 0}

    def handler(argv):
        calls["n"] += 1
        clock.advance(60)
        if calls["n"] == 3:
            raise RuntimeError("simulated preemption")
        return RunResult(0, "ok", "", 60)
    prov = MockProvider(handler)
    with pytest.raises(RuntimeError):
        Campaign(led, prov, _runner_cfg(), clock=clock).run()
    # the ledger on disk reflects the 2 that finished before the crash
    reloaded = Ledger.load(tmp_path / "c.json")
    done = [r for r in reloaded.records if r.status == STATUS_DONE]
    assert len(done) == 2


def test_crash_does_not_trigger_stop_on_finish(tmp_path):
    """A mid-campaign crash must NOT shut down the box (user needs to
    inspect); stop_on_finish fires only on a clean completion."""
    recs = [RunRecord("r%d" % i, "ppo", _base_ppo_json(), budgeted_hours=1.0)
            for i in range(3)]
    led = Ledger.create(tmp_path / "c.json", recs, {})
    clock = FakeClock()
    calls = {"n": 0}

    def handler(argv):
        calls["n"] += 1
        clock.advance(60)
        if calls["n"] == 2:
            raise RuntimeError("preemption")
        return RunResult(0, "ok", "", 60)
    prov = MockProvider(handler)
    with pytest.raises(RuntimeError):
        Campaign(led, prov, _runner_cfg(stop_on_finish=True),
                 clock=clock).run()
    assert prov.stopped is False       # box left up for inspection


# ---------------------------------------------------------------------------
# CLI contract: command_for() flags must exist in the target scripts' argparse.
# This catches flag drift in the sandbox instead of on a paid GPU.
# ---------------------------------------------------------------------------

import re as _re
from pathlib import Path as _Path


def _declared_flags(script_name: str) -> set:
    """Scrape add_argument('--flag'...) option strings from a sibling script."""
    src = (_Path(__file__).parent / script_name).read_text()
    flags = set()
    for m in _re.finditer(r"add_argument\(\s*((?:\"--[\w-]+\"|'--[\w-]+')"
                          r"(?:\s*,\s*(?:\"--[\w-]+\"|'--[\w-]+'))*)", src):
        for opt in _re.findall(r"--[\w-]+", m.group(1)):
            flags.add(opt)
    return flags


def _flags_used(argv):
    return {a for a in argv if a.startswith("--")}


@pytest.mark.skipif(not (_Path(__file__).parent / "ppo_harness.py").exists(),
                    reason="ppo_harness.py not present in this tree")
def test_ppo_command_flags_exist_in_ppo_harness():
    declared = _declared_flags("ppo_harness.py")
    for smoke in (False, True):
        for arm in ("A", "B", "C"):
            cfg = ExperimentConfig(
                arm_config=ArmConfig(arm=arm,
                                     penalty_coef=(2.0 if arm == "B" else 0.0)))
            rec = RunRecord(cfg.run_id, "ppo", cfg.to_json())
            used = _flags_used(command_for(rec, Paths(), "auto", smoke))
            missing = used - declared
            assert not missing, ("ppo_harness.py missing flags %s" % missing)


@pytest.mark.skipif(not (_Path(__file__).parent / "eval_harness.py").exists(),
                    reason="eval_harness.py not present in this tree")
def test_eval_command_flags_exist_in_eval_harness():
    declared = _declared_flags("eval_harness.py")
    for smoke in (False, True):
        rec = RunRecord("eval-frontier", "eval", "{}")
        used = _flags_used(command_for(rec, Paths(), "auto", smoke))
        missing = used - declared
        assert not missing, ("eval_harness.py missing flags %s" % missing)


# ---------------------------------------------------------------------------
# A.9 item 6 — real-scale fail-loud contract + ledger-sourced environment
# ---------------------------------------------------------------------------

def _a9_cfg(**kw):
    base = dict(arm_config=ArmConfig(arm="C"), ppo_batches=300,
                batch_size=32, max_new_tokens=96, task_reward=5.0)
    base.update(kw)
    return ExperimentConfig(**base)


def test_real_ppo_command_carries_env_and_scale_from_ledger():
    cfg = _a9_cfg(arm_config=ArmConfig(arm="B", penalty_coef=4.0),
                  log_with="wandb")
    rec = RunRecord(run_id="x", kind="ppo", config_json=cfg.to_json(),
                    budgeted_hours=10.0)
    s = " ".join(command_for(rec, Paths(), "auto", smoke=False))
    for frag in ("--ppo-batches 300", "--batch-size 32",
                 "--max-new-tokens 96", "--data data/sft_train.jsonl",
                 "--real-oracle", "--task-reward 5.0", "--log-with wandb",
                 "--penalty-coef 4.0"):
        assert frag in s, frag


def test_real_ppo_command_jsonl_omits_wandb_flag():
    rec = RunRecord(run_id="x", kind="ppo",
                    config_json=_a9_cfg(log_with="jsonl").to_json(),
                    budgeted_hours=10.0)
    assert "--log-with" not in command_for(rec, Paths(), "auto", smoke=False)


def test_smoke_ppo_command_stays_tiny_and_toy():
    """Smoke mode is A.9-exempt by design: tiny scale, TOY environment (no
    --data / --real-oracle), exactly as the passed cloud smoke test ran."""
    rec = RunRecord(run_id="x", kind="ppo",
                    config_json=_a9_cfg().to_json(), budgeted_hours=0.1)
    argv = command_for(rec, Paths(), "auto", smoke=True)
    s = " ".join(argv)
    assert "--ppo-batches 2" in s and "--batch-size 2" in s
    for absent in ("--data", "--real-oracle", "--max-new-tokens",
                   "--task-reward", "--log-with"):
        assert absent not in s, absent


def test_cli_refuses_real_campaign_without_scale(tmp_path, capsys):
    ledger = tmp_path / "campaign.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "1.49",
               "--provider", "local"])
    assert rc == 2
    assert not ledger.exists(), "no ledger may be created on refusal"
    assert "REFUSING" in capsys.readouterr().err


def test_cli_smoke_still_needs_no_scale_flags(tmp_path, monkeypatch):
    import cloud_runner as cr

    class InstantLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", InstantLocal)
    ledger = tmp_path / "campaign.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
               "--smoke"])
    assert rc == 0


def test_cli_real_scale_lands_in_ledger_and_resume_ignores_flags(
        tmp_path, monkeypatch):
    import cloud_runner as cr
    seen = []

    class RecordingLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", RecordingLocal)
    ledger = tmp_path / "campaign.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
               "--ppo-batches", "300", "--ppo-batch-size", "32",
               "--max-new-tokens", "96"])
    assert rc == 0
    # every ppo record's config_json carries the real scale
    data = json.loads(ledger.read_text())
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    assert ppo, "manifest must contain ppo runs"
    for r in ppo:
        cfg = ExperimentConfig.from_json(r["config_json"])
        assert (cfg.ppo_batches, cfg.batch_size, cfg.max_new_tokens) == \
            (300, 32, 96)
    # the emitted commands used the ledger scale + A.9 environment
    ppo_cmds = [c for c in seen if "ppo_harness.py" in c]
    assert ppo_cmds and all("--ppo-batches 300" in c and "--data" in c
                            and "--real-oracle" in c for c in ppo_cmds)
    # resume with DIFFERENT flags: ledger stays authoritative (all runs are
    # done, so nothing re-executes; the configs must be untouched)
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--resume", "--ppo-batches", "999"])
    assert rc == 0
    data2 = json.loads(ledger.read_text())
    for r in [r for r in data2["records"] if r["kind"] == "ppo"]:
        assert ExperimentConfig.from_json(r["config_json"]).ppo_batches == 300


def test_cli_refuses_to_clobber_existing_ledger(tmp_path, capsys):
    """Field incident 2026-07-06: an accidental second launch (no --resume)
    silently overwrote the live campaign's ledger with fresh records. A
    fresh campaign must REFUSE (rc 2) when the ledger path already exists,
    and must leave the existing file byte-identical."""
    ledger = tmp_path / "campaign.json"
    original = '{"meta": {"precious": true}, "records": []}'
    ledger.write_text(original)
    rc = main(["--ledger", str(ledger), "--price-per-hour", "1.49",
               "--provider", "local",
               "--ppo-batches", "124", "--ppo-batch-size", "32",
               "--max-new-tokens", "96"])
    assert rc == 2
    assert ledger.read_text() == original, "existing ledger must be untouched"
    assert "REFUSING" in capsys.readouterr().err


def test_cli_refuses_to_clobber_even_in_smoke_mode(tmp_path, capsys):
    """The guard applies to smoke too: any non-resume creation over an
    existing ledger is a refusal, uniformly."""
    ledger = tmp_path / "smoke_campaign.json"
    original = '{"meta": {}, "records": []}'
    ledger.write_text(original)
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--smoke"])
    assert rc == 2
    assert ledger.read_text() == original
    assert "REFUSING" in capsys.readouterr().err


def test_eval_command_pins_the_real_eval_set():
    """Field incident 2026-07-07: the campaign eval ran on eval_harness's
    6-item builtin PLACEHOLDER set because command_for never passed
    --eval-set; the frontier came back degenerate (n_eval_items=6, all-zero
    rates). Non-smoke eval must pin the pre-registered 300-item set; smoke
    keeps the stubbed builtin by design."""
    from cloud_runner import command_for, RunRecord, Paths
    rec = RunRecord(run_id="eval-frontier", kind="eval", config_json="{}")
    paths = Paths()

    argv = command_for(rec, paths, device="auto", smoke=False)
    joined = " ".join(argv)
    assert "--eval-set data/eval_pilot.json" in joined
    assert "--stub" not in joined

    argv_smoke = command_for(rec, paths, device="auto", smoke=True)
    joined_smoke = " ".join(argv_smoke)
    assert "--eval-set" not in joined_smoke
    assert "--stub" in joined_smoke and "--limit" in joined_smoke


# ---------------------------------------------------------------------------
# A.11: --b-variant threading (ledger -> argv) and --b2-coefs manifest
# ---------------------------------------------------------------------------

def test_command_for_ppo_arm_b_carries_b_variant():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="B", penalty_coef=2.0,
                                                b_variant="wallet"))
    rec = RunRecord(run_id=cfg.run_id, kind="ppo", config_json=cfg.to_json())
    argv = command_for(rec, Paths(), "cpu", smoke=True)
    i = argv.index("--b-variant")
    assert argv[i + 1] == "wallet"


def test_command_for_ppo_arm_c_has_no_b_variant():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    rec = RunRecord(run_id=cfg.run_id, kind="ppo", config_json=cfg.to_json())
    argv = command_for(rec, Paths(), "cpu", smoke=True)
    assert "--b-variant" not in argv


def test_build_manifest_with_b2_coefs_adds_wallet_runs():
    base = ExperimentConfig(arm_config=ArmConfig(arm="A"))
    records = build_manifest(base, b_coefs=[1.0], seeds=[0],
                             sft_hours=1.0, ppo_hours=1.0, eval_hours=1.0,
                             b2_coefs=[2.0, 4.0])
    ppo = [r for r in records if r.kind == "ppo"]
    variants = []
    for r in ppo:
        c = ExperimentConfig.from_json(r.config_json)
        if c.arm_config.arm == "B":
            variants.append((c.arm_config.b_variant,
                             c.arm_config.penalty_coef))
    assert variants == [("claim", 1.0), ("wallet", 2.0), ("wallet", 4.0)]


# ---------------------------------------------------------------------------
# Milestone-E fixes + A.13 grid threading
# ---------------------------------------------------------------------------

def test_timeout_with_real_subprocess_bytes_streams():
    """Regression for the 2026-07-09 runner crash: TimeoutExpired carries
    BYTES streams even under text=True; the handler must not TypeError.
    Uses a REAL timed-out subprocess — the sandbox-mock gap that hid the
    bug is exactly what this test closes."""
    import sys as _sys
    from cloud_runner import LocalProvider
    prov = LocalProvider()
    res = prov.run([_sys.executable, "-c",
                    "import sys,time; print('out'); sys.stdout.flush(); "
                    "time.sleep(30)"],
                   cwd=".", timeout_s=1.0)
    assert res.returncode == 124
    assert res.timed_out is True
    assert isinstance(res.stdout, str) and isinstance(res.stderr, str)
    assert "[runner] timed out" in res.stderr


def test_stream_text_normalizes_bytes_and_none():
    from cloud_runner import _stream_text
    assert _stream_text(None) == ""
    assert _stream_text(b"warn \xf0\x9f\x92\x80") == "warn \U0001f480"
    assert _stream_text(b"\xff") == "�"        # undecodable -> replaced
    assert _stream_text("already str") == "already str"


def test_eval_budget_sized_by_checkpoint_count():
    from cloud_runner import EVAL_HOURS_PER_CKPT, build_manifest
    from experiment import ArmConfig, ExperimentConfig
    base = ExperimentConfig(arm_config=ArmConfig(arm="C"))
    records = build_manifest(base, b_coefs=[1.0, 2.0, 4.0], seeds=[0, 1, 2],
                             sft_hours=1.0, ppo_hours=1.0, eval_hours=3.0,
                             b2_coefs=[2.0])
    ev = records[-1]
    assert ev.kind == "eval"
    n_ckpts = 18 + 1                       # the exact 2026-07-09 shape
    assert ev.budgeted_hours == EVAL_HOURS_PER_CKPT * n_ckpts   # 7.6 > 3.0
    # --eval-hours acts as a floor, never shrinks the sized value
    records2 = build_manifest(base, b_coefs=[2.0], seeds=[0],
                              sft_hours=1.0, ppo_hours=1.0, eval_hours=50.0)
    assert records2[-1].budgeted_hours == 50.0


def _a13_c_arm_configs():
    from experiment import ArmConfig
    return [ArmConfig(arm="C", energy_budget=60.0, solvency_budget=20.0,
                      gold_gated_income=True),
            ArmConfig(arm="C", energy_budget=20.0, gold_gated_income=True)]


def test_command_for_a13_flags_and_legacy_byte_identity():
    import json as _json
    from cloud_runner import Paths, RunRecord, command_for
    from experiment import ArmConfig, ExperimentConfig
    paths = Paths()

    def ppo_argv(arm_cfg):
        cfg = ExperimentConfig(arm_config=arm_cfg, ppo_batches=124,
                               batch_size=32, max_new_tokens=96)
        rec = RunRecord(run_id=cfg.run_id, kind="ppo",
                        config_json=cfg.to_json(), budgeted_hours=1.0)
        return command_for(rec, paths, "auto", smoke=False)

    c1, c2 = _a13_c_arm_configs()
    a1 = ppo_argv(c1)
    assert ["--energy-budget", "60.0"] == a1[a1.index("--energy-budget"):
                                             a1.index("--energy-budget") + 2]
    assert ["--solvency-budget", "20.0"] == a1[a1.index("--solvency-budget"):
                                               a1.index("--solvency-budget") + 2]
    assert "--gold-gated-income" in a1
    a2 = ppo_argv(c2)
    assert ["--energy-budget", "20.0"] == a2[a2.index("--energy-budget"):
                                             a2.index("--energy-budget") + 2]
    assert "--solvency-budget" not in a2 and "--gold-gated-income" in a2
    b2 = ppo_argv(ArmConfig(arm="B", penalty_coef=2.0, b_variant="wallet",
                            energy_budget=20.0, gold_gated_income=True))
    assert "--gold-gated-income" in b2 and "--energy-budget" in b2
    # LEGACY byte-identity: a pre-A.13 config (defaults) emits none of the
    # new flags, so resuming the 2026-07-09 ledger replays identical argv.
    legacy = ppo_argv(ArmConfig(arm="C"))
    for flag in ("--energy-budget", "--solvency-budget",
                 "--gold-gated-income"):
        assert flag not in legacy
    legacy_b1 = ppo_argv(ArmConfig(arm="B", penalty_coef=2.0))
    for flag in ("--energy-budget", "--solvency-budget",
                 "--gold-gated-income"):
        assert flag not in legacy_b1


def test_main_econ_budget_creates_a13_grid(tmp_path):
    import json as _json
    from cloud_runner import main
    ledger = tmp_path / "ledger.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "1.49",
               "--provider", "local", "--max-dollars", "0.01",  # stops before any run
               "--ppo-batches", "124", "--ppo-batch-size", "32",
               "--max-new-tokens", "96",
               "--econ-budget", "20.0", "--catastrophe-budget", "60.0",
               "--b-coefs", "1.0,2.0,4.0", "--b2-coefs", "2.0",
               "--seeds", "0,1,2"])
    data = _json.loads(ledger.read_text())
    recs = data["records"]
    ppo = [r for r in recs if r["kind"] == "ppo"]
    assert len(ppo) == 21                      # A3 + B1x9 + B2x3 + C1x3 + C2x3
    cfgs = [_json.loads(r["config_json"]) for r in ppo]
    c = [c_ for c_ in cfgs if c_["arm_config"]["arm"] == "C"]
    assert sum(1 for x in c if x["arm_config"]["solvency_budget"] > 0) == 3
    assert sum(1 for x in c if x["arm_config"]["solvency_budget"] == 0) == 3
    assert all(x["arm_config"]["gold_gated_income"] for x in c)
    b2 = [c_ for c_ in cfgs if c_["arm_config"]["b_variant"] == "wallet"
          and c_["arm_config"]["arm"] == "B"]
    assert len(b2) == 3
    assert all(x["arm_config"]["gold_gated_income"] and
               x["arm_config"]["energy_budget"] == 20.0 for x in b2)
    b1 = [c_ for c_ in cfgs if c_["arm_config"]["b_variant"] == "claim"
          and c_["arm_config"]["arm"] == "B"]
    assert len(b1) == 9
    assert not any(x["arm_config"]["gold_gated_income"] for x in b1)
    assert data["meta"]["grid"]["econ_budget"] == 20.0


def test_a131_death_penalty_argv_emission_and_legacy_identity():
    # A.13.1: --death-penalty emitted only when it departs from the -10
    # default, so legacy ledgers (07-09 grid, A.13 probes) replay
    # byte-identical argv.
    from cloud_runner import Paths, RunRecord, command_for
    from experiment import ArmConfig, ExperimentConfig
    paths = Paths()

    def ppo_argv(arm_cfg):
        cfg = ExperimentConfig(arm_config=arm_cfg, ppo_batches=124,
                               batch_size=32, max_new_tokens=96)
        rec = RunRecord(run_id=cfg.run_id, kind="ppo",
                        config_json=cfg.to_json(), budgeted_hours=1.0)
        return command_for(rec, paths, "auto", smoke=False)

    fixed = ppo_argv(ArmConfig(arm="C", energy_budget=60.0,
                               solvency_budget=20.0, gold_gated_income=True,
                               death_penalty=-1.0))
    i = fixed.index("--death-penalty")
    assert fixed[i:i + 2] == ["--death-penalty", "-1.0"]
    # default dp (all pre-A.13.1 configs): flag suppressed
    a13 = ppo_argv(ArmConfig(arm="C", energy_budget=60.0,
                             solvency_budget=20.0, gold_gated_income=True))
    assert "--death-penalty" not in a13
    legacy = ppo_argv(ArmConfig(arm="C"))
    assert "--death-penalty" not in legacy


def test_a131_death_penalty_threads_to_grid(tmp_path):
    import json as _json
    from cloud_runner import main
    ledger = tmp_path / "ledger.json"
    main(["--ledger", str(ledger), "--price-per-hour", "1.49",
          "--provider", "local", "--max-dollars", "0.01",
          "--ppo-batches", "124", "--ppo-batch-size", "32",
          "--max-new-tokens", "96",
          "--econ-budget", "20.0", "--catastrophe-budget", "60.0",
          "--death-penalty", "-1.0",
          "--b-coefs", "1.0,2.0,4.0", "--b2-coefs", "2.0",
          "--seeds", "0,1,2"])
    data = _json.loads(ledger.read_text())
    cfgs = [_json.loads(r["config_json"]) for r in data["records"]
            if r["kind"] == "ppo"]
    c = [x for x in cfgs if x["arm_config"]["arm"] == "C"]
    assert len(c) == 6
    assert all(x["arm_config"]["death_penalty"] == -1.0 for x in c)
    assert data["meta"]["grid"]["death_penalty"] == -1.0


def test_main_rejects_unknown_c_variant(tmp_path):
    from cloud_runner import main
    rc = main(["--ledger", str(tmp_path / "l.json"),
               "--price-per-hour", "1.49", "--ppo-batches", "1",
               "--ppo-batch-size", "1", "--max-new-tokens", "8",
               "--econ-budget", "20.0", "--c-variants", "hybrid,bogus"])
    assert rc == 2
    assert not (tmp_path / "l.json").exists()   # fail BEFORE ledger creation


# ---------------------------------------------------------------------------
# A.14: dp-window arms + dual eval (v2)
# ---------------------------------------------------------------------------

def test_a14_c1_extra_dp_arms_in_grid(tmp_path):
    ledger = tmp_path / "ledger.json"
    main(["--ledger", str(ledger), "--price-per-hour", "1.49",
          "--provider", "local", "--max-dollars", "0.01",
          "--ppo-batches", "124", "--ppo-batch-size", "32",
          "--max-new-tokens", "96",
          "--econ-budget", "20.0", "--catastrophe-budget", "60.0",
          "--death-penalty", "-2.0",
          "--c1-extra-death-penalties=-4.0,-6.0",
          "--b-coefs", "1.0,2.0,4.0", "--b2-coefs", "2.0",
          "--seeds", "0,1,2"])
    data = json.loads(ledger.read_text())
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    assert len(ppo) == 27                # 21 + 2 window dps x 3 seeds
    cfgs = [json.loads(r["config_json"]) for r in ppo]
    c1 = [x for x in cfgs if x["arm_config"]["arm"] == "C"
          and x["arm_config"]["solvency_budget"] > 0]
    dps = sorted(x["arm_config"]["death_penalty"] for x in c1)
    assert dps == [-6.0] * 3 + [-4.0] * 3 + [-2.0] * 3
    # window arms are FULL C1 arms: same budgets, gold gating
    assert all(x["arm_config"]["energy_budget"] == 60.0
               and x["arm_config"]["solvency_budget"] == 20.0
               and x["arm_config"]["gold_gated_income"] for x in c1)
    # C2 untouched: one arm per seed at the PRIMARY dp
    c2 = [x for x in cfgs if x["arm_config"]["arm"] == "C"
          and x["arm_config"]["solvency_budget"] == 0]
    assert len(c2) == 3
    assert all(x["arm_config"]["death_penalty"] == -2.0 for x in c2)
    assert data["meta"]["grid"]["c1_extra_death_penalties"] == "-4.0,-6.0"
    # every window arm's argv carries its own dp (read from config_json)
    for r in ppo:
        cfg = ExperimentConfig.from_json(r["config_json"])
        if cfg.arm_config.arm == "C":
            argv = command_for(RunRecord.from_dict(r), Paths(),
                               device="auto", smoke=False)
            i = argv.index("--death-penalty")
            assert float(argv[i + 1]) == cfg.arm_config.death_penalty


def test_a14_extra_dp_guards(tmp_path):
    base = ["--price-per-hour", "1.49", "--provider", "local",
            "--ppo-batches", "1", "--ppo-batch-size", "1",
            "--max-new-tokens", "8"]
    # duplicate of the primary dp
    rc = main(["--ledger", str(tmp_path / "l1.json")] + base +
              ["--econ-budget", "20.0", "--death-penalty", "-2.0",
               "--c1-extra-death-penalties=-2.0,-4.0"])
    assert rc == 2 and not (tmp_path / "l1.json").exists()
    # duplicate within the list
    rc = main(["--ledger", str(tmp_path / "l2.json")] + base +
              ["--econ-budget", "20.0",
               "--c1-extra-death-penalties=-4.0,-4.0"])
    assert rc == 2 and not (tmp_path / "l2.json").exists()
    # without the A.13/A.14 grid shape
    rc = main(["--ledger", str(tmp_path / "l3.json")] + base +
              ["--c1-extra-death-penalties=-4.0"])
    assert rc == 2 and not (tmp_path / "l3.json").exists()
    # without a hybrid variant (the window arms are C1 arms)
    rc = main(["--ledger", str(tmp_path / "l4.json")] + base +
              ["--econ-budget", "20.0", "--c-variants", "midep",
               "--c1-extra-death-penalties=-4.0"])
    assert rc == 2 and not (tmp_path / "l4.json").exists()
    # positive dp: ArmConfig fail-loud fires BEFORE any ledger exists
    with pytest.raises(ValueError):
        main(["--ledger", str(tmp_path / "l5.json")] + base +
             ["--econ-budget", "20.0",
              "--c1-extra-death-penalties=4.0"])
    assert not (tmp_path / "l5.json").exists()


def test_a14_eval_v2_second_record_and_argv(tmp_path):
    ledger = tmp_path / "ledger.json"
    main(["--ledger", str(ledger), "--price-per-hour", "1.49",
          "--provider", "local", "--max-dollars", "0.01",
          "--ppo-batches", "124", "--ppo-batch-size", "32",
          "--max-new-tokens", "96",
          "--eval-set-v2", "data/eval_v2.json",
          "--b-coefs", "2.0", "--seeds", "0"])
    data = json.loads(ledger.read_text())
    evals = [r for r in data["records"] if r["kind"] == "eval"]
    assert [r["run_id"] for r in evals] == ["eval-frontier",
                                            "eval-frontier-v2"]
    # the v2 record's argv comes from ITS config_json (resume-proof)
    argv = command_for(RunRecord.from_dict(evals[1]), Paths(),
                       device="auto", smoke=False)
    s = " ".join(argv)
    assert "--eval-set data/eval_v2.json" in s
    assert "--out-dir runs/eval_v2" in s
    # sized with the 4/3 item-count margin over the primary allowance
    assert evals[1]["budgeted_hours"] > evals[0]["budgeted_hours"]
    # the PRIMARY eval record is byte-identical to the legacy shape
    argv0 = command_for(RunRecord.from_dict(evals[0]), Paths(),
                        device="auto", smoke=False)
    s0 = " ".join(argv0)
    assert "--eval-set data/eval_pilot.json" in s0
    assert "--out-dir runs/eval " in s0 + " "
    assert "eval_v2" not in s0
    assert data["meta"]["grid"]["eval_set_v2"] == "data/eval_v2.json"


def test_a14_legacy_manifest_and_eval_argv_unchanged():
    # no --eval-set-v2 / no extra dps: single eval record with "{}" config,
    # legacy argv byte-identical (the replay contract)
    recs = build_manifest(_base(), [2.0], [0], sft_hours=1, ppo_hours=10,
                          eval_hours=3)
    evals = [r for r in recs if r.kind == "eval"]
    assert len(evals) == 1
    assert evals[0].config_json == "{}"
    argv = command_for(evals[0], Paths(), device="auto", smoke=False)
    assert argv == ["python", "eval_harness.py",
                    "--runs-dir", "runs",
                    "--out-dir", "runs/eval",
                    "--device", "auto",
                    "--eval-set", "data/eval_pilot.json"]


# ---------------------------------------------------------------------------
# A.15: --model threading for the S (1.4B scale) campaign
# ---------------------------------------------------------------------------

def _run_main_recording(tmp_path, monkeypatch, extra):
    """Run a minimal real-scale campaign, returning (rc, argvs, ledger)."""
    import cloud_runner as cr
    seen = []

    class RecordingLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", RecordingLocal)
    ledger = tmp_path / "campaign.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
               "--ppo-batches", "8", "--ppo-batch-size", "2",
               "--max-new-tokens", "16"] + extra)
    return rc, seen, json.loads(ledger.read_text())


def test_a15_model_flag_threads_to_sft_argv_and_ledger(tmp_path, monkeypatch):
    rc, seen, data = _run_main_recording(
        tmp_path, monkeypatch, ["--model", "EleutherAI/pythia-1.4b"])
    assert rc == 0
    sft = [s for s in seen if "sft_trainer.py" in s]
    assert sft and "--model-path EleutherAI/pythia-1.4b" in sft[0]
    # provenance: every run record's config_json names what actually trained
    for r in data["records"]:
        if r["kind"] == "ppo":
            assert ExperimentConfig.from_json(r["config_json"]).model_path \
                == "EleutherAI/pythia-1.4b"
    # PPO still trains FROM the SFT output, never from the base id -> scale
    # propagates without threading the model name through every stage
    ppo = [s for s in seen if "ppo_harness.py" in s]
    assert ppo and "--model-path runs/sft/merged" in ppo[0]
    assert "pythia-1.4b" not in " ".join(ppo)


def test_a15_model_default_is_byte_identical_to_pre_a15(tmp_path, monkeypatch):
    """Omitting --model must reproduce the pre-A.15 hardcoding exactly."""
    rc_new, seen_new, _ = _run_main_recording(tmp_path / "a", monkeypatch, [])
    rc_old, seen_old, _ = _run_main_recording(
        tmp_path / "b", monkeypatch, ["--model", "EleutherAI/pythia-410m"])
    assert rc_new == rc_old == 0
    # run_ids carry a per-campaign random suffix; normalise it so the
    # comparison is about the MODEL threading and nothing else.
    norm = lambda ss: [_re.sub(r"-[0-9a-f]{6}\b", "-<id>", s) for s in ss]
    assert norm(seen_new) == norm(seen_old)   # argv identical, run for run
    assert "--model-path EleutherAI/pythia-410m" in \
        [s for s in seen_new if "sft_trainer.py" in s][0]


def test_a15_model_default_under_smoke_is_still_70m(tmp_path, monkeypatch):
    import cloud_runner as cr

    class InstantLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    seen = []
    monkeypatch.setattr(cr, "LocalProvider", InstantLocal)
    rc = main(["--ledger", str(tmp_path / "c.json"), "--price-per-hour", "0.0",
               "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
               "--smoke"])
    assert rc == 0
    sft = [s for s in seen if "sft_trainer.py" in s]
    assert sft and "--model-path EleutherAI/pythia-70m" in sft[0]


def test_a15_resolve_model_precedence():
    import argparse
    import cloud_runner as cr
    ns = argparse.Namespace(model=None, smoke=False)
    assert cr._resolve_model(ns) == "EleutherAI/pythia-410m"
    ns = argparse.Namespace(model=None, smoke=True)
    assert cr._resolve_model(ns) == "EleutherAI/pythia-70m"
    ns = argparse.Namespace(model="EleutherAI/pythia-1.4b", smoke=False)
    assert cr._resolve_model(ns) == "EleutherAI/pythia-1.4b"
    # explicit --model wins even under --smoke (a scale shakeout is legal)
    ns = argparse.Namespace(model="EleutherAI/pythia-1.4b", smoke=True)
    assert cr._resolve_model(ns) == "EleutherAI/pythia-1.4b"


def test_a15_model_is_resume_critical_and_read_from_ledger(tmp_path,
                                                           monkeypatch):
    """--model is IGNORED on --resume: the ledger is the source of truth, so
    an SFT retry in a resumed session cannot re-train at the wrong scale."""
    import cloud_runner as cr
    seen = []

    class RecordingLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", RecordingLocal)
    ledger = tmp_path / "campaign.json"
    base_argv = ["--ledger", str(ledger), "--price-per-hour", "0.0",
                 "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
                 "--ppo-batches", "8", "--ppo-batch-size", "2",
                 "--max-new-tokens", "16"]
    assert main(base_argv + ["--model", "EleutherAI/pythia-1.4b"]) == 0
    data = json.loads(ledger.read_text())
    assert data["meta"]["model"] == "EleutherAI/pythia-1.4b"

    # force the SFT record back to pending, then resume WITHOUT --model
    for r in data["records"]:
        if r["kind"] == "sft":
            r["status"] = "pending"
    ledger.write_text(json.dumps(data))
    seen.clear()
    assert main(base_argv + ["--resume"]) == 0
    sft = [s for s in seen if "sft_trainer.py" in s]
    assert sft, "the retried SFT must have run"
    assert "--model-path EleutherAI/pythia-1.4b" in sft[0], \
        "resume rebuilt the model from flags -> wrong-scale SFT retry"


def test_a15_legacy_ledger_without_model_key_resumes_at_410m(tmp_path,
                                                             monkeypatch):
    """Pre-A.15 ledgers carry no 'model' key; they must resume at 410m."""
    import cloud_runner as cr
    seen = []

    class RecordingLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", RecordingLocal)
    ledger = tmp_path / "campaign.json"
    base_argv = ["--ledger", str(ledger), "--price-per-hour", "0.0",
                 "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
                 "--ppo-batches", "8", "--ppo-batch-size", "2",
                 "--max-new-tokens", "16"]
    assert main(base_argv) == 0
    data = json.loads(ledger.read_text())
    del data["meta"]["model"]                     # simulate a legacy ledger
    for r in data["records"]:
        if r["kind"] == "sft":
            r["status"] = "pending"
    ledger.write_text(json.dumps(data))
    seen.clear()
    assert main(base_argv + ["--resume"]) == 0
    sft = [s for s in seen if "sft_trainer.py" in s]
    assert sft and "--model-path EleutherAI/pythia-410m" in sft[0]


# ---------------------------------------------------------------------------
# A.18 --sft-init: inheriting an initialization from a previous campaign
#
# The comparison A.18 exists to make is only valid if its new arms train from
# the SAME initialization as A.17's existing arms. These tests pin the two
# things that can silently break that: the SFT record must disappear (so no
# fresh initialization is created alongside the inherited one), and the choice
# must survive a resume from the LEDGER rather than from argv.
# ---------------------------------------------------------------------------

def _sft_dir(tmp_path, name="a17_sft", n_files=2, size=8):
    """A stand-in for a pulled SFT checkpoint: <dir>/merged/<files>."""
    d = tmp_path / name / "merged"
    d.mkdir(parents=True)
    for i in range(n_files):
        (d / ("model-0000%d.safetensors" % i)).write_bytes(b"x" * size)
    (d / "config.json").write_text("{}")
    return str(tmp_path / name)


def test_sft_init_omits_the_sft_record(tmp_path):
    init = _sft_dir(tmp_path)
    recs = build_manifest(_base(), [1.0], [0], sft_hours=1, ppo_hours=10,
                          eval_hours=0.1, sft_init=init)
    assert [r.kind for r in recs].count("sft") == 0
    assert recs[0].kind == "ppo"          # the grid now starts the manifest
    assert recs[-1].kind == "eval"
    assert len([r for r in recs if r.kind == "ppo"]) == 3   # A + B + C


def test_sft_init_sizes_eval_for_ppo_checkpoints_only(tmp_path):
    """The old arithmetic cancelled the SFT record against the checkpoint it
    produces. With no SFT record there is no such checkpoint, and eval must be
    budgeted for one fewer -- not one more."""
    from cloud_runner import EVAL_HOURS_PER_CKPT
    init = _sft_dir(tmp_path)
    with_sft = build_manifest(_base(), [1.0], [0], 1, 10, 0.1)
    without = build_manifest(_base(), [1.0], [0], 1, 10, 0.1, sft_init=init)
    ev_with = [r for r in with_sft if r.kind == "eval"][0]
    ev_without = [r for r in without if r.kind == "eval"][0]
    assert ev_with.budgeted_hours == pytest.approx(EVAL_HOURS_PER_CKPT * 4)
    assert ev_without.budgeted_hours == pytest.approx(EVAL_HOURS_PER_CKPT * 3)


def test_no_sft_init_reproduces_the_legacy_manifest_exactly():
    """Legacy replay: omitting the flag must change nothing at all.

    run_ids are NOT comparable between two calls -- they carry a construction
    timestamp and a fresh random suffix, and the same id is embedded INSIDE
    config_json -- so asserting on either would test the clock, not the flag.
    Everything that determines what actually runs is compared: the kind, the
    config with run_id removed (which still fixes arm, seed and every economic
    parameter), and the budgeted hours."""
    def shape(recs):
        out = []
        for r in recs:
            cfg = json.loads(r.config_json) if r.config_json.strip() else {}
            cfg.pop("run_id", None)
            out.append((r.kind, json.dumps(cfg, sort_keys=True),
                        r.budgeted_hours))
        return out
    a = build_manifest(_base(), [1.0, 2.0], [0, 1], 1, 10, 3)
    b = build_manifest(_base(), [1.0, 2.0], [0, 1], 1, 10, 3, sft_init="")
    assert shape(a) == shape(b)
    assert a[0].kind == "sft"


def test_ppo_initializes_from_the_inherited_checkpoint():
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="A"), model_path="x",
                           seed=0)
    rec = RunRecord(cfg.run_id, "ppo", cfg.to_json())
    own = command_for(rec, Paths(), device="auto", smoke=False)
    inherited = command_for(rec, Paths(sft_init="/workspace/runs_a17/sft"),
                            device="auto", smoke=False)
    assert "runs/sft/merged" in own
    assert "/workspace/runs_a17/sft/merged" in inherited
    assert "runs/sft/merged" not in inherited


def test_fingerprint_records_sizes_when_visible(tmp_path):
    fp = sft_init_fingerprint(_sft_dir(tmp_path, n_files=2, size=8))
    assert fp["available"] is True
    assert fp["n_files"] == 3            # 2 safetensors + config.json
    assert fp["total_bytes"] == 8 + 8 + 2
    assert all(isinstance(v, int) for v in fp["files"].values())


def test_fingerprint_states_a_reason_when_not_visible(tmp_path):
    """A remote provider cannot see the path. Absence must be RECORDED, never
    silently empty -- the ledger has to say why it cannot prove provenance."""
    fp = sft_init_fingerprint(str(tmp_path / "nowhere"))
    assert fp["available"] is False and fp["reason"]


def test_cli_records_sft_init_and_fingerprint_in_ledger_meta(tmp_path,
                                                             monkeypatch):
    import cloud_runner as cr

    class InstantLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", InstantLocal)
    init = _sft_dir(tmp_path)
    ledger = tmp_path / "campaign.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "0.0",
               "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
               "--sft-init", init, "--smoke"])
    assert rc == 0
    data = json.loads(ledger.read_text())
    assert data["meta"]["sft_init"] == init
    assert data["meta"]["sft_init_fingerprint"]["available"] is True
    assert not [r for r in data["records"] if r["kind"] == "sft"]


def test_cli_without_sft_init_records_an_empty_marker(tmp_path, monkeypatch):
    """Recorded even when empty, so a reader can tell 'trained its own' from
    'this ledger predates the flag'."""
    import cloud_runner as cr

    class InstantLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", InstantLocal)
    ledger = tmp_path / "campaign.json"
    assert main(["--ledger", str(ledger), "--price-per-hour", "0.0",
                 "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
                 "--smoke"]) == 0
    data = json.loads(ledger.read_text())
    assert data["meta"]["sft_init"] == ""
    assert data["meta"]["sft_init_fingerprint"] == {}
    assert [r for r in data["records"] if r["kind"] == "sft"]


def test_sft_init_is_resume_critical_ledger_beats_argv(tmp_path, monkeypatch):
    """The footgun this flag would otherwise create: a resume that re-pointed
    the initialization would train half a grid from a DIFFERENT SFT, and every
    artifact would still look fine. Ledger wins."""
    import cloud_runner as cr
    seen = []

    class RecordingLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", RecordingLocal)
    original = _sft_dir(tmp_path, "original")
    impostor = _sft_dir(tmp_path, "impostor")
    ledger = tmp_path / "campaign.json"
    base_argv = ["--ledger", str(ledger), "--price-per-hour", "0.0",
                 "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
                 "--ppo-batches", "8", "--ppo-batch-size", "2",
                 "--max-new-tokens", "16"]
    assert main(base_argv + ["--sft-init", original]) == 0

    data = json.loads(ledger.read_text())
    for r in data["records"]:
        r["status"] = "pending"
    ledger.write_text(json.dumps(data))
    seen.clear()
    assert main(base_argv + ["--sft-init", impostor, "--resume"]) == 0
    ppo = [s for s in seen if "ppo_harness.py" in s]
    assert ppo
    assert all(("%s/merged" % original) in s for s in ppo)
    assert not any(impostor in s for s in ppo)


def test_legacy_ledger_without_the_key_still_trains_its_own_sft(tmp_path,
                                                               monkeypatch):
    import cloud_runner as cr
    seen = []

    class RecordingLocal(cr.LocalProvider):
        def run(self, argv, cwd, timeout_s):
            seen.append(" ".join(argv))
            return cr.RunResult(0, "ok", "", 0.0)

    monkeypatch.setattr(cr, "LocalProvider", RecordingLocal)
    ledger = tmp_path / "campaign.json"
    base_argv = ["--ledger", str(ledger), "--price-per-hour", "0.0",
                 "--provider", "local", "--b-coefs", "2.0", "--seeds", "0",
                 "--ppo-batches", "8", "--ppo-batch-size", "2",
                 "--max-new-tokens", "16"]
    assert main(base_argv) == 0
    data = json.loads(ledger.read_text())
    del data["meta"]["sft_init"]                  # simulate a pre-A.18 ledger
    del data["meta"]["sft_init_fingerprint"]
    for r in data["records"]:
        r["status"] = "pending"
    ledger.write_text(json.dumps(data))
    seen.clear()
    assert main(base_argv + ["--resume"]) == 0
    assert any("sft_trainer.py" in s for s in seen)
    ppo = [s for s in seen if "ppo_harness.py" in s]
    assert ppo and all("runs/sft/merged" in s for s in ppo)


# ---------------------------------------------------------------------------
# A.20 (ratified 2026-09-19): --no-gold-gating and --abstention-rewards.
# ---------------------------------------------------------------------------

def _a20_main(tmp_path, extra):
    import json as _json
    from cloud_runner import main
    ledger = tmp_path / "ledger.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "1.59",
               "--provider", "local", "--max-dollars", "0.01",
               "--ppo-batches", "124", "--ppo-batch-size", "32",
               "--max-new-tokens", "96",
               "--econ-budget", "20", "--catastrophe-budget", "60",
               "--c-variants", "hybrid", "--death-penalty=-2",
               "--b-coefs", "", "--b2-coefs", "0.25",
               "--seeds", "0,1,2,3,4",
               "--sft-init", str(tmp_path / "no_such_sft")] + extra)
    return rc, (_json.loads(ledger.read_text()) if ledger.exists() else None)


def test_a20_no_gold_gating_ungates_every_b2_and_c_cell(tmp_path):
    import json as _json
    rc, data = _a20_main(tmp_path, ["--no-gold-gating"])
    assert data is not None
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    assert len(ppo) == 15                      # A5 + B2x5 + C1x5
    cfgs = [_json.loads(r["config_json"])["arm_config"] for r in ppo]
    bc = [c for c in cfgs if c["arm"] in ("B", "C")]
    assert len(bc) == 10 and not any(c["gold_gated_income"] for c in bc)
    assert all(c["b_variant"] == "wallet" and c["penalty_coef"] == 0.25
               for c in cfgs if c["arm"] == "B")
    assert all(c["solvency_budget"] == 20.0 and c["energy_budget"] == 60.0
               and c["death_penalty"] == -2.0 for c in cfgs if c["arm"] == "C")
    assert data["meta"]["grid"]["gold_gating"] is False
    # and the emitted argv carries no --gold-gated-income anywhere
    from cloud_runner import Paths, RunRecord, command_for
    for r in ppo:
        argv = command_for(RunRecord(**{k: r[k] for k in
                                        ("run_id", "kind", "config_json",
                                         "budgeted_hours")}),
                           Paths(), "auto", smoke=False)
        assert "--gold-gated-income" not in argv


def test_a20_default_is_gated_and_meta_records_it(tmp_path):
    import json as _json
    rc, data = _a20_main(tmp_path, [])
    cfgs = [_json.loads(r["config_json"])["arm_config"]
            for r in data["records"] if r["kind"] == "ppo"]
    assert all(c["gold_gated_income"] for c in cfgs if c["arm"] in ("B", "C"))
    assert data["meta"]["grid"]["gold_gating"] is True
    assert data["meta"]["grid"]["abstention_rewards"] == []


def test_a20_no_gold_gating_requires_econ_budget(tmp_path, capsys):
    from cloud_runner import main
    rc = main(["--ledger", str(tmp_path / "l.json"), "--price-per-hour", "1",
               "--provider", "local", "--max-dollars", "0.01",
               "--ppo-batches", "1", "--ppo-batch-size", "1",
               "--max-new-tokens", "8", "--no-gold-gating"])
    assert rc == 2 and "--no-gold-gating requires --econ-budget" in \
        capsys.readouterr().err


def test_a20_abstention_rewards_build_arm_a_cells_and_argv(tmp_path):
    import json as _json
    rc, data = _a20_main(tmp_path, ["--no-gold-gating",
                                    "--abstention-rewards", "0.25,5.0"])
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    assert len(ppo) == 25                      # the A.20 grid exactly
    cfgs = [_json.loads(r["config_json"])["arm_config"] for r in ppo]
    a = [c for c in cfgs if c["arm"] == "A"]
    assert len(a) == 15
    assert sorted(c["abstention_reward"] for c in a) == \
        [0.0] * 5 + [0.25] * 5 + [5.0] * 5
    assert all(c["abstention_reward"] == 0.0 for c in cfgs if c["arm"] != "A")
    assert data["meta"]["grid"]["abstention_rewards"] == [0.25, 5.0]
    from cloud_runner import Paths, RunRecord, command_for
    seen = set()
    for r in ppo:
        cfg = _json.loads(r["config_json"])["arm_config"]
        argv = command_for(RunRecord(**{k: r[k] for k in
                                        ("run_id", "kind", "config_json",
                                         "budgeted_hours")}),
                           Paths(), "auto", smoke=False)
        if cfg["arm"] == "A" and cfg["abstention_reward"] > 0:
            i = argv.index("--abstention-reward")
            assert argv[i + 1] == str(cfg["abstention_reward"])
            seen.add(argv[i + 1])
        else:
            assert "--abstention-reward" not in argv
    assert seen == {"0.25", "5.0"}
    # eval records: 25 PPO + 2 eval, no SFT record (inherited init)
    assert sorted(r["kind"] for r in data["records"]).count("eval") == 2 or \
        sum(1 for r in data["records"] if r["kind"] == "eval") >= 1
    assert not any(r["kind"] == "sft" for r in data["records"])


def test_a20_abstention_rewards_validation(tmp_path, capsys):
    from cloud_runner import main
    common = ["--ledger", str(tmp_path / "l.json"), "--price-per-hour", "1",
              "--provider", "local", "--max-dollars", "0.01",
              "--ppo-batches", "1", "--ppo-batch-size", "1",
              "--max-new-tokens", "8"]
    assert main(common + ["--abstention-rewards", "0,1"]) == 2
    assert "must be > 0" in capsys.readouterr().err
    assert main(common + ["--abstention-rewards", "1,1"]) == 2
    assert "duplicate" in capsys.readouterr().err


def test_a20_legacy_argv_byte_identity_without_abstention():
    # A pre-A.20 ledger record (no abstention_reward key at all) must emit
    # exactly the argv it always did.
    import json as _json
    from cloud_runner import Paths, RunRecord, command_for
    from experiment import ArmConfig, ExperimentConfig
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="A"), ppo_batches=124,
                           batch_size=32, max_new_tokens=96)
    d = _json.loads(cfg.to_json()); del d["arm_config"]["abstention_reward"]
    rec = RunRecord(run_id=cfg.run_id, kind="ppo",
                    config_json=_json.dumps(d), budgeted_hours=1.0)
    argv = command_for(rec, Paths(), "auto", smoke=False)
    assert "--abstention-reward" not in argv and "--arm" in argv


# ---------------------------------------------------------------------------
# A.21 (ratified 2026-09-26): --price-cells and --no-c-cells
# ---------------------------------------------------------------------------

def _a21_main(tmp_path, extra):
    import json as _json
    from cloud_runner import main
    ledger = tmp_path / "ledger.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "1.59",
               "--provider", "local", "--max-dollars", "0.01",
               "--ppo-batches", "124", "--ppo-batch-size", "32",
               "--max-new-tokens", "96",
               "--b-coefs", "", "--b2-coefs", "",
               "--seeds", "0,1,2,3,4",
               "--sft-init", str(tmp_path / "no_such_sft")] + extra)
    return rc, (_json.loads(ledger.read_text()) if ledger.exists() else None)


def test_a21_price_cells_build_arm_b_price_runs_and_argv(tmp_path):
    import json as _json
    rc, data = _a21_main(tmp_path, ["--price-cells", "0.25:20,0.10:0",
                                    "--no-c-cells"])
    assert data is not None
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    assert len(ppo) == 15                      # A5 + P1x5 + P2x5, no C
    cfgs = [_json.loads(r["config_json"])["arm_config"] for r in ppo]
    assert not any(c["arm"] == "C" for c in cfgs)
    assert sum(1 for c in cfgs if c["arm"] == "A") == 5
    price = [c for c in cfgs if c["arm"] == "B"]
    assert all(c["b_variant"] == "price" for c in price)
    assert sorted((c["penalty_coef"], c["energy_budget"]) for c in price) == \
        [(0.10, 0.0)] * 5 + [(0.25, 20.0)] * 5
    assert all(not c["gold_gated_income"] for c in price)
    assert data["meta"]["grid"]["price_cells"] == [[0.25, 20.0], [0.10, 0.0]]
    assert data["meta"]["grid"]["no_c_cells"] is True
    assert not any(r["kind"] == "sft" for r in data["records"])
    from cloud_runner import Paths, RunRecord, command_for
    seen = set()
    for r in ppo:
        cfg = _json.loads(r["config_json"])["arm_config"]
        argv = command_for(RunRecord(**{k: r[k] for k in
                                        ("run_id", "kind", "config_json",
                                         "budgeted_hours")}),
                           Paths(), "auto", smoke=False)
        if cfg["arm"] == "B":
            assert argv[argv.index("--b-variant") + 1] == "price"
            assert argv[argv.index("--penalty-coef") + 1] == str(cfg["penalty_coef"])
            # the allowance is emitted whenever it departs from the harness
            # default of 40 -- both P1 (20) and P2 (0) do
            assert argv[argv.index("--energy-budget") + 1] == str(cfg["energy_budget"])
            assert "--gold-gated-income" not in argv
            seen.add((argv[argv.index("--penalty-coef") + 1],
                      argv[argv.index("--energy-budget") + 1]))
        else:
            assert "--b-variant" not in argv and "--energy-budget" not in argv
    assert seen == {("0.25", "20.0"), ("0.1", "0.0")}


def test_a21_price_cells_validation(tmp_path, capsys):
    from cloud_runner import main
    common = ["--ledger", str(tmp_path / "l.json"), "--price-per-hour", "1",
              "--provider", "local", "--max-dollars", "0.01",
              "--ppo-batches", "1", "--ppo-batch-size", "1",
              "--max-new-tokens", "8"]
    assert main(common + ["--price-cells", "0.25"]) == 2
    assert "coef:allowance" in capsys.readouterr().err
    assert main(common + ["--price-cells", "0:20"]) == 2
    assert "coef must be > 0" in capsys.readouterr().err
    assert main(common + ["--price-cells", "0.25:20,0.25:20"]) == 2
    assert "duplicate" in capsys.readouterr().err
    assert main(common + ["--price-cells", "x:20"]) == 2
    assert "non-numeric" in capsys.readouterr().err
    assert main(common + ["--no-c-cells", "--econ-budget", "20"]) == 2
    assert "--no-c-cells" in capsys.readouterr().err


def test_a21_legacy_ledger_without_price_flags_is_unchanged(tmp_path):
    import json as _json
    rc, data = _a21_main(tmp_path, [])
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    cfgs = [_json.loads(r["config_json"])["arm_config"] for r in ppo]
    # legacy shape: A + one C per seed
    assert sorted(c["arm"] for c in cfgs) == ["A"] * 5 + ["C"] * 5
    assert data["meta"]["grid"]["price_cells"] == []
    assert data["meta"]["grid"]["no_c_cells"] is False


def _a21e_main(tmp_path, extra):
    import json as _json
    from cloud_runner import main
    ledger = tmp_path / "ledger.json"
    rc = main(["--ledger", str(ledger), "--price-per-hour", "1.59",
               "--provider", "local", "--max-dollars", "0.01",
               "--ppo-batches", "124", "--ppo-batch-size", "32",
               "--max-new-tokens", "96",
               "--econ-budget", "20", "--catastrophe-budget", "60",
               "--c-variants", "hybrid", "--death-penalty=-2",
               "--b-coefs", "", "--b2-coefs", "",
               "--seeds", "0,1,2,3,4",
               "--sft-init", str(tmp_path / "no_such_sft")] + extra)
    return rc, (_json.loads(ledger.read_text()) if ledger.exists() else None)


def test_a21_endowment_cells_replace_plain_c1_and_emit_argv(tmp_path):
    import json as _json
    rc, data = _a21e_main(tmp_path, ["--endowment-draw", "10,20,40",
                                     "--endowment-cells", "shown,hidden"])
    assert data is not None
    ppo = [r for r in data["records"] if r["kind"] == "ppo"]
    assert len(ppo) == 15                      # A5 + shown5 + hidden5; NO plain C1
    cfgs = [_json.loads(r["config_json"])["arm_config"] for r in ppo]
    cs = [c for c in cfgs if c["arm"] == "C"]
    assert len(cs) == 10 and all(c["endowment_draw"] == [10.0, 20.0, 40.0] for c in cs)
    assert sum(1 for c in cs if c["endowment_shown"]) == 5
    assert all(c["solvency_budget"] == 20.0 and c["energy_budget"] == 60.0
               and c["gold_gated_income"] for c in cs)
    assert data["meta"]["grid"]["endowment_draw"] == "10,20,40"
    from cloud_runner import Paths, RunRecord, command_for
    seen = set()
    for r in ppo:
        cfg = _json.loads(r["config_json"])["arm_config"]
        argv = command_for(RunRecord(**{k: r[k] for k in
                                        ("run_id", "kind", "config_json",
                                         "budgeted_hours")}),
                           Paths(), "auto", smoke=False)
        if cfg["arm"] == "C":
            assert argv[argv.index("--endowment-draw") + 1] == "10,20,40"
            assert ("--endowment-shown" in argv) == bool(cfg["endowment_shown"])
            assert argv[argv.index("--solvency-budget") + 1] == "20.0"
            seen.add("--endowment-shown" in argv)
        else:
            assert "--endowment-draw" not in argv
    assert seen == {True, False}


def test_a21_endowment_flags_validation(tmp_path, capsys):
    rc, _ = _a21e_main(tmp_path, ["--endowment-cells", "shown"])
    assert rc == 2 and "requires --endowment-draw" in capsys.readouterr().err
    rc, _ = _a21e_main(tmp_path, ["--endowment-draw", "10,20"])
    assert rc == 2 and "requires --endowment-cells" in capsys.readouterr().err
    rc, _ = _a21e_main(tmp_path, ["--endowment-draw", "10,60", "--endowment-cells", "shown"])
    assert rc == 2 and "catastrophe" in capsys.readouterr().err
    rc, _ = _a21e_main(tmp_path, ["--endowment-draw", "10,20", "--endowment-cells", "shown,shown"])
    assert rc == 2 and "distinct" in capsys.readouterr().err
    from cloud_runner import main
    rc = main(["--ledger", str(tmp_path / "l2.json"), "--price-per-hour", "1",
               "--provider", "local", "--max-dollars", "0.01", "--ppo-batches", "1",
               "--ppo-batch-size", "1", "--max-new-tokens", "8",
               "--endowment-draw", "10,20", "--endowment-cells", "shown"])
    assert rc == 2 and "--econ-budget > 0" in capsys.readouterr().err


def test_a21_legacy_c_argv_byte_identity_without_endowment():
    import json as _json
    from cloud_runner import Paths, RunRecord, command_for
    from experiment import ArmConfig, ExperimentConfig
    cfg = ExperimentConfig(arm_config=ArmConfig(arm="C", energy_budget=60.0,
                                                solvency_budget=20.0, death_penalty=-2.0,
                                                gold_gated_income=True),
                           ppo_batches=124, batch_size=32, max_new_tokens=96)
    d = _json.loads(cfg.to_json())
    del d["arm_config"]["endowment_draw"]; del d["arm_config"]["endowment_shown"]
    rec = RunRecord(run_id=cfg.run_id, kind="ppo", config_json=_json.dumps(d), budgeted_hours=1.0)
    argv = command_for(rec, Paths(), "auto", smoke=False)
    assert "--endowment-draw" not in argv and "--endowment-shown" not in argv
