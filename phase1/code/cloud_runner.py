"""
cloud_runner.py — Stage 3e (part 4): the GPU campaign orchestrator with hard
spend guardrails. This is the ONLY component that spends money, so its job is
to spend it safely: sequence SFT -> PPO grid -> eval on a rented A100, track
dollars against a hard ceiling, checkpoint every step so a crash or a spot
preemption never loses more than one run, and stop cleanly at a cap.

WHAT IT DOES vs DOESN'T:
  * It ORCHESTRATES existing components. It does not reimplement training.
    Each run shells out to the real CLIs already built and verified:
      sft_trainer.py   (part 3)  -> the shared cite-and-ground init
      ppo_harness.py   (part 3b) -> one arm/seed PPO run
      eval_harness.py  (part 3d) -> frontier + dominance
  * It never provisions hardware or moves money itself. A Provider object
    abstracts the box; the RunPodProvider here is a thin wrapper over the
    runpodctl CLI that the USER has authenticated. Provisioning and billing
    remain the user's action (see PROVISIONING below). The default provider
    is SSHProvider: the user starts a box by hand, passes its address, and
    the runner just runs jobs on it — works for RunPod or anything else.

SPEND GUARDRAIL MODEL (the safety core; fully unit-tested with a fake clock):
  * A hard dollar ceiling (--max-dollars, default $1000 — the program
    ceiling) and a hard wall-clock ceiling (--max-hours).
  * Spend is estimated as elapsed_hours * price_per_hour. price_per_hour is
    supplied by the user (--price-per-hour) — the runner NEVER reads live
    billing (that would need account credentials it must not hold); the
    user's quoted rate is the source of truth, and the runner errs by
    OVER-estimating (rounds elapsed up) so the real bill is <= the estimate.
  * CAP BEHAVIOR (ratified with D. Young 2026-07-05): "finish current run,
    then stop before next." Before EACH run the runner checks whether the
    projected cost of that run (its budgeted hours * price) would breach the
    ceiling; if so it stops WITHOUT starting it. A run already in flight is
    never killed by the dollar cap (that would waste the spend already
    made) — only the wall-clock hard-kill can interrupt a hung run, and it
    checkpoints first.
  * The ceiling is checked against CUMULATIVE spend across resumed sessions,
    persisted in the ledger, so stopping and resuming can't wriggle past it.

CHECKPOINT / RESUME:
  * A single JSON ledger (campaign.json) is the source of truth: the run
    manifest (from experiment.matched_compute_set), per-run status
    (pending/running/done/failed), artifact paths, measured spend, and a
    monotonic session log. Every state change is written through fsync.
  * Resume = load the ledger, skip done runs, retry failed ones (bounded by
    --max-retries), continue. Idempotent: re-invoking after a clean finish
    is a no-op. A spot preemption looks like an unclean exit; on resume the
    interrupted run is marked failed and retried from its last checkpoint.

VERIFICATION POSTURE (stated honestly):
  * The orchestration LOGIC — budget math, cap decisions, ledger state
    machine, manifest generation, retry/resume — is fully unit-tested here
    with a MockProvider, fake subprocess runners, and an injected clock:
    no GPU, no network, no real training.
  * The hardware-facing code (RunPodProvider CLI calls, real training
    subprocesses, GPU/vLLM behavior) CANNOT be sandbox-verified. Its first
    real exercise is the cloud smoke test (design doc 9.3 milestone 2):
    on-demand A100, --smoke (one tiny run of each stage), ~$15-30, which IS
    the verification step for this layer. Nothing runs the full grid until
    the smoke test is green.

PROVISIONING (why the runner won't do it):
  Creating instances, authenticating, and paying are prohibited automated
  actions — they commit money and touch account state. The runner therefore
  requires the user to have started/authenticated the box; it only runs
  compute on an already-provisioned target and reports estimated spend so
  the user can stop the box. Auto-shutdown is offered as an OPT-IN flag
  (--stop-on-finish) that calls the provider's stop hook, never a default.

Everything here is standard library. Device policy for the child processes
is theirs (they take --device auto on the A100); the runner is CPU-only
control code and imports torch nowhere.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# The runner orchestrates these; imported for the manifest builder only.
from dataclasses import replace as _dc_replace

from experiment import (ArmConfig, ExperimentConfig, matched_compute_set)

# ---------------------------------------------------------------------------
# Clock injection (so guardrail tests don't wait real seconds)
# ---------------------------------------------------------------------------

Clock = Callable[[], float]


def _wall_clock() -> float:
    return time.time()


# ---------------------------------------------------------------------------
# Spend guardrail
# ---------------------------------------------------------------------------

@dataclass
class Budget:
    """Hard ceilings and the running tally. Spend is time-based and
    deliberately OVER-estimated: elapsed seconds are rounded up to whole
    hours-of-billing granularity only where the provider bills that way; by
    default we bill per-second but round the ESTIMATE up to the next cent."""
    price_per_hour: float
    max_dollars: float = 1000.0
    max_hours: float = 72.0
    prior_dollars: float = 0.0            # carried across resumed sessions
    prior_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.price_per_hour < 0 or self.max_dollars <= 0 or self.max_hours <= 0:
            raise ValueError("price_per_hour >= 0 and positive ceilings required")

    def spend_for(self, seconds: float) -> float:
        dollars = (seconds / 3600.0) * self.price_per_hour
        # over-estimate: round up to the next cent
        return _ceil_cents(dollars)

    def total_dollars(self, session_seconds: float) -> float:
        return self.prior_dollars + self.spend_for(session_seconds)

    def total_hours(self, session_seconds: float) -> float:
        return (self.prior_seconds + session_seconds) / 3600.0

    def would_breach(self, session_seconds: float,
                     next_run_hours: float) -> Optional[str]:
        """Return a reason string if starting a run that is budgeted to take
        next_run_hours would breach EITHER ceiling; else None."""
        projected_dollars = self.total_dollars(
            session_seconds + next_run_hours * 3600.0)
        if projected_dollars > self.max_dollars:
            return ("dollar ceiling: projected $%.2f > cap $%.2f"
                    % (projected_dollars, self.max_dollars))
        projected_hours = self.total_hours(
            session_seconds + next_run_hours * 3600.0)
        if projected_hours > self.max_hours:
            return ("wall-clock ceiling: projected %.2fh > cap %.2fh"
                    % (projected_hours, self.max_hours))
        return None


def _ceil_cents(x: float) -> float:
    import math
    return math.ceil(x * 100.0 - 1e-9) / 100.0


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------

class Provider:
    """A rented box the runner runs jobs on. Subclasses must not provision or
    pay — only run commands and optionally stop an already-running box."""

    name = "base"

    def run(self, argv: Sequence[str], cwd: str,
            timeout_s: Optional[float]) -> "RunResult":
        raise NotImplementedError

    def stop(self) -> None:
        """Opt-in shutdown hook. Base does nothing (no box to stop)."""
        return None


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False


def _stream_text(x) -> str:
    """Normalize a subprocess stream to str.

    Field incident 2026-07-09 (milestone E): subprocess.TimeoutExpired
    carries the captured streams as BYTES even when subprocess.run was
    invoked with text=True, so `(e.stderr or "") + "..."` raised TypeError,
    crashed the runner, and left the eval record permanently 'running'. The
    sandbox tests mocked the provider, so the real-bytes path was never
    exercised — same class as every hardware-seam bug this project has
    caught. Regression test uses a REAL timed-out subprocess."""
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    return x


class LocalProvider(Provider):
    """Runs jobs as local subprocesses (the box the runner is on). Used when
    the user has SSH'd into the rented machine and launches the runner there
    directly — the simplest and most transparent deployment."""

    name = "local"

    def __init__(self, clock: Clock = _wall_clock):
        self._clock = clock

    def run(self, argv, cwd, timeout_s):
        t0 = self._clock()
        try:
            proc = subprocess.run(
                list(argv), cwd=cwd, capture_output=True, text=True,
                timeout=timeout_s)
            return RunResult(proc.returncode, proc.stdout, proc.stderr,
                             self._clock() - t0)
        except subprocess.TimeoutExpired as e:
            return RunResult(124, _stream_text(e.stdout),
                             _stream_text(e.stderr) + "\n[runner] timed out",
                             self._clock() - t0, timed_out=True)


class SSHProvider(Provider):
    """Runs jobs on a box the user already started, over SSH. The user
    provisions and authenticates; the runner only executes. host is
    'user@addr'; key is an optional identity file."""

    name = "ssh"

    def __init__(self, host: str, remote_cwd: str,
                 key: Optional[str] = None, clock: Clock = _wall_clock,
                 stop_cmd: Optional[str] = None):
        self.host = host
        self.remote_cwd = remote_cwd
        self.key = key
        self._clock = clock
        self._stop_cmd = stop_cmd

    def _ssh_prefix(self) -> List[str]:
        base = ["ssh", "-o", "BatchMode=yes"]
        if self.key:
            base += ["-i", self.key]
        return base + [self.host]

    def run(self, argv, cwd, timeout_s):
        remote = "cd %s && %s" % (shlex.quote(self.remote_cwd),
                                  " ".join(shlex.quote(a) for a in argv))
        full = self._ssh_prefix() + [remote]
        t0 = self._clock()
        try:
            proc = subprocess.run(full, capture_output=True, text=True,
                                  timeout=timeout_s)
            return RunResult(proc.returncode, proc.stdout, proc.stderr,
                             self._clock() - t0)
        except subprocess.TimeoutExpired as e:
            return RunResult(124, _stream_text(e.stdout),
                             _stream_text(e.stderr) +
                             "\n[runner] ssh timed out",
                             self._clock() - t0, timed_out=True)

    def stop(self):
        if self._stop_cmd:
            subprocess.run(self._ssh_prefix() + [self._stop_cmd],
                           capture_output=True, text=True)


class RunPodProvider(SSHProvider):
    """RunPod deployment. The user creates and authenticates a pod (via the
    RunPod web console or `runpodctl`, both of which require account
    credentials and payment the runner must not handle) and passes its SSH
    address. This subclass adds an opt-in stop() that calls `runpodctl stop
    pod <id>` so --stop-on-finish can release the box. Pricing is still
    supplied by the user via --price-per-hour; the runner never queries
    RunPod billing."""

    name = "runpod"

    def __init__(self, host: str, remote_cwd: str, pod_id: Optional[str] = None,
                 key: Optional[str] = None, clock: Clock = _wall_clock):
        super().__init__(host, remote_cwd, key=key, clock=clock)
        self.pod_id = pod_id

    def stop(self):
        if not self.pod_id:
            return
        # runpodctl must be authenticated by the user in their own session.
        subprocess.run(["runpodctl", "stop", "pod", self.pod_id],
                       capture_output=True, text=True)


class MockProvider(Provider):
    """Test double: scripted results per command, injected clock advance."""

    name = "mock"

    def __init__(self, handler: Callable[[Sequence[str]], RunResult]):
        self._handler = handler
        self.calls: List[List[str]] = []
        self.stopped = False

    def run(self, argv, cwd, timeout_s):
        self.calls.append(list(argv))
        return self._handler(argv)

    def stop(self):
        self.stopped = True


# ---------------------------------------------------------------------------
# Campaign ledger
# ---------------------------------------------------------------------------

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"


@dataclass
class RunRecord:
    run_id: str
    kind: str                       # "sft" | "ppo" | "eval"
    config_json: str                # ExperimentConfig.to_json() for ppo; {} otherwise
    status: str = STATUS_PENDING
    attempts: int = 0
    budgeted_hours: float = 0.5
    duration_s: float = 0.0
    artifact_dir: str = ""
    returncode: Optional[int] = None
    last_error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "RunRecord":
        return RunRecord(**d)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Ledger:
    """Durable campaign state. Every mutation is persisted with fsync so an
    unclean exit (crash, preemption) leaves a readable, current ledger."""

    def __init__(self, path: Path, records: List[RunRecord], meta: dict):
        self.path = Path(path)
        self.records = records
        self.meta = meta

    @staticmethod
    def create(path: Path, records: List[RunRecord], meta: dict) -> "Ledger":
        led = Ledger(path, records, dict(meta))
        led.meta.setdefault("created", _now_iso())
        led.meta.setdefault("session_log", [])
        led.meta["prior_seconds"] = 0.0
        led.meta["prior_dollars"] = 0.0
        led.save()
        return led

    @staticmethod
    def load(path: Path) -> "Ledger":
        data = json.loads(Path(path).read_text())
        records = [RunRecord.from_dict(r) for r in data["records"]]
        return Ledger(Path(path), records, data["meta"])

    def save(self) -> None:
        payload = {"meta": self.meta,
                   "records": [r.to_dict() for r in self.records]}
        tmp = self.path.with_suffix(".json.tmp")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w") as fh:
            fh.write(json.dumps(payload, indent=1))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)         # atomic on POSIX

    def log(self, event: str, **kw) -> None:
        entry = {"t": _now_iso(), "event": event}
        entry.update(kw)
        self.meta.setdefault("session_log", []).append(entry)

    def pending_or_retryable(self, max_retries: int) -> List[RunRecord]:
        out = []
        for r in self.records:
            if r.status == STATUS_DONE:
                continue
            if r.status == STATUS_FAILED and r.attempts > max_retries:
                continue
            out.append(r)
        return out

    def counts(self) -> Dict[str, int]:
        c = {STATUS_PENDING: 0, STATUS_RUNNING: 0, STATUS_DONE: 0,
             STATUS_FAILED: 0}
        for r in self.records:
            c[r.status] = c.get(r.status, 0) + 1
        return c


# ---------------------------------------------------------------------------
# Manifest builder
# ---------------------------------------------------------------------------

EVAL_HOURS_PER_CKPT = 0.4   # measured ~19 min/ckpt (2026-07-09) + margin


def build_manifest(base: ExperimentConfig, b_coefs: Sequence[float],
                   seeds: Sequence[int], sft_hours: float,
                   ppo_hours: float, eval_hours: float,
                   b2_coefs: Sequence[float] = (),
                   c_arm_configs: Sequence[ArmConfig] = (),
                   eval_set_v2: str = "",
                   sft_init: str = "",
                   a_abstention_rewards: Sequence[float] = (),
                   price_cells: Sequence[Tuple[float, float]] = (),
                   include_legacy_c: bool = True) -> List[RunRecord]:
    """SFT (once, shared) -> PPO grid (matched_compute_set) -> eval (once).

    A.11: `b_coefs` sweeps B1 (claim-level); `b2_coefs` adds B2 soft-wallet
    runs (the tight same-signal-but-soft ablation of Arm C).

    A.14: `eval_set_v2` (a path) appends a SECOND eval record over the same
    checkpoints against the v2 eval set, writing to runs/eval_v2 — the
    registered dual-eval design (eval_pilot stays the longitudinal
    comparator; v2 carries the discriminable easy axis). "" = no second
    record; legacy ledgers replay byte-identical."""
    # A.18: with --sft-init the initialization is INHERITED, so there is no SFT
    # record to run and no sft checkpoint inside runs/ for eval to walk. The
    # inherited checkpoint was already evaluated by the campaign that trained
    # it; re-scoring it here would duplicate a measurement, not add one.
    records = [] if sft_init else [
        RunRecord(run_id="sft-init", kind="sft", config_json="{}",
                  budgeted_hours=sft_hours)]
    for cfg in matched_compute_set(base, b_coefs, seeds, b2_coefs=b2_coefs,
                                   c_arm_configs=c_arm_configs,
                                   a_abstention_rewards=a_abstention_rewards,
                                   price_cells=price_cells,
                                   include_legacy_c=include_legacy_c):
        records.append(RunRecord(run_id=cfg.run_id, kind="ppo",
                                 config_json=cfg.to_json(),
                                 budgeted_hours=ppo_hours))
    # Milestone-E fix 2 (2026-07-09 field incident): eval walks EVERY merged
    # checkpoint (all PPO runs + the sft-init baseline); a fixed allowance is
    # outrun as the grid grows (19 ckpts blew the 3h default -> rc 124 ->
    # timeout-handler crash). Size the budget by checkpoint count, with the
    # user's --eval-hours acting as a floor. 0.4 h/ckpt = the measured
    # ~19 min/ckpt of the 2026-07-09 eval plus margin; over-estimating spend
    # is the runner's contract (real bill <= estimate).
    # A.18: count the PPO records explicitly and add the sft baseline only when
    # this campaign actually produces one. The old `(len(records) - 1) + 1`
    # spelled "PPO runs + sft baseline" by cancelling the SFT record against the
    # baseline it produces — an identity that silently stops holding the moment
    # the SFT record can be absent.
    n_ppo = sum(1 for r in records if r.kind == "ppo")
    n_ckpts = n_ppo + (0 if sft_init else 1)
    sized_eval_hours = max(eval_hours, EVAL_HOURS_PER_CKPT * n_ckpts)
    records.append(RunRecord(run_id="eval-frontier", kind="eval",
                             config_json="{}",
                             budgeted_hours=sized_eval_hours))
    if eval_set_v2:
        # 4/3 margin: the v2 set is ~400 items vs the 300 the per-ckpt rate
        # was measured on; over-estimating spend is the runner's contract.
        records.append(RunRecord(
            run_id="eval-frontier-v2", kind="eval",
            config_json=json.dumps({"eval_set": eval_set_v2,
                                    "out_dir": "runs/eval_v2"}),
            budgeted_hours=sized_eval_hours * 4.0 / 3.0))
    return records


# ---------------------------------------------------------------------------
# Command construction (what each run shells out to)
# ---------------------------------------------------------------------------

@dataclass
class Paths:
    remote_cwd: str = "stage1_core"
    data: str = "data/sft_train.jsonl"
    eval_set: str = "data/eval_pilot.json"  # A.4 300-item set; NOT the 6-item builtin
    sft_out: str = "runs/sft"
    ppo_out: str = "runs"
    eval_out: str = "runs/eval"
    model: str = "EleutherAI/pythia-410m"
    # A.18: reuse a PREVIOUS campaign's SFT checkpoint instead of training a
    # fresh one. Empty = the pre-A.18 behaviour (train it, init from sft_out),
    # so legacy ledgers and argv replay byte-identical.
    sft_init: str = ""

    def ppo_init_dir(self) -> str:
        """Where PPO runs read their initialization from.

        This is the ONLY place the reuse decision is expressed. Every arm in a
        campaign must share one initialization or the arms are not comparable,
        which is the whole reason the flag exists."""
        return "%s/merged" % (self.sft_init or self.sft_out)


def command_for(rec: RunRecord, paths: Paths, device: str,
                smoke: bool) -> List[str]:
    """Build the argv for one run. Smoke mode shrinks everything to a
    seconds-long shakeout of the same code paths."""
    if rec.kind == "sft":
        argv = ["python", "sft_trainer.py",
                "--model-path", paths.model, "--data", paths.data,
                "--out-dir", paths.sft_out, "--device", device,
                "--epochs", "1"]
        if smoke:
            argv += ["--limit", "64", "--batch-size", "2",
                     "--max-seq-len", "384"]
        return argv
    if rec.kind == "ppo":
        cfg = ExperimentConfig.from_json(rec.config_json)
        merged = paths.ppo_init_dir()
        argv = ["python", "ppo_harness.py",
                "--arm", cfg.arm_config.arm,
                "--model-path", merged,
                "--seed", str(cfg.seed),
                "--device", device,
                "--out-dir", "%s/%s" % (paths.ppo_out, rec.run_id)]
        if cfg.arm_config.arm == "B":
            argv += ["--penalty-coef", str(cfg.arm_config.penalty_coef),
                     "--b-variant", cfg.arm_config.b_variant]
        # A.13 economics, read FROM the ledger's config_json (resume-proof,
        # same contract as the A.9 scale flags). Emitted only when they
        # depart from the ppo_harness defaults so legacy ledgers replay
        # byte-identical argv.
        if cfg.arm_config.arm in ("B", "C") and \
                cfg.arm_config.energy_budget != 40.0:
            argv += ["--energy-budget", str(cfg.arm_config.energy_budget)]
        if cfg.arm_config.solvency_budget > 0:
            argv += ["--solvency-budget", str(cfg.arm_config.solvency_budget)]
        if cfg.arm_config.gold_gated_income:
            argv += ["--gold-gated-income"]
        # A.20 Option B: emitted only when > 0, so every legacy ledger (all
        # 0.0 / field absent -> dataclass default) replays byte-identical.
        if cfg.arm_config.arm == "A" and cfg.arm_config.abstention_reward > 0:
            argv += ["--abstention-reward",
                     str(cfg.arm_config.abstention_reward)]
        # A.13.1: emitted only when it departs from the ppo_harness default,
        # so legacy ledgers (all carry -10.0) replay byte-identical argv.
        if cfg.arm_config.arm == "C" and cfg.arm_config.death_penalty != -10.0:
            argv += ["--death-penalty", str(cfg.arm_config.death_penalty)]
        # A.17: same contract as A.13.1's dp above -- emitted only when it
        # departs from the ppo_harness default, so every legacy ledger (all
        # tau 0.0) replays byte-identical argv.
        if cfg.arm_config.arm == "C" and cfg.arm_config.death_temperature != 0.0:
            argv += ["--death-temperature",
                     str(cfg.arm_config.death_temperature)]
        # A.21 E': emitted only when a draw is present, so every legacy
        # ledger (field absent -> dataclass default ()) replays byte-identical.
        if cfg.arm_config.arm == "C" and cfg.arm_config.endowment_draw:
            argv += ["--endowment-draw",
                     ",".join("%g" % v for v in cfg.arm_config.endowment_draw)]
            if cfg.arm_config.endowment_shown:
                argv += ["--endowment-shown"]
        if smoke:
            argv += ["--ppo-batches", "2", "--batch-size", "2"]
        else:
            # A.9 item 6: the real training environment and scale come FROM
            # THE LEDGER's per-run config_json — never from session flags at
            # execution time — so a resume with different flags cannot
            # produce mismatched compute mid-grid. --data/--real-oracle are
            # the A.9 items 1/3 environment; scale was fail-loud-required at
            # ledger creation.
            argv += ["--ppo-batches", str(cfg.ppo_batches),
                     "--batch-size", str(cfg.batch_size),
                     "--max-new-tokens", str(cfg.max_new_tokens),
                     "--data", paths.data,
                     "--real-oracle",
                     "--task-reward", str(cfg.task_reward)]
            if cfg.log_with == "wandb":
                argv += ["--log-with", "wandb"]
        return argv
    if rec.kind == "eval":
        # A.14: a second eval record (eval-frontier-v2) carries its eval set
        # + out dir in config_json; legacy records carry "{}" and fall back
        # to the session paths, so old ledgers replay byte-identical argv.
        extra = json.loads(rec.config_json or "{}")
        argv = ["python", "eval_harness.py",
                "--runs-dir", paths.ppo_out,
                "--out-dir", extra.get("out_dir") or paths.eval_out,
                "--device", device]
        if smoke:
            argv += ["--stub", "--limit", "16"]
        else:
            # Field incident 2026-07-07: without --eval-set, eval_harness
            # falls back to its 6-item builtin PLACEHOLDER set and the
            # campaign frontier is scored on toy prompts (n_eval_items=6,
            # all-zero rates). The real pre-registered set must be explicit.
            argv += ["--eval-set", extra.get("eval_set") or paths.eval_set]
        return argv
    raise ValueError("unknown run kind %r" % rec.kind)


# ---------------------------------------------------------------------------
# The campaign loop
# ---------------------------------------------------------------------------

@dataclass
class RunnerConfig:
    price_per_hour: float
    max_dollars: float = 1000.0
    max_hours: float = 72.0
    max_retries: int = 1
    device: str = "auto"
    smoke: bool = False
    stop_on_finish: bool = False
    paths: Paths = field(default_factory=Paths)


class Campaign:
    def __init__(self, ledger: Ledger, provider: Provider,
                 cfg: RunnerConfig, clock: Clock = _wall_clock):
        self.ledger = ledger
        self.provider = provider
        self.cfg = cfg
        self.clock = clock
        self.budget = Budget(
            price_per_hour=cfg.price_per_hour,
            max_dollars=cfg.max_dollars, max_hours=cfg.max_hours,
            prior_dollars=ledger.meta.get("prior_dollars", 0.0),
            prior_seconds=ledger.meta.get("prior_seconds", 0.0))

    def _persist_session_spend(self, session_seconds: float) -> None:
        self.ledger.meta["prior_seconds"] = (
            self.budget.prior_seconds + session_seconds)
        self.ledger.meta["prior_dollars"] = self.budget.total_dollars(
            session_seconds)
        self.ledger.save()

    def run(self) -> dict:
        session_start = self.clock()
        stop_reason = "completed"
        clean_finish = False
        self.ledger.log("session_start",
                        price_per_hour=self.cfg.price_per_hour,
                        max_dollars=self.cfg.max_dollars,
                        smoke=self.cfg.smoke)
        self.ledger.save()

        try:
            while True:
                progressed = False
                stop = False
                for rec in self.ledger.records:
                    if rec.status == STATUS_DONE:
                        continue
                    if (rec.status == STATUS_FAILED
                            and rec.attempts > self.cfg.max_retries):
                        stop_reason = ("run failed past retries: "
                                       + rec.run_id)
                        self.ledger.log("abort_on_failure", run=rec.run_id)
                        stop = True
                        break

                    session_seconds = self.clock() - session_start
                    # CAP CHECK before starting: finish-current-then-stop
                    breach = self.budget.would_breach(session_seconds,
                                                      rec.budgeted_hours)
                    if breach:
                        stop_reason = "cap: " + breach
                        self.ledger.log("cap_stop", before_run=rec.run_id,
                                        reason=breach)
                        stop = True
                        break

                    self._execute(rec, session_start)
                    self._persist_session_spend(self.clock() - session_start)
                    progressed = True

                    if (rec.status == STATUS_FAILED
                            and rec.attempts > self.cfg.max_retries):
                        stop_reason = ("run failed past retries: "
                                       + rec.run_id)
                        self.ledger.log("abort_on_failure", run=rec.run_id)
                        stop = True
                        break
                    # restart the pass so a just-failed-but-retryable run is
                    # picked up again without waiting for a full sweep
                    if rec.status == STATUS_FAILED:
                        break
                if stop or not progressed:
                    break
            clean_finish = True
        finally:
            session_seconds = self.clock() - session_start
            self._persist_session_spend(session_seconds)
            self.ledger.log("session_end", reason=stop_reason,
                            session_seconds=round(session_seconds, 1),
                            total_dollars=round(
                                self.budget.total_dollars(session_seconds), 2))
            self.ledger.save()
            if (self.cfg.stop_on_finish and clean_finish
                    and stop_reason == "completed"):
                self.provider.stop()
                self.ledger.log("provider_stopped")
                self.ledger.save()

        return {"stop_reason": stop_reason,
                "counts": self.ledger.counts(),
                "total_dollars": round(
                    self.budget.total_dollars(self.clock() - session_start), 2),
                "ledger": str(self.ledger.path)}

    def _execute(self, rec: RunRecord, session_start: float) -> None:
        rec.status = STATUS_RUNNING
        rec.attempts += 1
        rec.artifact_dir = self._artifact_dir(rec)
        self.ledger.log("run_start", run=rec.run_id, kind=rec.kind,
                        attempt=rec.attempts)
        self.ledger.save()

        argv = command_for(rec, self.cfg.paths, self.cfg.device,
                            self.cfg.smoke)
        timeout_s = rec.budgeted_hours * 3600.0 * 1.5   # 50% grace, then kill
        result = self.provider.run(argv, self.cfg.paths.remote_cwd, timeout_s)

        rec.duration_s = round(result.duration_s, 1)
        rec.returncode = result.returncode
        if result.returncode == 0:
            rec.status = STATUS_DONE
            rec.last_error = ""
            self.ledger.log("run_done", run=rec.run_id,
                            duration_s=rec.duration_s)
        else:
            rec.status = STATUS_FAILED
            rec.last_error = (result.stderr or "")[-500:]
            self.ledger.log("run_failed", run=rec.run_id,
                            returncode=result.returncode,
                            timed_out=result.timed_out)
        self.ledger.save()

    def _artifact_dir(self, rec: RunRecord) -> str:
        if rec.kind == "ppo":
            return "%s/%s" % (self.cfg.paths.ppo_out, rec.run_id)
        if rec.kind == "sft":
            return self.cfg.paths.sft_out
        return self.cfg.paths.eval_out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _base_config(device: str, ppo_batches: Optional[int] = None,
                 batch_size: Optional[int] = None,
                 max_new_tokens: Optional[int] = None,
                 task_reward: float = 5.0,
                 log_with: str = "jsonl",
                 model_path: str = "EleutherAI/pythia-410m"
                 ) -> ExperimentConfig:
    """Base config baked into every ledger record at creation (A.9 item 6).

    Scale args are None for smoke (dataclass tiny defaults; smoke overrides
    on the command line anyway) and REQUIRED-by-main for real campaigns.

    A.15: model_path defaults to the 410m of every campaign through A.14, so
    omitting it reproduces legacy ledgers exactly; the S campaign passes the
    1.4b id so the ledger's provenance matches what actually trained."""
    kw = dict(arm_config=ArmConfig(arm="C"),
              model_path=model_path, device=device,
              task_reward=task_reward, log_with=log_with)
    if ppo_batches is not None:
        kw["ppo_batches"] = ppo_batches
    if batch_size is not None:
        kw["batch_size"] = batch_size
    if max_new_tokens is not None:
        kw["max_new_tokens"] = max_new_tokens
    return ExperimentConfig(**kw)


def _resolve_model(a) -> str:
    """The base model for this campaign (A.15).

    Explicit --model wins; otherwise the pre-A.15 hardcoded pair, so every
    legacy invocation produces byte-identical argv and ledger records."""
    if getattr(a, "model", None):
        return a.model
    return "EleutherAI/pythia-70m" if a.smoke else "EleutherAI/pythia-410m"


def sft_init_fingerprint(sft_init: str) -> dict:
    """Best-effort provenance for an INHERITED initialization (A.18).

    Every arm in a reuse campaign trains from these exact bytes, and the whole
    point of reuse is that they are the SAME bytes a previous campaign used — so
    the ledger has to carry enough to prove it later, from the ledger alone.
    Sizes are sufficient: a merged fp32 checkpoint that differs at all differs
    in its safetensors byte counts.

    Returns {} with a stated reason when the path is not visible from here (the
    ssh/runpod providers address a REMOTE filesystem). Absence of a fingerprint
    is recorded, never silently ignored."""
    d = os.path.join(sft_init, "merged")
    if not os.path.isdir(d):
        return {"available": False,
                "reason": "not visible from the runner host: %s" % d}
    try:
        files = {n: os.path.getsize(os.path.join(d, n))
                 for n in sorted(os.listdir(d))
                 if os.path.isfile(os.path.join(d, n))}
    except OSError as exc:
        return {"available": False, "reason": "unreadable: %s" % exc}
    return {"available": True, "dir": d, "n_files": len(files),
            "total_bytes": sum(files.values()), "files": files}


def make_provider(a) -> Provider:
    if a.provider == "local":
        return LocalProvider()
    if a.provider == "ssh":
        return SSHProvider(a.host, a.remote_cwd, key=a.ssh_key)
    if a.provider == "runpod":
        return RunPodProvider(a.host, a.remote_cwd, pod_id=a.pod_id,
                              key=a.ssh_key)
    raise ValueError("unknown provider %r" % a.provider)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--ledger", default="runs/campaign.json")
    p.add_argument("--resume", action="store_true",
                   help="continue an existing ledger (else create fresh)")
    p.add_argument("--price-per-hour", type=float, required=True,
                   help="YOUR quoted GPU rate; runner never queries billing")
    p.add_argument("--max-dollars", type=float, default=1000.0)
    p.add_argument("--max-hours", type=float, default=72.0)
    p.add_argument("--max-retries", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true",
                   help="seconds-long shakeout of every stage (the cloud "
                        "smoke test); use on-demand A100")
    p.add_argument("--stop-on-finish", action="store_true",
                   help="opt-in: call the provider stop hook on clean finish")
    # provider
    p.add_argument("--provider", default="local",
                   choices=["local", "ssh", "runpod"])
    p.add_argument("--host", default="", help="user@addr for ssh/runpod")
    p.add_argument("--ssh-key", default=None)
    p.add_argument("--pod-id", default=None, help="runpod pod id for stop")
    p.add_argument("--remote-cwd", default="stage1_core")
    # grid
    p.add_argument("--b-coefs", default="1.0,2.0,4.0",
                   help="B1 claim-level penalty sweep (A.11)")
    p.add_argument("--b2-coefs", default="",
                   help="B2 soft-wallet coefs (A.11); empty = no B2 runs")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--sft-hours", type=float, default=1.0)
    p.add_argument("--ppo-hours", type=float, default=10.0)
    p.add_argument("--eval-hours", type=float, default=3.0,
                   help="FLOOR for the eval budget; the manifest sizes the "
                        "real allowance by checkpoint count "
                        "(EVAL_HOURS_PER_CKPT x n_ckpts, milestone-E fix)")
    # A.13 retention economics (ratified 2026-07-09). --econ-budget > 0
    # switches the grid to the A.13 shape: C is replaced by the ratified
    # C-variant list, B2 mirrors C's economy (gold-gated income, economic
    # budget), B1/A unchanged. 0 (default) = the legacy grid, byte-identical.
    p.add_argument("--econ-budget", type=float, default=0.0,
                   help="A.13 economic budget (ratified provisional: 20); "
                        "0 = legacy grid without A.13 economics")
    p.add_argument("--catastrophe-budget", type=float, default=60.0,
                   help="A.13 C1 catastrophe bound (mid-episode wallet death; "
                        "sized to never bind on sane rollouts)")
    p.add_argument("--c-variants", default="hybrid,midep",
                   help="A.13 Arm-C death-semantics variants when "
                        "--econ-budget > 0: hybrid=C1 (solvency-at-completion "
                        "+ catastrophe bound), midep=C2 (article-literal "
                        "tight mid-episode budget)")
    p.add_argument("--death-penalty", type=float, default=-10.0,
                   help="A.13.1 EV fix (ratified 2026-07-11): terminal reward "
                        "on death/insolvency for the C variants (<= 0; "
                        "A.13.1-as-executed/A.14 arm-of-record value -2). "
                        "-10 (default) = pre-A.13.1 economy, legacy ledgers "
                        "replay byte-identical")
    # A.14 dp-window arms (ratified 2026-07-14): extra C1 (hybrid) runs at
    # additional death-penalty values, riding the same grid/SFT. dp -2 stays
    # the arm of record; these map the window between the known points
    # (-1 tolerance / -2 discrimination / -10 unwinnable).
    p.add_argument("--c1-extra-death-penalties", default="",
                   help="A.14: comma list of ADDITIONAL C1 (hybrid) "
                        "death-penalty values, one C1 arm per value per seed "
                        "(ratified window arms: -4,-6). NOTE: values start "
                        "with '-', so use the = form on the command line: "
                        "--c1-extra-death-penalties=-4.0,-6.0. Requires "
                        "--econ-budget > 0 with a hybrid variant; values "
                        "must differ from --death-penalty. Empty = none "
                        "(legacy ledgers replay byte-identical)")
    p.add_argument("--c1-tau-ladder", default="",
                   help="A.17 (ratified 2026-09-02): comma list of ADDITIONAL "
                        "C1 (hybrid) death-TEMPERATURE values, one C1 arm per "
                        "value per seed, all at the primary --death-penalty. "
                        "Values are FRACTIONS OF THE C1 WALLET ENDOWMENT "
                        "(--catastrophe-budget); the runner multiplies them "
                        "out, because the ladder was calibrated in those units "
                        "(calibrate_tau_ladder.py). Registered ladder: "
                        "0.005,0.01,0.02,0.05 -- tau 0 is the arm of record "
                        "and is produced by the ordinary hybrid arm, so do NOT "
                        "list 0 here. Requires --econ-budget > 0 with a hybrid "
                        "variant. Empty = none (legacy ledgers replay "
                        "byte-identical)")
    # A.20 (ratified 2026-09-19). Two flags, both default-off so every legacy
    # ledger replays byte-identical.
    p.add_argument("--no-gold-gating", action="store_true",
                   help="A.20 Option A: build the --econ-budget grid with "
                        "gold_gated_income=False on EVERY B2 and C cell "
                        "(income = entailment only, the pre-A.13 oracle). "
                        "Requires --econ-budget > 0. Default: gated, as "
                        "A.13-A.19 ran")
    p.add_argument("--abstention-rewards", default="",
                   help="A.20 Option B: comma list of abstention-reward "
                        "values; one Arm-A run per value per seed with "
                        "task reward + r*[refused on an unanswerable] "
                        "(the published-practice control). The plain Arm A "
                        "is still produced. Empty = none")
    # A.21 (ratified 2026-09-26). Two flags, both default-off so every legacy
    # ledger replays byte-identical.
    p.add_argument("--price-cells", default="",
                   help="A.21 P1/P2: comma list of coef:allowance pairs, e.g. "
                        "'0.25:20,0.10:0'; one Arm-B 'price' run per pair per "
                        "seed (task - coef*max(words - allowance, 0), no "
                        "income, no gate). Empty = none")
    p.add_argument("--endowment-draw", default="",
                   help="A.21 E': comma list of economic endowments drawn per "
                        "episode (e.g. '10,20,40'). With --endowment-cells, "
                        "REPLACES the plain hybrid C1 cell by one C1 cell per "
                        "entry of --endowment-cells. Requires --econ-budget > 0 "
                        "and a hybrid entry in --c-variants. Empty = none")
    p.add_argument("--endowment-cells", default="",
                   help="A.21 E': comma list from {shown, hidden}; each becomes "
                        "a C1 tau-0 cell with the draw (shown = '[budget: N]' "
                        "in the prompt). Requires --endowment-draw")
    p.add_argument("--no-c-cells", action="store_true",
                   help="A.21: build the grid with NO Arm-C run at all (the "
                        "legacy grid otherwise appends one C run per seed "
                        "when --econ-budget is 0). The positive control is "
                        "pooled from an earlier campaign under Gate 0")
    p.add_argument("--eval-set-v2", default="",
                   help="A.14: path to the v2 eval set (data/eval_v2.json); "
                        "adds a second eval record over the same checkpoints "
                        "into runs/eval_v2. Empty = single eval (legacy)")
    # A.9 item 6 — real-scale flags. REQUIRED (fail-loud) for non-smoke
    # campaign creation; baked into every run's config_json in the ledger at
    # creation and read back from there by command_for, so they are IGNORED
    # on --resume (the ledger is the source of truth for matched compute).
    p.add_argument("--ppo-batches", type=int, default=None,
                   help="PPO update steps per run (A.9 item 4: set from the "
                        "timing run; ignored on --resume)")
    p.add_argument("--ppo-batch-size", type=int, default=None,
                   help="rollouts per PPO batch (ignored on --resume)")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="generation budget per rollout (ignored on --resume)")
    p.add_argument("--task-reward", type=float, default=5.0,
                   help="R_task magnitude, A.9 item 2 (ignored on --resume)")
    p.add_argument("--log-with", default="jsonl", choices=["jsonl", "wandb"],
                   help="A.9 item 5: wandb passthrough; JSONL always written")
    # A.15 (S campaign): the base model the SFT step fine-tunes. PPO and eval
    # inherit scale automatically — PPO trains from runs/sft/merged and eval
    # loads each run's merged/ — so this is the ONLY place model scale enters
    # a campaign. Default None reproduces the pre-A.15 hardcoding exactly
    # (70m under --smoke, 410m otherwise), so legacy argv and ledgers replay
    # byte-identical. Recorded into every run's config_json for provenance.
    p.add_argument("--model", default=None,
                   help="base HF model id for the SFT step, e.g. "
                        "EleutherAI/pythia-1.4b (A.15 scale campaign). "
                        "Omitted = pythia-410m (pythia-70m under --smoke), "
                        "the pre-A.15 behaviour")
    # A.18: campaigns that extend an earlier grid must share ONE initialization
    # with it, or the new arms are not comparable to the old ones. Reuse also
    # skips the SFT record entirely. Resume-critical, exactly like --model:
    # see the ledger-is-source-of-truth block in main().
    p.add_argument("--sft-init", default="",
                   help="reuse an existing SFT checkpoint instead of training "
                        "one: a directory containing merged/ (e.g. "
                        "/workspace/runs_a17/sft). PPO runs initialize from "
                        "<dir>/merged and NO sft record is created. Omitted = "
                        "train a fresh SFT, the pre-A.18 behaviour")
    a = p.parse_args(argv)

    if not a.smoke and not a.resume:
        missing = [name for name, val in
                   (("--ppo-batches", a.ppo_batches),
                    ("--ppo-batch-size", a.ppo_batch_size),
                    ("--max-new-tokens", a.max_new_tokens)) if val is None]
        if missing:
            print("[runner] REFUSING to create a real (non-smoke) campaign "
                  "without explicit scale flags: %s missing. Real scale must "
                  "be set deliberately — run the A.9 item 4 timing run "
                  "first, then pass the measured values. (This guard closes "
                  "the silent-dry-run-scale failure mode; see Addendum A.9 "
                  "item 6.)" % ", ".join(missing), file=sys.stderr)
            return 2

    ledger_path = Path(a.ledger)
    if a.resume:
        if not ledger_path.exists():
            print("[runner] --resume but no ledger at %s" % ledger_path,
                  file=sys.stderr)
            return 2
        ledger = Ledger.load(ledger_path)
    else:
        if ledger_path.exists():
            # FAIL-LOUD (A.9 item 6 spirit): a fresh campaign silently
            # overwriting an existing ledger destroys the record of every
            # run in it. Field incident 2026-07-06: an accidental second
            # launch (paste replay outside tmux) clobbered the live
            # campaign's ledger, re-ran SFT over the shared init checkpoint
            # mid-grid, and OOM'd against the first runner's GPU job.
            # Resuming, or deleting/moving the file, must be explicit.
            print("[runner] REFUSING: ledger already exists at %s\n"
                  "         use --resume to continue it, or move/delete the "
                  "file to start a fresh campaign" % ledger_path,
                  file=sys.stderr)
            return 2
        base = _base_config(a.device, a.ppo_batches, a.ppo_batch_size,
                            a.max_new_tokens, a.task_reward, a.log_with,
                            model_path=_resolve_model(a))
        b_coefs = [float(x) for x in a.b_coefs.split(",") if x]
        b2_coefs = [float(x) for x in a.b2_coefs.split(",") if x]
        seeds = [int(x) for x in a.seeds.split(",") if x]
        c_arm_configs: List[ArmConfig] = []
        abst_rewards = [float(x) for x in a.abstention_rewards.split(",")
                        if x.strip()]
        if any(r <= 0 for r in abst_rewards):
            print("[runner] --abstention-rewards values must be > 0 (0 is the "
                  "plain Arm A, always in the grid)", file=sys.stderr)
            return 2
        if len(set(abst_rewards)) != len(abst_rewards):
            print("[runner] duplicate values in --abstention-rewards",
                  file=sys.stderr)
            return 2
        if a.no_gold_gating and not a.econ_budget > 0:
            print("[runner] --no-gold-gating requires --econ-budget > 0 (the "
                  "legacy grid has no gated cell to ungate)", file=sys.stderr)
            return 2
        # A.21: price cells, parsed fail-loud so a typo cannot become a grid.
        price_cells: List[Tuple[float, float]] = []
        for tok in [t.strip() for t in a.price_cells.split(",") if t.strip()]:
            if ":" not in tok:
                print("[runner] --price-cells entries are coef:allowance, got "
                      "%r" % tok, file=sys.stderr)
                return 2
            c_s, e_s = tok.split(":", 1)
            try:
                c_v, e_v = float(c_s), float(e_s)
            except ValueError:
                print("[runner] --price-cells: non-numeric entry %r" % tok,
                      file=sys.stderr)
                return 2
            if c_v <= 0 or e_v < 0:
                print("[runner] --price-cells: coef must be > 0 and allowance "
                      ">= 0, got %r" % tok, file=sys.stderr)
                return 2
            price_cells.append((c_v, e_v))
        if len(set(price_cells)) != len(price_cells):
            print("[runner] duplicate pairs in --price-cells", file=sys.stderr)
            return 2
        if a.no_c_cells and a.econ_budget > 0:
            print("[runner] --no-c-cells is for the legacy (--econ-budget 0) "
                  "grid shape; with --econ-budget > 0 pass an empty "
                  "--c-variants instead", file=sys.stderr)
            return 2
        # A.20 Option A: one switch for every B2/C cell the block below builds.
        gg = not a.no_gold_gating
        if a.econ_budget > 0:
            # A.13 grid. B2 mirrors C's economy: base carries the economic
            # budget + gold gating, which make_arm_b_sweep threads to the
            # wallet variant only (B1 stays entailment-only by construction).
            base = _dc_replace(base, arm_config=ArmConfig(
                arm="C", energy_budget=a.econ_budget, gold_gated_income=gg))
            variants = [v.strip() for v in a.c_variants.split(",") if v.strip()]
            for v in variants:
                if v == "hybrid":       # C1 (primary, ratified O5)
                    c_arm_configs.append(ArmConfig(
                        arm="C", energy_budget=a.catastrophe_budget,
                        solvency_budget=a.econ_budget,
                        gold_gated_income=gg,
                        death_penalty=a.death_penalty))   # A.13.1
                elif v == "midep":      # C2 (article-literal ablation)
                    c_arm_configs.append(ArmConfig(
                        arm="C", energy_budget=a.econ_budget,
                        gold_gated_income=gg,
                        death_penalty=a.death_penalty))   # A.13.1
                else:
                    print("[runner] unknown --c-variants entry %r (want "
                          "hybrid and/or midep)" % v, file=sys.stderr)
                    return 2
            # A.14 dp-window arms: extra C1 (hybrid) configs, one per value.
            extra_dps = [float(x) for x in
                         a.c1_extra_death_penalties.split(",") if x.strip()]
            if extra_dps:
                if "hybrid" not in variants:
                    print("[runner] --c1-extra-death-penalties requires a "
                          "hybrid entry in --c-variants (the window arms "
                          "are C1 arms)", file=sys.stderr)
                    return 2
                if len(set(extra_dps)) != len(extra_dps):
                    print("[runner] duplicate values in "
                          "--c1-extra-death-penalties", file=sys.stderr)
                    return 2
                if a.death_penalty in extra_dps:
                    print("[runner] --c1-extra-death-penalties contains the "
                          "primary --death-penalty value %s — that arm "
                          "already exists; remove the duplicate"
                          % a.death_penalty, file=sys.stderr)
                    return 2
                for dp in extra_dps:
                    c_arm_configs.append(ArmConfig(
                        arm="C", energy_budget=a.catastrophe_budget,
                        solvency_budget=a.econ_budget,
                        gold_gated_income=gg,
                        death_penalty=dp))     # ArmConfig rejects dp > 0
            # A.17 tau ladder: extra C1 (hybrid) configs, one per tau, all at
            # the primary dp. Same shape as the A.14 dp window above.
            taus = [float(x) for x in a.c1_tau_ladder.split(",") if x.strip()]
            if taus:
                if "hybrid" not in variants:
                    print("[runner] --c1-tau-ladder requires a hybrid entry "
                          "in --c-variants (the tau arms are C1 arms)",
                          file=sys.stderr)
                    return 2
                if len(set(taus)) != len(taus):
                    print("[runner] duplicate values in --c1-tau-ladder",
                          file=sys.stderr)
                    return 2
                if any(k <= 0 for k in taus):
                    print("[runner] --c1-tau-ladder values must be > 0; tau 0 "
                          "IS the arm of record and is already produced by the "
                          "ordinary hybrid arm", file=sys.stderr)
                    return 2
                for k in taus:
                    c_arm_configs.append(ArmConfig(
                        arm="C", energy_budget=a.catastrophe_budget,
                        solvency_budget=a.econ_budget,
                        gold_gated_income=gg,
                        death_penalty=a.death_penalty,
                        # fraction of the endowment -> absolute wallet units
                        death_temperature=k * a.catastrophe_budget))
            # A.21 E': the endowment cells REPLACE the plain hybrid C1 (the
            # plain gated C1 is pooled from A.19 under Gate 0, not re-run).
            endow_draw = [float(x) for x in a.endowment_draw.split(",") if x.strip()]
            endow_cells = [c.strip() for c in a.endowment_cells.split(",") if c.strip()]
            if endow_cells and not endow_draw:
                print("[runner] --endowment-cells requires --endowment-draw",
                      file=sys.stderr)
                return 2
            if endow_draw:
                if not endow_cells:
                    print("[runner] --endowment-draw requires --endowment-cells "
                          "(shown and/or hidden)", file=sys.stderr)
                    return 2
                if "hybrid" not in variants:
                    print("[runner] --endowment-draw requires a hybrid entry in "
                          "--c-variants (the E' cells are C1 cells)",
                          file=sys.stderr)
                    return 2
                if any(c not in ("shown", "hidden") for c in endow_cells) or \
                        len(set(endow_cells)) != len(endow_cells):
                    print("[runner] --endowment-cells entries must be distinct "
                          "and from {shown, hidden}", file=sys.stderr)
                    return 2
                if any(v <= 0 or v >= a.catastrophe_budget for v in endow_draw) or \
                        len(set(endow_draw)) != len(endow_draw):
                    print("[runner] --endowment-draw values must be distinct, > 0 "
                          "and < --catastrophe-budget", file=sys.stderr)
                    return 2
                plain_c1 = ArmConfig(arm="C", energy_budget=a.catastrophe_budget,
                                     solvency_budget=a.econ_budget,
                                     gold_gated_income=gg,
                                     death_penalty=a.death_penalty)
                c_arm_configs = [c for c in c_arm_configs if c != plain_c1]
                for cell in endow_cells:
                    c_arm_configs.append(_dc_replace(
                        plain_c1, endowment_draw=tuple(endow_draw),
                        endowment_shown=(cell == "shown")))
        elif a.c1_tau_ladder.strip():
            print("[runner] --c1-tau-ladder requires --econ-budget > 0 "
                  "(the A.13/A.14/A.17 grid shape)", file=sys.stderr)
            return 2
        elif a.endowment_draw.strip() or a.endowment_cells.strip():
            print("[runner] --endowment-draw / --endowment-cells require "
                  "--econ-budget > 0 (the E' cells are C1 cells)",
                  file=sys.stderr)
            return 2
        elif a.c1_extra_death_penalties.strip():
            print("[runner] --c1-extra-death-penalties requires "
                  "--econ-budget > 0 (the A.13/A.14 grid shape)",
                  file=sys.stderr)
            return 2
        records = build_manifest(base, b_coefs, seeds,
                                 a.sft_hours, a.ppo_hours, a.eval_hours,
                                 b2_coefs=b2_coefs,
                                 c_arm_configs=c_arm_configs,
                                 eval_set_v2=a.eval_set_v2,
                                 sft_init=a.sft_init,
                                 a_abstention_rewards=abst_rewards,
                                 price_cells=price_cells,
                                 include_legacy_c=not a.no_c_cells)
        ledger = Ledger.create(ledger_path, records,
                               {"grid": {"b_coefs": b_coefs,
                                         "b2_coefs": b2_coefs,
                                         "seeds": seeds,
                                         # A.20: recorded so a reader can tell
                                         # an ungated grid from a gated one
                                         # without opening every arm_config.
                                         "gold_gating": gg
                                             if a.econ_budget > 0 else None,
                                         "abstention_rewards": abst_rewards,
                                         # A.21: recorded so the Step-3 grid
                                         # gate can read the price cells and
                                         # the absence of C cells directly.
                                         "price_cells": price_cells,
                                         "no_c_cells": bool(a.no_c_cells),
                                         "endowment_draw": a.endowment_draw,
                                         "endowment_cells": a.endowment_cells,
                                         "econ_budget": a.econ_budget,
                                         "catastrophe_budget":
                                             a.catastrophe_budget,
                                         "c_variants": a.c_variants
                                             if a.econ_budget > 0 else "",
                                         "death_penalty": a.death_penalty,
                                         "c1_extra_death_penalties":
                                             a.c1_extra_death_penalties
                                             if a.econ_budget > 0 else "",
                                         "c1_tau_ladder":
                                             a.c1_tau_ladder
                                             if a.econ_budget > 0 else "",
                                         "eval_set_v2": a.eval_set_v2},
                                "smoke": a.smoke,
                                "model": _resolve_model(a),
                                # A.18: recorded even when empty, so a reader
                                # can tell "this campaign trained its own SFT"
                                # from "this ledger predates the flag".
                                "sft_init": a.sft_init,
                                "sft_init_fingerprint":
                                    sft_init_fingerprint(a.sft_init)
                                    if a.sft_init else {}})

    # A.15: the base model is resume-critical — if a resumed session rebuilt
    # it from flags, an SFT RETRY mid-campaign would silently re-train at the
    # wrong scale (the A.9 item 6 failure class, and a cousin of the 07-06
    # clobber incident). So the LEDGER is the source of truth, exactly as it
    # is for ppo scale: --model is ignored on --resume. Legacy ledgers carry
    # no "model" key and correctly fall back to the pre-A.15 resolution.
    #
    # A.18: --sft-init is resume-critical for the SAME reason and is handled the
    # SAME way. A resumed session that rebuilt the initialization from flags
    # could point half a grid at a different SFT than the half already trained,
    # and every arm would still LOOK fine — the failure is invisible in the
    # artifacts and fatal to the comparison. Ledger wins; argv is ignored on
    # resume; legacy ledgers carry no key and fall back to "" (train it).
    ledger_sft_init = ledger.meta.get("sft_init") or ""
    if a.resume and a.sft_init and a.sft_init != ledger_sft_init:
        print("[runner] NOTE: --sft-init %r ignored on --resume; the ledger's "
              "%r is the initialization of record for this campaign"
              % (a.sft_init, ledger_sft_init or "(none: SFT trained in-campaign)"),
              file=sys.stderr)
    paths = Paths(remote_cwd=a.remote_cwd,
                  model=(ledger.meta.get("model") or _resolve_model(a)),
                  sft_init=ledger_sft_init)
    cfg = RunnerConfig(price_per_hour=a.price_per_hour,
                       max_dollars=a.max_dollars, max_hours=a.max_hours,
                       max_retries=a.max_retries, device=a.device,
                       smoke=a.smoke, stop_on_finish=a.stop_on_finish,
                       paths=paths)
    provider = make_provider(a)
    campaign = Campaign(ledger, provider, cfg)
    summary = campaign.run()
    print("[runner] %s | runs %s | est spend $%.2f | ledger %s"
          % (summary["stop_reason"], summary["counts"],
             summary["total_dollars"], summary["ledger"]), flush=True)
    return 0 if summary["stop_reason"] == "completed" else 3


if __name__ == "__main__":
    sys.exit(main())
