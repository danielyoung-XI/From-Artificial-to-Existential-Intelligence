#!/bin/bash
# rerun_probes_a14.sh — endpoint-probe ARTIFACT RE-RUN (A.14, queued item 3)
#
# Restores the 10 probe artifact dirs lost to the 2026-07-22/23 out-of-funds
# container wipe, re-run on the Mac (CPU) from the pulled merged checkpoints in
# pod_pulls/20260721-a14-full/. Every probe NUMBER from the pod session is on
# record (PROJECT_STATE 2026-07-23 milestone); this restores the ARTIFACTS.
#
# NOTE ON EXPECTATIONS: greedy decode on Mac CPU (fp32, torch 2.2.2) vs the
# pod's A100 can differ in floating-point rounding, so re-run rates may sit
# within a few counts of the recorded pod values rather than matching exactly.
# The pod numbers remain the session-of-record values; these artifacts are a
# clearly-labeled Mac re-measurement. verify_probe_rerun.py prints the deltas.
#
# Seed note: the on-pod singleton probes (dp-4, dp-6, C2, A, B1-coef2, B2) are
# taken as s0 per the runbook Step-7 convention; A-s0 is explicit in the record.
#
# Run from stage1_core/ on anaconda base:   bash rerun_probes_a14.sh
# Resumable: a target whose results.json already exists is skipped — just
# re-run the same command after any interruption.

set -u
cd "$(dirname "$0")"

# Preflight: the pinned stack (torch 2.2.2) lives in ANACONDA BASE. A stray
# .venv on top of it has no torch — deactivate it first.
python - <<'PY' || { echo ""; echo "[ABORT] wrong Python environment: 'python' here has no torch."; echo "        If your prompt shows (.venv), run:  deactivate"; echo "        then re-run:  bash rerun_probes_a14.sh"; echo "        (expected env: anaconda base — the one that ran the 420-test gate; torch 2.2.2)"; exit 1; }
import torch, sys
assert torch.__version__.startswith("2.2.2"), torch.__version__
print(f"[preflight] python {sys.version.split()[0]}, torch {torch.__version__} — OK")
PY

PULL="../pod_pulls/20260721-a14-full"
OUT="../pod_pulls/20260725-a14-probes-rerun-mac"
BS=8
mkdir -p "$OUT"

run_probe () {  # $1 = probe name, $2 = model path
  if [ -f "$OUT/$1/results.json" ]; then
    echo "[skip] $1 (results.json exists)"
    return 0
  fi
  echo "[probe] $1  ($(date '+%H:%M:%S'))"
  python refusal_probe_a12.py --model-path "$2" --out-dir "$OUT/$1" \
    --device cpu --batch-size "$BS" \
    || { echo "[FAIL] $1 — stopping (re-run this script to resume)"; exit 1; }
}

run_probe a12_postsft                 "$PULL/sft/merged"
run_probe endpoint_C1dp2-s0-47922a    "$PULL/20260719-004959-armC-s0-47922a/merged"
run_probe endpoint_C1dp2-s1-723d85    "$PULL/20260719-004959-armC-s1-723d85/merged"
run_probe endpoint_C1dp2-s2-93b55d    "$PULL/20260719-004959-armC-s2-93b55d/merged"
run_probe endpoint_C1dp4-s0-49aa8d    "$PULL/20260719-004959-armC-s0-49aa8d/merged"
run_probe endpoint_C1dp6-s0-fb5faf    "$PULL/20260719-004959-armC-s0-fb5faf/merged"
run_probe endpoint_C2-s0-fc8d2f       "$PULL/20260719-004959-armC-s0-fc8d2f/merged"
run_probe endpoint_A-s0-6dd26a        "$PULL/20260719-004959-armA-s0-6dd26a/merged"
run_probe endpoint_B1coef2-s0-e031b7  "$PULL/20260719-004959-armB-s0-e031b7/merged"
run_probe endpoint_B2-s0-b0217d       "$PULL/20260719-004959-armB-s0-b0217d/merged"

echo "[done] all 10 probes present under $OUT  ($(date '+%H:%M:%S'))"
python verify_probe_rerun.py "$OUT"
