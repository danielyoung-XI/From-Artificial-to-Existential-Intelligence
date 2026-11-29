#!/usr/bin/env bash
# =============================================================================
# pod_setup.sh — one-time setup for a fresh RunPod A100 pod (Vital AI Phase 1)
#
# WHY THIS EXISTS: the RunPod base image ships torch 2.8 / newer Python, but
# the entire pilot is pinned to torch 2.2.2 / transformers 4.44.2 / trl 0.9.6
# / peft 0.11.1. Running on the wrong stack could silently change numerics or
# break trl 0.9.6. This script builds an ISOLATED venv with the exact pins
# (CUDA build of torch, since we're on a real GPU now), verifies the GPU is
# visible, sanity-checks every import, and REFUSES to leave you in a state
# where a paid run could execute against the wrong stack.
#
# It does NOT spend money, provision anything, or run training. It prepares
# the environment and stops. Run it once per fresh pod.
#
# USAGE (on the pod, after you've SSH'd in):
#   bash pod_setup.sh                 # expects stage1_core/ next to this script
#   bash pod_setup.sh /path/to/stage1_core
#
# After it prints "SETUP OK", activate the env in every shell that runs jobs:
#   source ~/vital_env/bin/activate
# =============================================================================

set -euo pipefail

# ---- config: the pinned stack (must match Daniel's Mac + PROJECT_STATE) -----
PY_TORCH="2.2.2"
PY_TRANSFORMERS="4.44.2"
PY_TRL="0.9.6"
PY_PEFT="0.11.1"
PY_NUMPY="1.26.4"          # numpy<2 required; 1.26.4 (not 1.24.4) so pandas/trl
                           # C-exts load on py3.11 — validated on the A100 pod
                           # 2026-07-05. The Mac uses 1.24.4; this is a
                           # deliberate, documented pod deviation (numpy<2 is
                           # the constraint that actually matters).
# torch 2.2.2 CUDA 12.1 wheels (works on A100 + RunPod's driver):
TORCH_INDEX="https://download.pytorch.org/whl/cu121"

VENV="${HOME}/vital_env"
CODE_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/stage1_core}"

echo "==============================================================="
echo " Vital AI Phase 1 — pod setup"
echo " code dir : ${CODE_DIR}"
echo " venv     : ${VENV}"
echo "==============================================================="

# ---- 0. sanity: GPU present at the driver level ------------------------------
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "FATAL: nvidia-smi not found — this does not look like a GPU pod." >&2
  exit 1
fi
echo "--- nvidia-smi (driver / GPU) ---"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo

# ---- 1. code present? --------------------------------------------------------
if [[ ! -f "${CODE_DIR}/sft_trainer.py" || ! -f "${CODE_DIR}/cloud_runner.py" ]]; then
  echo "FATAL: ${CODE_DIR} does not contain the stage1_core files." >&2
  echo "Copy your stage1_core/ to the pod first (scp/rsync/git), then re-run:" >&2
  echo "  bash pod_setup.sh /full/path/to/stage1_core" >&2
  exit 1
fi

# ---- 2. fresh, isolated venv (ignore the image's torch 2.8) ------------------
# Use the image's python3 to build the venv, but install our OWN pins into it.
# Prefer a 3.10/3.11 interpreter: the RunPod base image's default python3 is
# 3.12, which can't build the pinned stack (numpy 1.26.4 wheels + trl 0.9.6
# target 3.8-3.11). Fall back to python3 only if no 3.10/3.11 is present.
if command -v python3.11 >/dev/null 2>&1; then
  PYBIN="$(command -v python3.11)"
elif command -v python3.10 >/dev/null 2>&1; then
  PYBIN="$(command -v python3.10)"
else
  PYBIN="$(command -v python3)"
fi
echo "--- base interpreter: ${PYBIN} ($(${PYBIN} --version 2>&1)) ---"
# trl 0.9.6 / the pinned stack target py3.8-3.11; warn if the base is 3.12+.
PYVER="$(${PYBIN} -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "${PYVER}" in
  3.8|3.9|3.10|3.11) : ;;
  *) echo "WARN: base python is ${PYVER}; the pinned stack was validated on"
     echo "      3.8-3.11. If imports fail below, install python3.10 and point"
     echo "      PYBIN at it. Continuing for now." ;;
esac

if [[ -d "${VENV}" ]]; then
  echo "--- reusing existing venv at ${VENV} (delete it to force a clean build) ---"
else
  echo "--- creating venv ${VENV} ---"
  "${PYBIN}" -m venv "${VENV}"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install --upgrade pip wheel setuptools >/dev/null

# ---- 3. install the EXACT pins ----------------------------------------------
# Order matters: numpy<2 and the CUDA torch build first, then the HF stack,
# then the trl deps pip is known to miss on this project (rich, tyro).
echo "--- installing numpy==${PY_NUMPY} ---"
pip install "numpy==${PY_NUMPY}"

echo "--- installing torch==${PY_TORCH} (CUDA 12.1 build) ---"
pip install "torch==${PY_TORCH}" --index-url "${TORCH_INDEX}"

echo "--- installing transformers / trl / peft / accelerate ---"
pip install \
  "transformers==${PY_TRANSFORMERS}" \
  "trl==${PY_TRL}" \
  "peft==${PY_PEFT}" \
  "accelerate" \
  "datasets" \
  "rich" "tyro"          # trl 0.9.6 runtime deps pip misses on this project

# oracle models (HHEM + DeBERTa-MNLI) load through transformers; sentencepiece
# and protobuf are needed by some tokenizers, and pytest for the on-pod suite.
pip install "sentencepiece" "protobuf" "pytest"

# RunPod's image sets HF_HUB_ENABLE_HF_TRANSFER=1; without this package the
# very first model download aborts. Install it so downloads just work.
pip install "hf_transfer"

# ---- 4. HARD verification: versions + GPU-visible torch + imports -----------
echo
echo "--- verifying the stack (this gates everything) ---"
python - <<PYEOF
import sys

def need(mod, want):
    got = mod.__version__
    ok = got.split("+")[0] == want           # ignore +cu121 build suffix
    print("  %-14s %-10s (want %s) %s"
          % (mod.__name__, got, want, "OK" if ok else "*** MISMATCH ***"))
    return ok

import numpy, torch, transformers, trl, peft
ok = True
ok &= need(numpy, "${PY_NUMPY}")
ok &= need(torch, "${PY_TORCH}")
ok &= need(transformers, "${PY_TRANSFORMERS}")
ok &= need(trl, "${PY_TRL}")
ok &= need(peft, "${PY_PEFT}")

# GPU must be visible to torch (the whole point of renting the A100)
cuda = torch.cuda.is_available()
print("  torch.cuda.is_available():", cuda)
if cuda:
    print("  device:", torch.cuda.get_device_name(0))
else:
    print("  *** torch cannot see the GPU — wrong torch build or driver ***")
ok &= cuda

# the project modules must import against this stack
sys.path.insert(0, "${CODE_DIR}")
import importlib
for m in ("sft_trainer", "eval_harness", "cloud_runner"):
    try:
        importlib.import_module(m)
        print("  import %-14s OK" % m)
    except Exception as e:
        print("  import %-14s *** FAILED: %s ***" % (m, e))
        ok = False

if not ok:
    print("\nSTACK VERIFICATION FAILED — do NOT run any paid job.", file=sys.stderr)
    sys.exit(1)
print("\nstack verification passed.")
PYEOF

# ---- 5. quick on-pod pytest (optional but cheap; no GPU spend risk) ----------
echo
echo "--- running the fast unit suite on the pod (sanity, ~seconds) ---"
cd "${CODE_DIR}"
# cloud_runner + calibration tests are CPU/stdlib and quick; the trl-heavy
# suites will also run now that the stack is present.
if python -m pytest -q test_cloud_runner.py test_calibration_set.py 2>/dev/null; then
  echo "  fast suite OK"
else
  echo "  WARN: fast suite had failures — inspect before running paid jobs."
fi

echo
echo "==============================================================="
echo " SETUP OK"
echo "==============================================================="
echo " Every shell that runs jobs must first activate the env:"
echo "     source ${VENV}/bin/activate"
echo
echo " Then the cloud smoke test (first real spend, ~\$15-30). From the pod,"
echo " the simplest path is the LOCAL provider (you are already on the box):"
echo
echo "     cd ${CODE_DIR}"
echo "     python cloud_runner.py --smoke \\"
echo "         --provider local \\"
echo "         --price-per-hour 1.49 \\"
echo "         --device auto \\"
echo "         --b-coefs 2.0 --seeds 0 \\"
echo "         --max-dollars 30 \\"
echo "         --remote-cwd ${CODE_DIR} \\"
echo "         --ledger runs/smoke_campaign.json"
echo
echo " That runs ONE tiny SFT + one A/B/C/eval each on pythia-70m to exercise"
echo " every real path. Watch for '[runner] completed'. Then STOP THE POD"
echo " yourself from the RunPod console to end billing."
echo "==============================================================="
