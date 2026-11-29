#!/usr/bin/env bash
# =============================================================================
# sync_from_pod.sh — pull campaign artifacts off the RunPod pod to the Mac
#
# WHY: a RunPod pod's disk is EPHEMERAL. When you stop/terminate the box, the
# checkpoints, ledger, eval frontier, and logs are gone. Run this BEFORE you
# stop the pod, so everything the campaign produced lands somewhere permanent.
#
# It only READS from the pod and WRITES to your Mac (rsync pull). It does not
# provision, spend, delete anything on the pod, or stop the box — you do that
# yourself from the RunPod console once this reports OK.
#
# USAGE (run on your MAC, not the pod):
#   bash sync_from_pod.sh <user@pod-ssh-addr> [ssh_port] [ssh_key]
#
# Examples:
#   bash sync_from_pod.sh root@213.181.x.x
#   bash sync_from_pod.sh root@213.181.x.x 22012 ~/.ssh/id_ed25519
#
# RunPod usually gives an SSH string like:
#   ssh root@213.181.x.x -p 22012 -i ~/.ssh/id_ed25519
# → host = root@213.181.x.x, port = 22012, key = ~/.ssh/id_ed25519
# =============================================================================

set -euo pipefail

HOST="${1:-}"
PORT="${2:-22}"
KEY="${3:-}"

if [[ -z "${HOST}" ]]; then
  echo "usage: bash sync_from_pod.sh <user@pod-ssh-addr> [ssh_port] [ssh_key]" >&2
  exit 1
fi

# --- where things live --------------------------------------------------------
# Remote: the runs/ dir under stage1_core on the pod (adjust if you copied
# stage1_core somewhere other than ~ ).
REMOTE_CODE="${REMOTE_CODE:-stage1_core}"
REMOTE_RUNS="${REMOTE_CODE}/runs"

# Local: a timestamped folder inside the Phase1_Protocol tree so nothing is
# ever overwritten and every pull is a distinct, dated snapshot.
LOCAL_BASE="${LOCAL_BASE:-/Users/Danny2/Documents/AI Learning/Phase1_Protocol/pod_pulls}"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOCAL_DEST="${LOCAL_BASE}/${STAMP}"

# --- build the ssh transport rsync will use -----------------------------------
SSH_CMD="ssh -p ${PORT} -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
if [[ -n "${KEY}" ]]; then
  SSH_CMD="${SSH_CMD} -i ${KEY}"
fi

echo "==============================================================="
echo " pulling pod artifacts"
echo "   from : ${HOST}:${REMOTE_RUNS}/"
echo "   to   : ${LOCAL_DEST}/"
echo "==============================================================="

# --- preflight: can we reach the box and does runs/ exist? --------------------
if ! ${SSH_CMD} "${HOST}" "test -d ${REMOTE_RUNS}"; then
  echo "FATAL: ${REMOTE_RUNS} not found on the pod (or SSH failed)." >&2
  echo "  - check the host/port/key match RunPod's SSH string" >&2
  echo "  - if you copied stage1_core elsewhere, set REMOTE_CODE, e.g.:" >&2
  echo "      REMOTE_CODE=~/work/stage1_core bash sync_from_pod.sh ${HOST} ${PORT}" >&2
  exit 1
fi

mkdir -p "${LOCAL_DEST}"

# --- the pull -----------------------------------------------------------------
# -a preserve structure/times, -z compress, --partial resume interrupted files,
# --progress per-file progress (NOT --info=progress2: that needs rsync >= 3.1,
# and the Mac's stock rsync/openrsync lacks it — field incident 2026-07-06:
# the unknown flag killed this script via set -e and the insurance sync
# silently never ran; the campaign artifacts sat only on the ephemeral pod).
# Merged model dirs are large; this may take a while on the pilot grid.
echo "--- rsync (this can take a while for full checkpoints) ---"
rsync -az --partial --progress \
  -e "${SSH_CMD}" \
  "${HOST}:${REMOTE_RUNS}/" "${LOCAL_DEST}/"

# --- summary + integrity read-back --------------------------------------------
echo
echo "--- pulled artifact tree (top levels) ---"
find "${LOCAL_DEST}" -maxdepth 2 -type d | sort | sed "s|${LOCAL_DEST}|runs|"

echo
echo "--- key files present? ---"
for want in \
  "campaign.json" \
  "smoke_campaign.json" \
  "eval/frontier.json" \
  "sft/result.json"; do
  # match anywhere under the pulled tree
  hit="$(find "${LOCAL_DEST}" -name "$(basename "${want}")" 2>/dev/null | head -1)"
  if [[ -n "${hit}" ]]; then
    echo "  found: ${hit#${LOCAL_DEST}/}"
  else
    echo "  (absent: ${want} — expected only if that stage ran)"
  fi
done

# count merged checkpoints (the expensive artifacts)
NMERGED="$(find "${LOCAL_DEST}" -type d -name merged 2>/dev/null | wc -l | tr -d ' ')"
echo
echo "  merged/ checkpoints pulled: ${NMERGED}"

echo
echo "==============================================================="
echo " SYNC OK — artifacts are on your Mac at:"
echo "   ${LOCAL_DEST}"
echo
echo " Verify the frontier/ledger look complete, THEN stop the pod from the"
echo " RunPod console to end billing. Nothing here stops the box for you."
echo "==============================================================="
