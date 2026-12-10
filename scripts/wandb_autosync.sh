#!/bin/bash
#
# Push offline W&B runs to the dashboard while SigmaDock training is still live.
#
# Why this exists: compute nodes have no route to the W&B host, so slurm/train.sh
# runs with WANDB_MODE=offline and everything lands on disk. Nothing appears on
# the dashboard until someone syncs from the LOGIN NODE. For a ~9-day run that
# means a dark dashboard unless this runs on a timer.
#
# !! THE CAMPUS FIREWALL BLOCKS THE W&B HOST BY SNI -- measured 2026-12-10. !!
# !! WORKAROUND IN PLACE: an ssh -R tunnel. See PROXY below. Cron works only !!
# !! while that tunnel is up.                                                !!
# From a cron shell, with no tunnel:
#     TCP 443 to api.forge.coreweave.com (34.8.250.101)       OPEN
#     TLSv1.3 Client hello  ->  "Connection reset by peer"    (curl rc=35)
#     openssl s_client      ->  "Cipher is (NONE)", no handshake
#     https://pypi.org/     ->  HTTP 200                      (control: net is fine)
# So it is not a missing network and not a wandb bug: a middlebox reads the
# hostname out of the TLS Client Hello and kills that destination. wandb's
# retry loop reports this as 21x "connection reset / failed to init run".
#
# The permanent fix is still to ask the cluster admin to allow outbound 443 to
# api.forge.coreweave.com (also api-shared.wandb.ai, 34.8.250.101); then the
# tunnel becomes unnecessary and nothing here needs changing. To enable a timer
# (works today THROUGH THE TUNNEL, and later without it):
#   crontab -l 2>/dev/null | grep -v wandb_autosync > /tmp/ct; \
#   echo "0 */2 * * * /data/users/xiaoyu/workspace/sigmadock-fork/scripts/wandb_autosync.sh" >> /tmp/ct; \
#   crontab /tmp/ct
# Remove:
#   crontab -l | grep -v wandb_autosync | crontab -
#
# DIRECT egress to W&B fails from EVERY shell on this cluster -- login node and
# cron alike, verified 2026-12-10 across four runs, each burning all 21 retries
# and ending in "connection reset by peer". Two earlier versions of this comment
# were wrong about that in opposite directions; the measurements above are what
# settled it.
#
# What makes it work anyway is the user's own reverse tunnel, opened from their
# laptop:
#     ssh -N -R 38080:127.0.0.1:8888 -o ExitOnForwardFailure=yes \
#         -o ServerAliveInterval=60 xiaoyu@hpc-login.csusm.edu
# That publishes an HTTP proxy on the login node at 127.0.0.1:38080, forwarded
# to a proxy listening on 127.0.0.1:8888 on the laptop. Requests through it
# leave from the LAPTOP, so the campus middlebox never sees the W&B hostname.
# Measured 2026-12-10 against https://api.forge.coreweave.com/ :
#     direct          -> http 000, "Recv failure: Connection reset by peer"
#     via the tunnel  -> http 404, TLS established in 0.157s   (404 = the root
#                        path has no handler; the handshake is what matters)
# The authenticated GraphQL API works through it too, and a sync over it moved
# the server from lastHistoryStep 403 to 1231.
#
# ---------------------------------------------------------------------------
# THREE THINGS THAT ARE NOT OBVIOUS, ALL LEARNED THE HARD WAY (2026-12-10):
#
# 1. NEVER sync the live run directory directly. Training appends to the .wandb
#    file continuously, so a sync that reads it mid-record dies with
#    "incomplete transaction log: transactionlog: error reading: unexpected EOF"
#    and uploads nothing. We copy to a snapshot first and sync the copy.
#
# 2. `wandb sync` EXITS 0 EVEN WHEN IT UPLOADED NOTHING. A failed run-init, a
#    torn read and a clean sync all return 0 and all print "Finished syncing".
#    Trusting the exit code gives a green log and a frozen dashboard, which is
#    the worst of both. We grep the per-sync debug log for hard errors instead.
#
# 3. The server INGESTS ASYNCHRONOUSLY. Querying lastHistoryStep right after a
#    sync shows the OLD value for a while, which looks exactly like failure.
#    Do not "verify" immediately -- this script records the server position each
#    tick and compares against the PREVIOUS tick, which is lag-tolerant.
#
# The snapshot keeps wandb's .synced/.syncstate markers between ticks, so each
# sync sends only new records and updates the same run id (stable URL).
# ---------------------------------------------------------------------------
set -uo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/users/xiaoyu/workspace/sigmadock-fork}"
CONDA_SH="${CONDA_SH:-/home/xiaoyu/miniforge3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-sigmadock}"
# scripts/train.py hardcodes entity="sigma-dock", which this account cannot write
# to; override to the account's own entity.
export WANDB_ENTITY_OVERRIDE="${WANDB_ENTITY_OVERRIDE:-csusm}"
export WANDB_PROJECT_OVERRIDE="${WANDB_PROJECT_OVERRIDE:-SigmaDock}"
STALE_HOURS="${STALE_HOURS:-24}"        # run untouched this long = finished; stop re-syncing
SNAP_DIR="${SNAP_DIR:-${PROJECT_DIR}/logs/wandb_snapshots}"
LOG="${LOG:-${PROJECT_DIR}/logs/wandb_autosync.log}"
LOCK="${LOCK:-${PROJECT_DIR}/logs/.wandb_autosync.lock}"

cd "${PROJECT_DIR}" || exit 1
mkdir -p "$(dirname "${LOG}")" "${SNAP_DIR}"

exec 9>"${LOCK}" || exit 1
flock -n 9 || { echo "$(date -Is) another sync holds the lock, skipping" >> "${LOG}"; exit 0; }

log() { echo "$(date -Is) $*" >> "${LOG}"; }

if [[ -f "${PROJECT_DIR}/.env" ]]; then set -a; . "${PROJECT_DIR}/.env"; set +a; fi
if [[ -z "${WANDB_API_KEY:-}" ]]; then
  log "ERROR: WANDB_API_KEY not set (expected in ${PROJECT_DIR}/.env) -- nothing synced"; exit 1
fi

# ---------------------------------------------------------------------------
# PREFLIGHT: one TLS handshake before committing to a long sync.
#
# Without this, a blocked host costs 21 minutes of nothing: wandb retries the
# GraphQL endpoint 21 times at one per minute and only then reports "giving up
# after 21 attempt(s)". Measured 2026-12-10: 09:24:58 -> 09:41:06, 21 identical
# "connection reset by peer" errors. A single handshake proves the same thing
# in well under a second, because the firewall resets the connection as soon as
# it has read the hostname out of the TLS Client Hello.
#
# The CONTROL probe matters as much as the W&B one. "W&B is blocked" and "this
# shell has no network at all" look identical from the W&B probe alone, and
# mistaking the second for the first sent the original diagnosis down a long
# wrong path. They need different fixes, so the script names which one it saw.
#
# A non-2xx HTTP reply counts as SUCCESS here: 403 or 404 still means the TLS
# handshake completed, which is the only thing being tested. Set PREFLIGHT=0 to
# skip (curl missing, or to force an attempt anyway).
# ---------------------------------------------------------------------------
PREFLIGHT="${PREFLIGHT:-1}"
PREFLIGHT_TIMEOUT="${PREFLIGHT_TIMEOUT:-6}"
WANDB_HOST="${WANDB_HOST:-$(sed -E 's#^https?://##; s#/.*##' <<< "${WANDB_BASE_URL:-https://api.forge.coreweave.com}")}"
CONTROL_URL="${CONTROL_URL:-https://pypi.org/}"
# PROXY: the login-node end of the laptop's `ssh -R 38080:127.0.0.1:8888`.
# Used ONLY if the direct probe fails, so this script needs no editing once
# the firewall rule lands. Set WANDB_PROXY="" to disable the fallback.
WANDB_PROXY="${WANDB_PROXY-http://127.0.0.1:38080}"

curl_rc_meaning() {
  case "$1" in
    6)  echo "DNS: could not resolve host" ;;
    7)  echo "TCP: could not connect" ;;
    28) echo "timed out after ${PREFLIGHT_TIMEOUT}s" ;;
    35) echo "TLS handshake refused/reset -- the SNI-block signature" ;;
    *)  echo "curl error ${1}" ;;
  esac
}

probe() {  # $1 = proxy URL or empty for direct; echoes "rc<TAB>message"
  local out rc
  if [[ -n "$1" ]]; then
    out=$(https_proxy="$1" http_proxy="$1" curl -sS --max-time "${PREFLIGHT_TIMEOUT}" \
            -o /dev/null "https://${WANDB_HOST}/" 2>&1); rc=$?
  else
    out=$(env -u https_proxy -u http_proxy -u HTTPS_PROXY -u HTTP_PROXY \
            curl -sS --max-time "${PREFLIGHT_TIMEOUT}" -o /dev/null "https://${WANDB_HOST}/" 2>&1); rc=$?
  fi
  printf '%s\t%s' "${rc}" "${out}"
}

if [[ "${PREFLIGHT}" == "1" ]] && command -v curl >/dev/null 2>&1; then
  IFS=$'\t' read -r wb_rc wb_err <<< "$(probe "")"
  if (( wb_rc == 0 )); then
    log "PREFLIGHT OK: ${WANDB_HOST} reachable directly (no proxy needed)"
  else
    # Direct is blocked. Try the reverse tunnel before giving up.
    IFS=$'\t' read -r px_rc px_err <<< "$(probe "${WANDB_PROXY}")"
    if (( px_rc == 0 )); then
      export https_proxy="${WANDB_PROXY}" http_proxy="${WANDB_PROXY}"
      export HTTPS_PROXY="${WANDB_PROXY}" HTTP_PROXY="${WANDB_PROXY}"
      log "PREFLIGHT OK: direct blocked (rc=${wb_rc}), using tunnel ${WANDB_PROXY}"
    else
      curl -sS --max-time "${PREFLIGHT_TIMEOUT}" -o /dev/null "${CONTROL_URL}" >/dev/null 2>&1; ct_rc=$?
      log "PREFLIGHT FAIL: ${WANDB_HOST} direct rc=${wb_rc} ($(curl_rc_meaning "${wb_rc}")) -- ${wb_err}"
      log "  tunnel ${WANDB_PROXY} rc=${px_rc} ($(curl_rc_meaning "${px_rc}")) -- ${px_err}"
      if (( ct_rc == 0 )); then
        log "  control ${CONTROL_URL} rc=0 -> this shell HAS network; W&B is blocked and the tunnel is down."
        log "  Restart it from the LAPTOP (not here):"
        log "    ssh -N -R 38080:127.0.0.1:8888 -o ExitOnForwardFailure=yes \\"
        log "        -o ServerAliveInterval=60 xiaoyu@hpc-login.csusm.edu"
        log "  (and make sure the laptop's own proxy is listening on 127.0.0.1:8888)."
        log "  Permanent fix: admin allows outbound 443 to ${WANDB_HOST}."
      else
        log "  control ${CONTROL_URL} rc=${ct_rc} ($(curl_rc_meaning "${ct_rc}")) -> this shell has NO network."
        log "  This is NOT the W&B block: check proxy/DNS/routing for this shell first."
      fi
      log "  Run data on disk is untouched; a later sync still sends every record."
      log "done: 0 ok, 0 skipped, 0 failed (preflight, no sync attempted)"
      exit 2
    fi
  fi
fi

# cron has no conda and a bare PATH.
# shellcheck disable=SC1090
source "${CONDA_SH}" || { log "ERROR: cannot source ${CONDA_SH}"; exit 1; }
conda activate "${CONDA_ENV}" || { log "ERROR: cannot activate ${CONDA_ENV}"; exit 1; }

# Find every offline run: train.sh restarts after a crash, and a restart can open
# a NEW run directory that a hardcoded path would miss for days.
mapfile -t RUNS < <(find experiments -type d -name 'offline-run-*' 2>/dev/null | sort)
(( ${#RUNS[@]} == 0 )) && { log "no offline runs under experiments/ -- nothing to do"; exit 0; }

ok=0; skip=0; bad=0
for run in "${RUNS[@]}"; do
  base=$(basename "${run}")
  wfile=$(find "${run}" -maxdepth 1 -name '*.wandb' | head -1)
  [[ -z "${wfile}" ]] && { log "SKIP ${base} (no .wandb yet)"; skip=$((skip+1)); continue; }

  age_h=$(( ( $(date +%s) - $(stat -c %Y "${wfile}") ) / 3600 ))
  if (( age_h >= STALE_HOURS )); then
    log "SKIP ${base} (idle ${age_h}h, treated as final)"; skip=$((skip+1)); continue
  fi

  # (1) snapshot, so we never read a file training is mid-write on.
  dest="${SNAP_DIR}/${base}"
  mkdir -p "${dest}"
  cp -f "${wfile}" "${dest}/.tmp.wandb" 2>/dev/null && mv -f "${dest}/.tmp.wandb" "${dest}/$(basename "${wfile}")"
  [[ -d "${run}/files" ]] && cp -rf "${run}/files" "${dest}/" 2>/dev/null

  started=$(date +%s)
  out=$(cd "${SNAP_DIR}/.." && timeout 1800 wandb sync \
          --entity "${WANDB_ENTITY_OVERRIDE}" --project "${WANDB_PROJECT_OVERRIDE}" \
          --include-synced --yes "wandb_snapshots/${base}" 2>&1)

  # (2) exit code is useless; read the debug log wandb wrote for THIS sync --
  # newest debug-sync log anywhere under logs/, modified since we started.
  dbg=$(find "${PROJECT_DIR}/logs" -name 'debug-sync.*.log' -newermt "@${started}" 2>/dev/null \
          | xargs -r ls -1t 2>/dev/null | head -1)
  hard_err=""
  if [[ -n "${dbg}" ]]; then
    hard_err=$(grep -oE 'unexpected EOF|failed to init run|giving up after [0-9]+ attempt' "${dbg}" 2>/dev/null | sort -u | tr '\n' ';')
  else
    hard_err="no debug log written (sync may not have run)"
  fi
  steps=$(grep -oE 'history steps [0-9]+-[0-9]+' <<< "${out}" | tail -1)

  if [[ -n "${hard_err}" ]]; then
    log "FAIL ${base} -- ${hard_err} (will retry next tick)"; bad=$((bad+1))
  else
    log "OK   ${base} ${steps:-(no new records)}"; ok=$((ok+1))
  fi
done

# (3) record server position; compare against the previous tick, not against now,
# because ingestion lags a sync by minutes.
python -I - "$@" <<'PY' >> "${LOG}" 2>&1 || true
import os, sys, datetime
try:
    import wandb
    api = wandb.Api(api_key=os.environ["WANDB_API_KEY"])
    ent = os.environ.get("WANDB_ENTITY_OVERRIDE", "csusm")
    proj = os.environ.get("WANDB_PROJECT_OVERRIDE", "SigmaDock")
    for r in api.runs(f"{ent}/{proj}"):
        print(f"{datetime.datetime.now().astimezone().isoformat(timespec='seconds')} "
              f"SERVER {r.id} state={r.state} lastHistoryStep={r.lastHistoryStep}")
except Exception as e:
    print(f"SERVER check failed: {type(e).__name__}: {e}")
PY

log "done: ${ok} ok, ${skip} skipped, ${bad} failed"
exit 0
