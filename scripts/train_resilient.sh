#!/bin/bash
# Auto-resuming SigmaDock training.
#
# WHY: a CUDA OOM kills the process at random step counts (18.5GB steady ->
# 46.7GB spike). Root cause NOT identified -- MAX_NUM_NEIGHBORS does not fix it,
# pocket size is bounded (max 2.7x median across all 19,158 entries) and giant
# ligands are filtered out by MAX_TORSIONAL_BONDS before they reach the model.
# Until it is understood, treat the crash like a preemption and resume.
#
# RESUME IS EXPLICIT, NOT "auto". Do not pass --resume_from_checkpoint auto:
# train.py:92 looks for checkpoints under args.exp_dir/"checkpoints"
# (= experiments/checkpoints/), but ModelCheckpoint writes them to
# experiments/<exp>/<seed>-<timestamp>/checkpoints/. "auto" therefore finds
# nothing and SILENTLY RESTARTS FROM STEP 0 on every crash. Passing the path
# explicitly also makes train.py derive EXP_DIR from it, so the run keeps its
# original directory instead of spawning a new timestamped one each restart.
#
# COST OF A CRASH: bounded by ckpt_every_n_steps (periodic*.ckpt), not by the
# validation cadence. The glob below picks whichever of last/periodic is newest.
#
# Usage: CUDA_VISIBLE_DEVICES=0 nohup bash scripts/train_resilient.sh > logs/train.log 2>&1 &
#        CUDA_VISIBLE_DEVICES=0,1 DEVICES=2 CONFIG=conf/training/local_2gpu_ddp.yaml \
#          nohup bash scripts/train_resilient.sh > logs/train_2gpu.log 2>&1 &
set -u
cd /home/xiaoyut1/workspace/sigmadock-fork
export PATH="$PWD/.venv/bin:$PATH"; export PYTHONWARNINGS=ignore
# Unbuffered: under nohup, stdout block-buffers and startup prints (the
# batch-size/world-size lines especially) only surface minutes later.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONFIG="${CONFIG:-conf/training/local_1gpu_safe.yaml}"
MAX_RESTARTS="${MAX_RESTARTS:-200}"
# A run that dies sooner than this never got going; see the crash-loop guard below.
MIN_HEALTHY_SECONDS="${MIN_HEALTHY_SECONDS:-600}"
MAX_FAST_FAILS="${MAX_FAST_FAILS:-3}"
# Dataloader parallelism. Measured at 10 workers: GPU mean util 21%, idle 42%
# of wall-clock while ~53 of 64 cores sat unused -- conformer generation (RDKit
# UFF) is the bottleneck, not the GPU. Affects throughput only, never gradients.
NUM_WORKERS="${NUM_WORKERS:-24}"
# Number of GPUs for this run. Must agree with CUDA_VISIBLE_DEVICES, and the
# config's batch_size is GLOBAL (config.py divides it by world_size), so
# changing DEVICES alone changes the per-device batch -- change the config too.
DEVICES="${DEVICES:-1}"
# Hang watchdog. A crash exits and is restarted below, but a DDP job can HANG
# instead: when one rank dies (e.g. the OOM) the survivor blocks in an NCCL
# collective and neither process exits, so this wrapper never sees an exit code.
# Observed on 2 GPUs: rank1 OOMed, rank0 spun at ~87% CPU in a busy-wait and the
# job sat dead with both GPUs held. The watchdog below turns that into a restart.
# Progress is measured by periodic*.ckpt mtime, so it only arms when
# ckpt_every_n_steps is enabled in the config.
# No checkpoint write for this long => hung. Must stay well above the LONGEST
# legitimate gap: training stops checkpointing during a dataset cache rebuild /
# validation. Measured legitimate gaps on this setup: 319s, 407s, 432s -- and
# growing, so 1200 left only a ~2.8x margin and 900 only ~2.1x. Keep this at
# roughly 3x the longest gap you have actually observed.
# This threshold only governs a hang with NO preceding OOM, which is rare; an
# OOM deadlock is caught far sooner by OOM_HANG_SECONDS, so raising this costs
# essentially nothing in recovery speed and removes the risk of killing a run
# that is merely rebuilding its cache.
HANG_SECONDS="${HANG_SECONDS:-1800}"
# Fast path. A deadlock that follows a CUDA OOM is unambiguous, so it does not
# need the conservative threshold above: waiting out HANG_SECONDS cost ~16min of
# every ~88min cycle (duty ~82%). Dropping to ~4min when a fresh OOM is in the
# log takes duty to ~94%, roughly 2 days off a 20-day run.
OOM_HANG_SECONDS="${OOM_HANG_SECONDS:-240}"
# Fallback startup allowance. Normally the watchdog arms as soon as THIS attempt
# writes its first checkpoint, which is far more precise than a fixed grace; this
# only matters if an attempt hangs before ever checkpointing.
HANG_GRACE="${HANG_GRACE:-1200}"
# Training log to scan for OOM tracebacks. Defaults to wherever this script's
# stdout points; the fast path disables itself if that is not a regular file.
TRAIN_LOG="${TRAIN_LOG:-$(readlink -f /proc/$$/fd/1 2>/dev/null || true)}"
[ -f "${TRAIN_LOG:-}" ] || TRAIN_LOG=""
HUNG_FLAG="logs/.hung_$$"

# Stop on STEPS, not epochs. This fork does 479 steps/epoch (19,158 samples /
# batch 5 / 8 accum), so the old --max_epochs 512 would have halted at 245,248
# steps -- just 75% of the released checkpoint's 326,144 -- because Lightning
# stops at whichever limit comes first. 336,691 steps needs 703 epochs; the
# ceiling below is deliberately slack so max_steps is what binds.
# (Upstream logged 637 steps/epoch, implying a ~1.33x larger train set than
#  pdbbind general+refined -- an unexplained fidelity gap, tracked separately.)
MAX_STEPS="${MAX_STEPS:-336691}"
MAX_EPOCHS="${MAX_EPOCHS:-800}"
fast_fails=0
EXP_GLOB="experiments/sigmadock/*/checkpoints/last.ckpt experiments/sigmadock/*/checkpoints/periodic*.ckpt"
RESTART_LOG="logs/restarts.log"

find_last_ckpt() { ls -t $EXP_GLOB 2>/dev/null | head -1; }

# Every descendant pid of $1, depth-first. Must be called while $1 is alive.
descendants() {
  local kid
  for kid in $(pgrep -P "$1" 2>/dev/null); do
    echo "$kid"
    descendants "$kid"
  done
}

# Block until no trainer process is left holding a GPU, so a restart cannot begin
# into memory the previous attempt never released. Bounded, then warns and
# proceeds -- a stuck sweep must not silently halt training forever.
wait_for_gpus_free() {
  local waited=0 left
  while [ "$waited" -lt 180 ]; do
    left=""
    for pid in $(pgrep -f "scripts/train.py" 2>/dev/null); do
      if grep -qs -- "--config $CONFIG" "/proc/$pid/cmdline" 2>/dev/null \
         || tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -qs -- "--config $CONFIG"; then
        left="$left $pid"
      fi
    done
    [ -z "$left" ] && return 0
    [ "$waited" -eq 0 ] && echo "=== waiting for stragglers to release GPUs:$left ===" | tee -a "$RESTART_LOG"
    kill -KILL $left 2>/dev/null
    sleep 10
    waited=$(( waited + 10 ))
  done
  echo "=== WARNING: trainer processes still alive after 180s:$left ===" | tee -a "$RESTART_LOG"
}

attempt=0
while [ "$attempt" -le "$MAX_RESTARTS" ]; do
  CKPT="$(find_last_ckpt)"
  if [ -n "$CKPT" ]; then
    echo "=== attempt $attempt  $(date -Is)  resuming from $CKPT ===" | tee -a "$RESTART_LOG"
    RESUME=(--resume_from_checkpoint "$CKPT")
  elif [ "$attempt" -gt 0 ]; then
    # A crash before the first validation leaves no checkpoint. Restarting would
    # silently redo step 0; say so loudly rather than loop forever making no progress.
    echo "=== attempt $attempt  $(date -Is)  WARNING: no checkpoint yet, restarting FROM SCRATCH ===" | tee -a "$RESTART_LOG"
    RESUME=()
  else
    echo "=== attempt 0  $(date -Is)  fresh start ===" | tee -a "$RESTART_LOG"
    RESUME=()
  fi

  started=$(date +%s)
  rm -f "$HUNG_FLAG"
  .venv/bin/python scripts/train.py \
    --config "$CONFIG" \
    --data_dir data --devices "$DEVICES" --num_workers "$NUM_WORKERS" \
    --max_steps "$MAX_STEPS" --max_epochs "$MAX_EPOCHS" --offline_run \
    "${RESUME[@]}" &
  TRAIN_PID=$!

  # --- hang watchdog (see HANG_SECONDS / OOM_HANG_SECONDS above) ---
  (
    armed=0; oom_at=0; log_off=0
    [ -n "$TRAIN_LOG" ] && log_off=$(stat -c %s "$TRAIN_LOG" 2>/dev/null || echo 0)
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
      now=$(date +%s)

      # Scan only the bytes added since the last poll, so this stays cheap on a
      # log that grows for weeks.
      if [ -n "$TRAIN_LOG" ]; then
        size=$(stat -c %s "$TRAIN_LOG" 2>/dev/null || echo 0)
        if [ "$size" -gt "$log_off" ]; then
          if tail -c "+$((log_off + 1))" "$TRAIN_LOG" 2>/dev/null \
               | grep -qa "OutOfMemoryError"; then
            oom_at=$now
          fi
          log_off=$size
        elif [ "$size" -lt "$log_off" ]; then
          log_off=$size   # log was truncated/rotated
        fi
      fi

      CKW="$(ls -t experiments/sigmadock/*/checkpoints/periodic*.ckpt 2>/dev/null | head -1)"
      ck_t=0; [ -n "$CKW" ] && ck_t=$(stat -c %Y "$CKW" 2>/dev/null || echo 0)

      # Arm once THIS attempt has checkpointed (precise), or as soon as it has
      # OOMed, or after HANG_GRACE (fallback for a hang with neither signal).
      #
      # The OOM clause closes a real gap: an attempt that dies BEFORE its first
      # checkpoint used to be unarmable, so it waited out the full HANG_GRACE
      # even though an OOM had already killed it. On 2026-12-08 that turned a
      # recoverable crash into a 7-hour silent outage -- every attempt burned
      # 1203s for zero progress, logging "OOM then no checkpoint write for
      # 1201s (limit 240s)": the limit was right, the ARMING was what stalled.
      #
      # Safe because a CUDA OOM always kills the rank in this stack (there is no
      # retry-on-OOM anywhere), so an OOM newer than the attempt start means the
      # attempt is already dead. REVISIT THIS IF ANYONE ADDS OOM-RETRY LOGIC.
      # A process that OOMs and then exits cleanly never reaches the kill: the
      # loop ends as soon as TRAIN_PID does.
      if [ "$armed" -eq 0 ]; then
        if [ "$ck_t" -gt "$started" ] || [ "$oom_at" -gt "$started" ] \
             || [ $(( now - started )) -ge "$HANG_GRACE" ]; then
          armed=1
        fi
      fi

      if [ "$armed" -eq 1 ]; then
        # Measure staleness from the newer of (last checkpoint, attempt start),
        # so a checkpoint left by a PREVIOUS attempt cannot look like progress.
        ref=$ck_t; [ "$ref" -lt "$started" ] && ref=$started
        # If this attempt never checkpointed but DID OOM, measure from the OOM
        # itself, so the deadline is a consistent "OOM_HANG_SECONDS to exit on
        # its own" rather than a countdown from the attempt start that a long
        # cache rebuild has already eaten.
        if [ "$ck_t" -lt "$started" ] && [ "$oom_at" -gt "$started" ]; then
          ref=$oom_at
        fi
        age=$(( now - ref ))
        threshold="$HANG_SECONDS"; why="no checkpoint write"
        if [ "$oom_at" -ge "$ref" ] && [ "$oom_at" -gt 0 ]; then
          threshold="$OOM_HANG_SECONDS"; why="OOM then no checkpoint write"
        fi
        if [ "$age" -ge "$threshold" ]; then
          echo "=== HUNG: $why for ${age}s (limit ${threshold}s) -- killing $(date -Is) ===" | tee -a "$RESTART_LOG"
          touch "$HUNG_FLAG"
          # Capture the WHOLE descendant tree while rank 0 is still alive: once it
          # dies, Lightning's rank>0 children are re-parented to init and pgrep -P
          # can no longer find them. Killing only direct children left 25 orphaned
          # rank-1 processes holding 42.8GB, and the next attempt started into an
          # occupied GPU.
          tree="$TRAIN_PID $(descendants "$TRAIN_PID")"
          kill -TERM $tree 2>/dev/null
          sleep 30
          # A deadlocked NCCL rank ignores SIGTERM -- escalate. This MUST finish,
          # so the main loop waits for this subshell rather than killing it.
          kill -KILL $tree 2>/dev/null
          break
        fi
      fi
      sleep 30
    done
  ) &
  WATCHDOG_PID=$!

  wait "$TRAIN_PID"
  rc=$?
  ran=$(( $(date +%s) - started ))

  # A watchdog kill shows up as SIGTERM/SIGKILL, which the human-interrupt check
  # below would mistake for a deliberate Ctrl-C. The flag disambiguates.
  if [ -f "$HUNG_FLAG" ]; then
    # Let the SIGKILL escalation above run to completion. Killing the watchdog
    # here (as this script used to) cut it off mid-sleep, so SIGTERM-resistant
    # ranks survived.
    wait "$WATCHDOG_PID" 2>/dev/null
    rm -f "$HUNG_FLAG"
    rc=1
  else
    kill "$WATCHDOG_PID" 2>/dev/null; wait "$WATCHDOG_PID" 2>/dev/null
  fi

  # Never start the next attempt while the previous one still holds GPU memory.
  wait_for_gpus_free

  if [ "$rc" -eq 0 ]; then
    echo "=== finished cleanly after $attempt restarts  $(date -Is) ===" | tee -a "$RESTART_LOG"
    exit 0
  fi
  if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then
    echo "=== interrupted (rc=$rc), not restarting  $(date -Is) ===" | tee -a "$RESTART_LOG"
    exit "$rc"
  fi
  # Guard against a crash-loop: a failure that happens before training can
  # even start (bad config, unreadable checkpoint) will repeat forever and
  # burn every restart while looking busy. Only transient mid-run failures
  # (OOM) are worth retrying, and those take minutes to occur.
  if [ "$ran" -lt "$MIN_HEALTHY_SECONDS" ]; then
    fast_fails=$((fast_fails + 1))
    echo "=== exit rc=$rc after only ${ran}s (fast failure $fast_fails/$MAX_FAST_FAILS) ===" | tee -a "$RESTART_LOG"
    if [ "$fast_fails" -ge "$MAX_FAST_FAILS" ]; then
      echo "=== $MAX_FAST_FAILS consecutive failures under ${MIN_HEALTHY_SECONDS}s -- this is not transient. Stopping. ===" | tee -a "$RESTART_LOG"
      exit 1
    fi
  else
    fast_fails=0
  fi
  attempt=$((attempt + 1))
  echo "=== exit rc=$rc after ${ran}s -> restart $attempt in 30s  $(date -Is) ===" | tee -a "$RESTART_LOG"
  sleep 30
done
echo "=== gave up after $MAX_RESTARTS restarts  $(date -Is) ===" | tee -a "$RESTART_LOG"
exit 1
