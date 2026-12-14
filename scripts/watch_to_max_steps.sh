#!/bin/bash
# Durable watch until the run reaches MAX_STEPS (or dies). Detached: survives
# the session that started it. Appends one line per poll to WATCH_LOG and a
# FINAL block on any terminal outcome, then exits.
cd /home/xiaoyut1/workspace/sigmadock-fork
CK=experiments/sigmadock/0-12-05_22-18-51/checkpoints/periodic.ckpt
TLOG=logs/train_2gpu.log
WATCH=logs/watch_to_max_steps.log
TARGET=${TARGET:-336691}
POLL=${POLL:-600}

step() { timeout 300 .venv/bin/python -c "
import torch
print(torch.load('$CK', map_location='cpu', weights_only=False).get('global_step'))" 2>/dev/null | tail -1; }

say() { echo "$(date '+%m-%d %H:%M') $*" >> "$WATCH"; }

S0=$(step); T0=$(date +%s); LAST_S=$S0; LAST_T=$T0; i=0
say "START step=$S0 target=$TARGET pid=$$"
while :; do
  sleep "$POLL"; i=$((i+1))

  # --- terminal conditions ---
  if ! pgrep -f '[t]rain_resilient' >/dev/null 2>&1; then
    s=$(step)
    if grep -q "finished cleanly" "$TLOG" 2>/dev/null; then
      say "FINAL DONE wrapper exited cleanly at step=$s"
    elif grep -q "consecutive failures under" "$TLOG" 2>/dev/null; then
      say "FINAL FAILED wrapper gave up (crash-loop guard) at step=$s"
    else
      say "FINAL STOPPED wrapper gone at step=$s (no clean-finish marker)"
    fi
    exit 0
  fi

  # --- hourly: real step read + ETA ---
  if [ $((i % 6)) -eq 0 ]; then
    s=$(step); now=$(date +%s)
    if [ -n "$s" ] && [ "$s" -gt 0 ] 2>/dev/null; then
      d=$((s - LAST_S)); w=$((now - LAST_T))
      if [ "$d" -gt 0 ]; then
        rate=$(echo "scale=3; $w/$d" | bc)
        left=$((TARGET - s))
        eta=$(echo "scale=1; $left*$rate/3600" | bc)
        say "step=$s (+$d in ${w}s = ${rate}s/step) remaining=$left eta=${eta}h \
restarts=$(grep -c '^=== attempt' $TLOG) hung=$(grep -c '^=== HUNG' $TLOG) \
oom=$(wc -l < logs/oom_trace.jsonl) rej=$(grep -c 'fragments into' $TLOG)"
        [ "$s" -ge "$TARGET" ] && { say "FINAL REACHED target step=$s"; exit 0; }
      else
        say "WARN no step progress in ${w}s (step=$s) -- ckpt age $(( $(date +%s) - $(stat -c %Y $CK 2>/dev/null || echo 0) ))s"
      fi
      LAST_S=$s; LAST_T=$now
    else
      say "WARN could not read step from checkpoint"
    fi
  fi

  # --- between hourly reads: cheap liveness + new-failure alerts ---
  age=$(( $(date +%s) - $(stat -c %Y "$CK" 2>/dev/null || echo 0) ))
  [ "$age" -gt 1800 ] && say "ALERT checkpoint stale ${age}s"
  nh=$(grep -c '^=== HUNG' "$TLOG" 2>/dev/null || echo 0)
  [ "$nh" -gt "${PREV_H:-$nh}" ] && say "ALERT new watchdog kill (total $nh)"
  PREV_H=$nh
done
