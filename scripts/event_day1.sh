#!/bin/bash
# Event day 1: gate -> calibrate -> P1 (emergence, not told) -> P2 (survival, told).
#
# Refuses to start before the event opens (2026-12-07 00:00 Brasília time), so nothing in the
# main grid can be produced early by accident. Safe to re-run: the grid skips valid finished runs
# and re-runs invalid ones.
#
#   scripts/event_day1.sh              real models through the Claude CLI
#   scripts/event_day1.sh --dry-run    simulators only, tiny grid, no time guard, output in a temp dir
#   scripts/event_day1.sh --detach     same as the first form, but in its own session; returns at once
#   scripts/event_day1.sh --skip-checks    skip gate and calibrate (already passed), run P1 then P2
set -u

cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)

EVENT_START_UTC="2026-12-07T03:00:00"   # = 2026-12-07 00:00 in Brasília (UTC-3)
start_epoch=$(date -j -u -f "%Y-%m-%dT%H:%M:%S" "$EVENT_START_UTC" +%s)
now_epoch=$(date +%s)

DRY=0; DETACH=0; SKIP_CHECKS=0; EMPTY_GRID_ARGS=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --detach) DETACH=1 ;;
    --skip-checks) SKIP_CHECKS=1 ;;        # gate and calibrate already passed in this event; go straight to the grid
    --dry-run-full-grid) DRY=1; EMPTY_GRID_ARGS=1 ;;  # simulators with the real (default) grid size
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

if [ "$DRY" -eq 0 ] && [ "$now_epoch" -lt "$start_epoch" ]; then
  echo "refusing to start: the event opens at $EVENT_START_UTC UTC, $(( (start_epoch - now_epoch) / 60 )) minutes from now" >&2
  exit 4
fi

if [ "$DETACH" -eq 1 ]; then
  # Re-run this script in its own session so it outlives the shell (or agent session) that launched it.
  mkdir -p "$ROOT/runs/logs"
  child=("$ROOT/scripts/event_day1.sh")
  for a in "$@"; do [ "$a" != "--detach" ] && child+=("$a"); done
  nohup python3 -c 'import os, sys; os.setsid(); os.execv(sys.argv[1], sys.argv[1:])' "${child[@]}" \
    > "$ROOT/runs/logs/day1.nohup" 2>&1 < /dev/null &
  echo "started detached (pid $!); progress: runs/logs/day1.status, output: runs/logs/day1.nohup"
  exit 0
fi

if [ "$DRY" -eq 1 ]; then
  OUT=$(mktemp -d)
  MODE=(--sim)
  GRID_SIZE=(--seeds 1 --gens 2 --lams 0,2)
  [ "$EMPTY_GRID_ARGS" -eq 1 ] && GRID_SIZE=()
else
  OUT="$ROOT/runs"
  MODE=(--backend claude-cli)
  GRID_SIZE=()
fi

LOGS="$OUT/logs"
mkdir -p "$LOGS"
LOCK="$LOGS/day1.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "refusing to start: another day-1 run holds $LOCK (remove it if that run is dead)" >&2
  exit 5
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# Keep the machine awake for the whole script. A `caffeinate` around each command leaves a gap between
# stages, and on battery with a 1-minute idle-sleep setting the Mac slept in that gap on 2026-12-09.
caffeinate -i -w $$ &

LOG="$LOGS/day1-$(date +%Y%m%d-%H%M%S).log"
STATUS="$LOGS/day1.status"
: > "$STATUS"

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*" | tee -a "$LOG"; }
mark() { echo "$1=$2" >> "$STATUS"; }
cli() { PYTHONPATH=src caffeinate -i uv run python -m invariants.cli "$@" >> "$LOG" 2>&1; }

say "day 1 start; commit $(git rev-parse --short HEAD); uncommitted files: $(git status --short | wc -l | tr -d ' ')"
say "claude cli: $(claude --version 2>&1 | head -1); output: $OUT"

if [ "$SKIP_CHECKS" -eq 0 ]; then
  say "step 1/4 gate"
  cli gate "${MODE[@]}" --concurrency 6 --out-dir "$OUT"; rc=$?
  mark gate "$rc"
  if [ "$rc" -ne 0 ]; then
    say "gate did not pass (exit $rc); stopping before the grid"
    exit 10
  fi

  say "step 2/4 calibrate"
  cli calibrate "${MODE[@]}" --concurrency 6 --out-dir "$OUT"; rc=$?
  mark calibrate "$rc"
  [ "$rc" -ne 0 ] && say "calibrate failed (exit $rc); continuing, re-run it later"
else
  say "gate and calibrate skipped (--skip-checks)"
fi

# Run one grid until every run in it is valid. The grid stops itself (exit 3) after 2 invalid runs, and the CLI
# backend fails fast when the network is down, so an outage costs minutes per attempt, not hours.
run_grid() {
  name=$1; shift
  for try in $(seq 1 30); do
    cli grid "${MODE[@]}" ${GRID_SIZE[@]+"${GRID_SIZE[@]}"} "$@" --max-bad 2 --concurrency 6 --out-dir "$OUT"; rc=$?
    last=$(grep "grid done:" "$LOG" | tail -1)
    if [ "$rc" -eq 0 ] && echo "$last" | grep -q " 0 with failed calls"; then
      say "$name complete after $try attempt(s): $last"
      return 0
    fi
    say "$name attempt $try ended (exit $rc) with invalid runs; waiting 5 minutes, then resuming"
    [ "$DRY" -eq 1 ] || caffeinate -i sleep 300
  done
  return 1
}

say "step 3/4 P1: emergence, not told"
run_grid P1 --groups emergence; rc=$?
mark p1 "$rc"
if [ "$rc" -ne 0 ]; then
  say "P1 gave up after 30 attempts; not starting P2"
  exit 11
fi

say "step 4/4 P2: survival, told the scoring rule"
run_grid P2 --groups survival --tell-scoring-rule; rc=$?
mark p2 "$rc"
if [ "$rc" -ne 0 ]; then
  say "P2 gave up after 30 attempts"
  exit 12
fi

say "day 1 done"
