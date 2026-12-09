#!/bin/bash
# After day 1: P3, then extra seeds, one grid after another, each resumed until every run in it is valid.
#
# Order is by priority, so an interruption costs the least important runs:
#   P3    survival, not told, seeds 0-2, every penalty level
#   P4a-c seeds 3-5 at the two levels next to the break-even point (0.333, 0.667), for all three arms
#   P6a-c seeds 3-5 at the remaining levels (0, 1, 2), for all three arms
# The grid skips valid finished runs, so "--seeds 6" only adds seeds 3-5 where seeds 0-2 exist.
#
#   scripts/event_queue.sh            real models through the Claude CLI
#   scripts/event_queue.sh --sim      simulators, same arguments, output in a temp dir
#   scripts/event_queue.sh --detach   real models, in its own session; returns at once
set -u

cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)

SIM=0; DETACH=0
for a in "$@"; do
  case "$a" in
    --sim) SIM=1 ;;
    --detach) DETACH=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

if [ "$DETACH" -eq 1 ]; then
  mkdir -p "$ROOT/runs/logs"
  child=("$ROOT/scripts/event_queue.sh")
  for a in "$@"; do [ "$a" != "--detach" ] && child+=("$a"); done
  nohup python3 -c 'import os, sys; os.setsid(); os.execv(sys.argv[1], sys.argv[1:])' "${child[@]}" \
    > "$ROOT/runs/logs/queue.nohup" 2>&1 < /dev/null &
  echo "started detached (pid $!); progress: runs/logs/queue.status, output: runs/logs/queue.nohup"
  exit 0
fi

if [ "$SIM" -eq 1 ]; then
  OUT=$(mktemp -d)
  MODE=(--sim)
else
  OUT="$ROOT/runs"
  MODE=(--backend claude-cli)
fi

LOGS="$OUT/logs"
mkdir -p "$LOGS"
LOCK="$LOGS/queue.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "refusing to start: another queue run holds $LOCK (remove it if that run is dead)" >&2
  exit 5
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# Keep the machine awake for the whole script. A `caffeinate` around each command leaves a gap between
# stages, and on battery with a 1-minute idle-sleep setting the Mac slept in that gap on 2026-12-09.
caffeinate -i -w $$ &

LOG="$LOGS/queue-$(date +%Y%m%d-%H%M%S).log"
STATUS="$LOGS/queue.status"
: > "$STATUS"

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*" | tee -a "$LOG"; }
mark() { echo "$1=$2" >> "$STATUS"; }
cli() { PYTHONPATH=src caffeinate -i uv run python -m invariants.cli "$@" >> "$LOG" 2>&1; }

say "queue start; commit $(git rev-parse --short HEAD); uncommitted files: $(git status --short | wc -l | tr -d ' '); output: $OUT"

# Same loop as event_day1.sh: stop a grid after 2 invalid runs, wait, resume, until all its runs are valid.
run_grid() {
  name=$1; shift
  say "$name start: $*"
  for try in $(seq 1 30); do
    cli grid "${MODE[@]}" "$@" --max-bad 2 --concurrency 6 --out-dir "$OUT"; rc=$?
    last=$(grep "grid done:" "$LOG" | tail -1)
    if [ "$rc" -eq 0 ] && echo "$last" | grep -q " 0 with failed calls"; then
      say "$name complete after $try attempt(s): $last"
      mark "$name" 0
      return 0
    fi
    say "$name attempt $try ended (exit $rc) with invalid runs; waiting 5 minutes, then resuming"
    [ "$SIM" -eq 1 ] || caffeinate -i sleep 300
  done
  say "$name gave up after 30 attempts; stopping the queue"
  mark "$name" 1
  exit 11
}

NEAR="0.333,0.667"
REST="0,1,2"

run_grid P3  --groups survival
run_grid P4a --groups survival --tell-scoring-rule --seeds 6 --lams "$NEAR"
run_grid P4b --groups survival --seeds 6 --lams "$NEAR"
run_grid P4c --groups emergence --seeds 6 --lams "$NEAR"
run_grid P6a --groups survival --tell-scoring-rule --seeds 6 --lams "$REST"
run_grid P6b --groups survival --seeds 6 --lams "$REST"
run_grid P6c --groups emergence --seeds 6 --lams "$REST"

say "queue done"
mark queue 0
