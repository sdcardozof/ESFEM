#!/usr/bin/env bash
# Show progress of a running Meinhardt_v3.py simulation.
#
# Usage:
#   scripts/progress.sh [output_dir] [total_steps]
#   watch -n 10 scripts/progress.sh Meinhardt3V/exp17_T50 50000   # live, refresh every 10 s
#
# Progress is read from Lamb.dat (one line per step). Python buffers file
# output, so the count can lag the true step by a few hundred steps.

dir="${1:-Meinhardt3V/exp17_T50}"
total="${2:-50000}"
dt=0.001

cd "$(dirname "$0")/.." || exit 1
f="$dir/Lamb.dat"
[[ -f "$f" ]] || { echo "No $f yet"; exit 1; }

steps=$(( $(wc -l < "$f") - 1 ))
start=$(stat -c %W "$f"); [[ "$start" -gt 0 ]] || start=$(stat -c %Y "$dir")
now=$(date +%s); elapsed=$(( now - start ))
lambda=$(tail -1 "$f" | awk '{printf "%.4f", $2}')
area=$(tail -1 "$dir/Area.dat" 2>/dev/null | awk '{printf "%.6f", $2}')

if [[ -f "$dir/simulation_log.txt" ]]; then
  state="FINISHED: $(grep 'Stop Criteria' "$dir/simulation_log.txt" | cut -d: -f2-)"
elif systemctl --user is-active --quiet exp17-T50 2>/dev/null || pgrep -f Meinhardt_v3.py > /dev/null; then
  state="running"
else
  state="NOT RUNNING (stopped before finishing)"
fi

awk -v s="$steps" -v n="$total" -v dt="$dt" -v e="$elapsed" -v lam="$lambda" -v A="$area" -v st="$state" 'BEGIN {
  pct = 100 * s / n; rate = (e > 0) ? s / e : 0
  eta = (rate > 0) ? (n - s) / rate : 0
  printf "Status : %s\n", st
  printf "Step   : %d / %d  (t = %.2f of %.0f, %.1f%%)\n", s, n, s*dt, n*dt, pct
  printf "Speed  : %.0f steps/s   elapsed %dm%02ds   ETA %dm%02ds\n", rate, e/60, e%60, eta/60, eta%60
  printf "Area   : %s   lambda: %s\n", A, lam
}'
