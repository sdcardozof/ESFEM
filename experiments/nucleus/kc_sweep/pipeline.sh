#!/bin/sh
# Wait for the first pass, run the added runs, then analyze and animate everything.
cd "$HOME/FEniCS" || exit 1
C=experiments/nucleus/kc_sweep/config.yaml
while systemctl --user is-active --quiet study-nucleus; do sleep 10; done
python3 scripts/run_study.py $C
python3 scripts/analyze_nucleus.py $C
for d in experiments/nucleus/kc_sweep/kc*/; do python3 scripts/animate_nucleus.py "$d" & done; wait
python3 scripts/animate_nucleus.py --study $C
echo PIPELINE DONE
