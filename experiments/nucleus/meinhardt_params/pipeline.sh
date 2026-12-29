#!/bin/sh
# Run the study, then analyze and animate everything.
cd "$HOME/FEniCS" || exit 1
C=experiments/nucleus/meinhardt_params/config.yaml
python3 scripts/run_study.py $C
python3 scripts/analyze_nucleus.py $C
for d in experiments/nucleus/meinhardt_params/exp*/; do python3 scripts/animate_nucleus.py "$d" & done; wait
python3 scripts/animate_nucleus.py --study $C
echo PIPELINE DONE
