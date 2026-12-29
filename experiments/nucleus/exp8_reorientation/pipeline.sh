#!/bin/sh
# Run the study, then analyze and animate everything.
cd "$HOME/FEniCS" || exit 1
D=experiments/nucleus/exp8_reorientation
python3 scripts/run_study.py $D/config.yaml
python3 scripts/analyze_nucleus.py $D/config.yaml
python3 scripts/analyze_reorientation.py $D/config.yaml
for d in $D/*/; do [ -d "$d/snapshots" ] && python3 scripts/animate_nucleus.py "$d" & done; wait
python3 scripts/animate_nucleus.py --study $D/config.yaml
echo PIPELINE DONE
