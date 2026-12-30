#!/bin/sh
# No-flow reference ensemble: Meinhardt_v3 with the FSI cell's mesh size (h = 0.03), T = 15.
cd "$HOME/FEniCS"
for n in 42 1 2 3 4 5; do
  PYTHONPATH=experiments/fsi_precice/noflow/params MEINHARDT_PARAMS=p_seed$n OMP_NUM_THREADS=1 \
    python3 Meinhardt_v3.py > experiments/fsi_precice/noflow/log.seed$n 2>&1 &
done
wait
echo NOFLOW DONE
