#!/bin/bash
# Run the coupled case: OpenFOAM fluid (pimpleFoam + preCICE adapter) and the FEniCSx cell.
# Usage: ./run_all.sh [CELL_PARAMS module, default params_cell]
cd "$(dirname "$0")"
PARAMS=${1:-params_cell}
rm -f precice-run -r 2>/dev/null; rm -rf precice-run
(
  set +e; . /usr/lib/openfoam/openfoam2512/etc/bashrc > /dev/null 2>&1
  cd fluid-openfoam && pimpleFoam > log.pimpleFoam 2>&1
) &
FLUID=$!
(cd cell-fenicsx && CELL_PARAMS=$PARAMS OMP_NUM_THREADS=1 python3 cell_participant.py > log.$PARAMS 2>&1) &
CELL=$!
wait $FLUID; F=$?
wait $CELL;  C=$?
echo "fluid exit=$F  cell exit=$C"
