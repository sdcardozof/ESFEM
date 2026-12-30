#!/bin/bash
# Create and launch a co-moving FSI run.
# Usage: [MESH_ARGS="--H 8 ..."] [FRAME_FORCE=U0,T_RAMP] ./new_run.sh NAME PARAMS.py WINDOW TEND
#   MESH_ARGS    regenerate the fluid mesh with these make_mesh.py arguments
#   FRAME_FORCE  add the co-moving frame body force in OpenFOAM (system/fvOptions)
#   NAME    run folder under ../runs/
#   PARAMS  cell parameter file (copied as cell/params.py)
#   WINDOW  coupling window = fluid time step
#   TEND    end time
set -e
cd "$(dirname "$0")"
NAME=$1; PARAMS=$2; WINDOW=$3; TEND=$4
R=../runs/$NAME
rm -rf "$R"; mkdir -p "$R/cell"
cp -r fluid-openfoam "$R/fluid-openfoam"
F=$R/fluid-openfoam
rm -rf $F/0.[0-9]* $F/[1-9]* $F/postProcessing $F/VTK $F/log.* $F/0 $F/precice-*
cp comoving/U comoving/p $F/0.orig/
cp comoving/preciceDict $F/system/preciceDict
cp -r $F/0.orig $F/0
if [ -n "$MESH_ARGS" ]; then $F/make_case.sh $MESH_ARGS > $R/mesh.log 2>&1; fi
if [ -n "$FRAME_FORCE" ]; then
  U0V=${FRAME_FORCE%,*}; TR=${FRAME_FORCE#*,}
  sed "s/U0_VAL/$U0V/; s/T_RAMP/$TR/g" comoving/fvOptions > $F/system/fvOptions
fi
sed -i "s/^deltaT .*/deltaT          $WINDOW;/; s/^writeInterval .*/writeInterval   0.25;/" $F/system/controlDict
sed "s/WINDOW/$WINDOW/; s/TEND/$TEND/" comoving/precice-config.xml > $R/precice-config.xml
cp "$PARAMS" $R/cell/params.py
echo 'output_dir = "output"' >> $R/cell/params.py
cat > $R/run.sh <<EOS
#!/bin/bash
cd "\$(dirname "\$0")"
rm -rf precice-run
( set +e; . /usr/lib/openfoam/openfoam2512/etc/bashrc > /dev/null 2>&1; cd fluid-openfoam && pimpleFoam > log.pimpleFoam 2>&1 ) &
FL=\$!
( cd cell && PYTHONPATH=\$PWD CELL_PARAMS=params OMP_NUM_THREADS=1 python3 $PWD/cell-fenicsx/cell_participant.py > log.cell 2>&1 ) &
CE=\$!
wait \$FL; F=\$?; wait \$CE; C=\$?
echo "fluid exit=\$F  cell exit=\$C"
EOS
chmod +x $R/run.sh
echo "created $R"
