#!/bin/bash
# Build the OpenFOAM mesh from gmsh and set patch types.
set -e
set +e; . /usr/lib/openfoam/openfoam2512/etc/bashrc > /dev/null 2>&1; set -e
cd "$(dirname "$0")"
python3 make_mesh.py "$@"
gmshToFoam fluid.msh > log.gmshToFoam 2>&1
B=constant/polyMesh/boundary
foamDictionary -entry entry0/frontAndBack/type -set empty $B > /dev/null
foamDictionary -entry entry0/frontAndBack/inGroups -remove $B > /dev/null 2>&1 || true
foamDictionary -entry entry0/cell/type -set wall $B > /dev/null
for pch in top bottom; do foamDictionary -entry entry0/$pch/type -set patch $B > /dev/null; done
rm -rf 0 && cp -r 0.orig 0
checkMesh > log.checkMesh 2>&1 || true
grep -E "cells:|Mesh OK|Failed|non-orth|Max skewness" log.checkMesh
