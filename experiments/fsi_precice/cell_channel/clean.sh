#!/bin/bash
# Remove fluid results (keeps the mesh) and the preCICE exchange directory.
cd "$(dirname "$0")"
rm -rf precice-run precice-*.log
cd fluid-openfoam && rm -rf 0.[0-9]* [1-9]* postProcessing log.pimpleFoam precice-*.{log,json} && rm -rf 0 && cp -r 0.orig 0
