"""2D channel with a circular hole (the cell), extruded one cell layer for OpenFOAM.

Writes fluid.msh (gmsh 2.2 ASCII) for gmshToFoam. Physical groups become patches:
inlet, outlet, top, bottom, cell, frontAndBack.

Usage: python3 make_mesh.py [--h-cell 0.05] [--h-far 0.3]
"""
import argparse

import gmsh  # type: ignore

p = argparse.ArgumentParser()
p.add_argument("--xmin", type=float, default=-6.0)
p.add_argument("--xmax", type=float, default=14.0)
p.add_argument("--H", type=float, default=4.0, help="half channel height")
p.add_argument("--R", type=float, default=1.0, help="cell radius")
p.add_argument("--h-cell", type=float, default=0.05)
p.add_argument("--h-far", type=float, default=0.3)
p.add_argument("--depth", type=float, default=0.1)
a = p.parse_args()

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
geo = gmsh.model.geo
# Outer rectangle and the cell circle (4 arcs) with the built-in kernel (layered extrusion)
P = [geo.addPoint(x, y, 0) for x, y in ((a.xmin, -a.H), (a.xmax, -a.H), (a.xmax, a.H), (a.xmin, a.H))]
L = [geo.addLine(P[i], P[(i + 1) % 4]) for i in range(4)]          # bottom, outlet, top, inlet
c0 = geo.addPoint(0, 0, 0)
C = [geo.addPoint(a.R * x, a.R * y, 0) for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))]
arcs = [geo.addCircleArc(C[i], c0, C[(i + 1) % 4]) for i in range(4)]
outer = geo.addCurveLoop(L)
hole = geo.addCurveLoop(arcs)
surf = geo.addPlaneSurface([outer, hole])
geo.synchronize()

# Mesh size: fine at the cell, growing with distance; finer band in the wake
f = gmsh.model.mesh.field
dist = f.add("Distance"); f.setNumbers(dist, "CurvesList", arcs); f.setNumber(dist, "Sampling", 400)
th = f.add("Threshold")
f.setNumber(th, "InField", dist)
f.setNumber(th, "SizeMin", a.h_cell); f.setNumber(th, "SizeMax", a.h_far)
f.setNumber(th, "DistMin", 0.3); f.setNumber(th, "DistMax", 4.0)
box = f.add("Box")
f.setNumber(box, "VIn", 2.5 * a.h_cell); f.setNumber(box, "VOut", a.h_far)
f.setNumber(box, "XMin", 0); f.setNumber(box, "XMax", 0.6 * a.xmax)
f.setNumber(box, "YMin", -1.8 * a.R); f.setNumber(box, "YMax", 1.8 * a.R); f.setNumber(box, "Thickness", 1.5)
mn = f.add("Min"); f.setNumbers(mn, "FieldsList", [th, box])
f.setAsBackgroundMesh(mn)
for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
    gmsh.option.setNumber(f"Mesh.{k}", 0)
gmsh.option.setNumber("Mesh.Algorithm", 6)          # frontal-Delaunay (8 segfaults in gmsh 4.12.1 here)
gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
gmsh.model.mesh.setRecombine(2, surf)

# Extrude one layer (hexahedra); ext = [top, volume, side surfaces in curve order]
ext = geo.extrude([(2, surf)], 0, 0, a.depth, numElements=[1], recombine=True)
geo.synchronize()
top_s, vol, sides = ext[0][1], ext[1][1], [e[1] for e in ext[2:]]
groups = {
    "bottom": [sides[0]], "outlet": [sides[1]], "top": [sides[2]], "inlet": [sides[3]],
    "cell": sides[4:8], "frontAndBack": [surf, top_s],
}
for name, tags in groups.items():
    gmsh.model.addPhysicalGroup(2, tags, name=name)
gmsh.model.addPhysicalGroup(3, [vol], name="fluid")

gmsh.model.mesh.generate(3)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write("fluid.msh")
n3 = sum(len(t) for t in gmsh.model.mesh.getElements(3)[1])
print(f"wrote fluid.msh: {n3} cells; groups: " + ", ".join(f"{k}={len(v)}" for k, v in groups.items()))
gmsh.finalize()
