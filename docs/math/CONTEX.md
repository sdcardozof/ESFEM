# Geometry Solver — Volume-Constrained Surface Evolution

## Problem
We solve a coupled (X, H) system at each timestep where X is the surface 
position and H is mean curvature, on a 1D mesh embedded in 2D (closed curve).
The surface evolution law includes bending (Willmore flow), surface tension 
(MCF), and a protrusion force driven by the activator field u1. Volume 
(enclosed area in 2D) must be conserved exactly via a Lagrange multiplier lambda.

## Key Reference
Bonito, Nochetto, Sebastian Pauletti (2010), *Parametric FEM for geometric 
biomembranes*, J. Comput. Phys. 229(9):3171–3188.
Elliott, Stinner, Venkataraman (2012), *Modelling cell motility and chemotaxis 
with evolving surface finite elements*, J. Royal Society Interface.

## The Linear System
The discrete system at each timestep is:

    [ (N^m)^T   C^m ] [ X^{m+1} ]   [ lambda^{m+1} * b_h + f_h ]
    [ -A^m      N^m ] [ H^{m+1} ] = [            0              ]

Lambda enters ONLY on the right-hand side, not in the matrix.

## Correct Solver Strategy (two-RHS Newton)
1. Assemble matrix Ax ONCE (no lambda in bilinear form).
2. Factorise ONCE with LU.
3. Solve twice with same factorisation:
   - X_f: driven by f_h (protrusion + bending + time term, no lambda)
   - X_b: driven by b_h (the lambda coefficient, just phi*dx)
4. Full solution is X = X_f + lambda * X_b (superposition, exact because 
   lambda is linear in the RHS).
5. Newton iteration to find lambda such that:
      F(lambda) = Area(X_f + lambda * X_b) - A_init = 0
   Area is nonlinear in node positions even though lambda enters linearly,
   so Newton is needed. Converges in 2-3 iterations typically.
6. Reconstruct: X.x.array[:] = X_f.x.array + lambda * X_b.x.array

## What NOT to do
- Do NOT put lambda inside the bilinear form (it belongs only in the RHS).
- Do NOT use a continuation heuristic (lambda_cont) to update lambda — 
  this does not enforce the constraint exactly.
- Do NOT re-factorise the matrix for the second solve — reuse the same 
  KSP object, only the RHS vector changes.

## Area function
Enclosed area is computed via the shoelace formula using `area(dof_ordered, 
mesh.geometry.x[:, :2])`. For the Newton trial step, pass trial coordinates 
`X_f_coords + lam * X_b_coords` without updating the mesh.

## Mixed Function Space
X lives in a mixed space W = V_geom x V_geom (position + curvature).
X_f and X_b are both Function(W). After Newton, interpolate X.sub(0) 
into X_geom and update mesh.geometry.x, then interpolate X.sub(1) into Hh0.