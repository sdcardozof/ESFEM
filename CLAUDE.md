# Cell Motility ESFEM Project

## Overview
PhD research project: Mathematical modeling and simulation of cell motility using geometric surface PDEs solved with the Evolving Surface Finite Element Method (ESFEM). Built on the master's thesis framework (Schnakenberg RDS + evolution law + area conservation), now extending to Meinhardt reaction kinetics for proper cell polarization.

## Tech Stack
- **Language**: Python 3.10+
- **FEM Framework**: FEniCSx (DOLFINx, UFL, Basix) — NOT legacy FEniCS/DOLFIN
- **Linear Algebra**: PETSc (via dolfinx wrappers), SciPy, NumPy
- **Visualization**: PyVista, Matplotlib, ParaView (VTK export)
- **Mesh**: gmsh (via python API or dolfinx.io)
- **ODE integration**: scipy.integrate for λ ODE
- **Version control**: Git

## Project Structure
```
cell-motility-esfem/
├── CLAUDE.md
├── src/
│   ├── rds/                    # Reaction-diffusion systems
│   │   ├── schnakenberg.py     # Schnakenberg kinetics (existing)
│   │   ├── meinhardt.py        # Meinhardt model (TO IMPLEMENT)
│   │   ├── wave_pinning.py     # Wave-pinning / Mori et al. (future)
│   │   └── base.py             # Abstract RDS interface
│   ├── mechanics/
│   │   ├── evolution_law.py    # Membrane velocity: V = (Fp + Fs + Fb + Fv)ν
│   │   ├── area_conservation.py # λ ODE (Eq. 2.13 from thesis)
│   │   └── forces.py           # Protrusion, tension, bending force components
│   ├── esfem/
│   │   ├── mesh_evolution.py   # Curve parametrization, BGN scheme (Barrett-Garcke-Nürnberg)
│   │   ├── surface_fem.py      # ESFEM assembly for RDS on evolving curve
│   │   ├── tangential_velocity.py  # Tangential velocity computation (Eq. 3.14)
│   │   └── mass_lumping.py     # Mass lumping utilities
│   ├── solvers/
│   │   ├── coupled_solver.py   # Time-stepping algorithm (Algorithm in §3.5)
│   │   └── nonlinear.py        # Picard iteration for H³ term
│   ├── geometry/
│   │   ├── curves.py           # Initial curve generation (circle, ellipse)
│   │   ├── curvature.py        # Discrete curvature computation
│   │   └── area.py             # Enclosed area computation (shoelace formula)
│   ├── postprocessing/
│   │   ├── visualization.py    # Plotting membrane snapshots, species colormaps
│   │   ├── centroid_tracker.py  # Cell centroid trajectory
│   │   └── mesh_quality.py     # h_max tracking, element size distribution
│   └── utils/
│       ├── parameters.py       # Parameter dataclasses
│       └── io.py               # Save/load simulation state
├── experiments/
│   ├── schnakenberg_baseline/  # Reproduce thesis results
│   ├── meinhardt_polarization/ # New: Meinhardt model experiments
│   ├── parameter_studies/      # Systematic parameter sweeps
│   └── mesh_refinement/        # Adaptive mesh experiments
├── tests/
│   ├── test_rds.py             # Unit tests for reaction terms
│   ├── test_area_conservation.py
│   ├── test_curvature.py
│   └── test_convergence.py     # Spatial/temporal convergence tests
├── docs/
│   ├── math/                   # LaTeX notes on formulations
│   └── references/             # Key papers (PDFs or BibTeX)
├── scripts/
│   ├── run_experiment.py       # CLI entry point
│   └── postprocess.py          # Batch post-processing
└── environment.yml             # Conda environment specification
```

## Mathematical Formulation

### The Coupled System (Table 2.1 from thesis)
1. **RDS on Γ(t)**: ∂•aₖ + aₖ ∇_Γ·V − dₖ ΔΓ aₖ = fₖ(a)
2. **Membrane evolution**: ωV = (kp·a − ks H + kb(ΔΓH + H|∇Γν|² − ½H³) + λ)ν
3. **Area constraint ODE**: dλ/dt = β₁λ(A − A_T + dA/dt) / (A_T(λ + β₁)) − β₂λ

### Reaction Kinetics to Implement
- **Schnakenberg** (done): f = a₁²a₂ − a₁ + k₁, g = −a₁²a₂ + k₂
- **Meinhardt** (TODO): Activator-inhibitor-substrate with local excitation / global inhibition (LEGI)
  - Based on Meinhardt 1999 (Ref [48]) and Elliott et al. 2012 (Ref [27])
  - Key: spatially dependent parameters that adapt to external cues
- **Wave-pinning** (future): Mori et al. 2008 — bistable RDS with mass conservation

### Time-Stepping (§3.5)
1. Update λ^{m+1} via forward Euler on ODE (Eq. 3.17)
2. Solve for X^{m+1}, H^{m+1} using BGN scheme (Eqs. 3.8–3.9)
3. Compute tangential velocity T^m (Eq. 3.14)
4. Update a^{m+1} via ESFEM with ALE transport (Eq. 3.16)

## FEniCSx Conventions
- Use `dolfinx.fem.Function`, `dolfinx.fem.functionspace` (lowercase in newer API)
- For 1D manifolds in 2D: use `dolfinx.mesh.create_mesh` with cell type `interval`
- Quadratic elements: use `basix.ufl.element("Lagrange", "interval", 2)`
- Assembly: `dolfinx.fem.petsc.assemble_matrix`, `assemble_vector`
- Solve: `dolfinx.fem.petsc.LinearProblem` or manual KSP setup
- **CRITICAL**: FEniCSx API has changed significantly from legacy FEniCS. Always verify function signatures against dolfinx 0.8+ docs. When in doubt, search the FEniCSx documentation or discourse.
- Use `ufl.TestFunction`, `ufl.TrialFunction`, `ufl.inner`, `ufl.grad`, `ufl.dx`
- For moving meshes: update `mesh.geometry.x` directly, then recompute connectivity

## Known Issues from Master's Thesis
1. **Mesh degradation**: h_max grows unboundedly in large protrusions (Fig. 4.8–4.9). Need adaptive mesh refinement (De Boor redistribution or similar).
2. **Parameter sensitivity**: λ₀, β₁, β₂ are strongly coupled and require per-experiment tuning. Document all parameter choices with justification.
3. **No steady state with Schnakenberg**: Oscillatory patterns prevent convergence. Meinhardt model should allow stable polarization.
4. **H³ Picard iteration**: Semi-implicit treatment; check convergence criterion.
5. **Simulation crashes**: Experiment 3 (d₁=0.5, d₂=50, γ=10) fails at t≈19 due to mesh distortion after peak splitting.

## Coding Standards
- Type hints on all function signatures
- Docstrings with mathematical references (equation numbers from thesis)
- Parameter dataclasses, not loose dicts
- Save simulation state at checkpoints (every N steps)
- All experiments must be reproducible: fix random seeds, log all parameters
- Use `logging` module, not print statements

## Common Commands
```bash
# Run simulation
python scripts/run_experiment.py --config experiments/meinhardt_polarization/config.yaml

# Run tests
python -m pytest tests/ -v

# Install FEniCSx (conda)
conda env create -f environment.yml
conda activate cell-motility

# Quick convergence check
python -m pytest tests/test_convergence.py -v -k "spatial"
```

## Verification Checklist
Before committing any solver changes:
1. Run Schnakenberg baseline — results must match thesis (Table 4.1 parameters)
2. Check area conservation: |A(t) − A₀|/A₀ < tolerance
3. Verify h_max remains bounded
4. Check mass conservation for RDS species
5. Run spatial convergence test (halve mesh size, check error order)
6. Run temporal convergence test (halve τ, check error order)

## References (Key Papers)
- [7] Barreira et al. 2011 — Surface FEM for pattern formation
- [9,10] Barrett, Garcke, Nürnberg 2007/2008 — BGN parametric FEM scheme
- [24] Dziuk & Elliott 2007 — ESFEM foundations
- [27] Elliott, Stinner, Venkataraman 2012 — Cell motility with ESFEM (keratocyte model)
- [44] MacDonald et al. 2016 — Coupled RDS on evolving domains with mesh refinement
- [46] Madzvamuse et al. 2023 — Bulk-surface moving mesh FEM
- [48] Meinhardt 1999 — Orientation of chemotactic cells (LEGI model)
- [50] Mori et al. 2008 — Wave-pinning and cell polarity
