# ESFEM — Cell Motility on Evolving Curves

PhD research code (Sergio Cardozo, Universidad Nacional de Colombia) for simulating
cell migration with geometric surface PDEs, solved with the **Evolving Surface Finite
Element Method (ESFEM)** in [FEniCSx](https://fenicsproject.org/).

The cell membrane is a closed curve Γ(t) in 2D. Three pieces are coupled:

1. **Reaction–diffusion on Γ(t)**: Meinhardt 3-variable kinetics (Hernández-Aristizábal 2021)
   - `a1`: autocatalytic activator (surface PDE)
   - `a2`: global inhibitor (scalar ODE, driven by the mean of `a1`)
   - `a3`: local inhibitor (surface PDE)
2. **Membrane evolution** (BGN-type parametric scheme, quadratic elements):
   `V = (kp·a1 − ks·H + kb(Δ_Γ H − ½H³) + λ) ν`
3. **Area conservation**: the Lagrange multiplier λ is found each step by Newton's method,
   so that the enclosed area stays equal to the initial area.

The thesis this work builds on, which uses Schnakenberg kinetics, is in `docs/`.

## Requirements

- Python ≥ 3.10
- DOLFINx **0.10** (with UFL, Basix), petsc4py, mpi4py
- gmsh (Python API), NumPy, Matplotlib

`environment.yml` describes a conda environment, but it pins DOLFINx 0.8. The code is
currently developed against a system DOLFINx 0.10 install.

## Running

```bash
MPLBACKEND=Agg python3 Meinhardt_v3.py
```

Parameters are read from the module named by `MEINHARDT_PARAMS`, which defaults to
`params_meinhardt`. To use another parameter set, copy `params_meinhardt.py`, edit it
(including `output_dir`), and run:

```bash
MEINHARDT_PARAMS=my_params python3 Meinhardt_v3.py
```

The default parameters are **Experiment 17** (spontaneous migration). It runs 10 000
steps with τ = 1e-3, which takes about 4 minutes on one core.

## Outputs

These are written to `output_dir` (default `Meinhardt3V/exp17/`):

| File | Content |
|---|---|
| `fields.pvd` + `fields*.pvtu` | Membrane geometry with `a1`, `a3` and `H`; open in ParaView |
| `Area.dat`, `Lamb.dat`, `a2.dat` | Time series `t  value` of area, λ and the global inhibitor |
| `M3Area_*.png`, `M3lambda_*.png`, `M3H_max_*.png`, `M3a2_global.png`, `M3L2_norm.png` | Diagnostic plots |
| `simulation_log.txt` | Run time, stop criterion, final values |

Simulation outputs are git-ignored.

## Repository layout

| Path | Description |
|---|---|
| `Meinhardt_v3.py` | **Current** moving-mesh Meinhardt simulation |
| `Meinhardt_stationary.py` | Same kinetics on a fixed circle (no membrane motion) |
| `Meinhardt_v1.py`, `Meinhardt_v2.py` | Older versions, kept for reference (known bugs, do not use) |
| `params_*.py` | Parameter sets |
| `src/` | Modular refactor in progress (RDS base class, Schnakenberg, Meinhardt) |
| `docs/` | Thesis, roadmap, model notes |
| `CLAUDE.md`, `.claude/` | Project instructions and helpers for Claude Code |
