---
name: implement-rds
description: Implement a new reaction-diffusion system for the cell motility model. Handles the full pipeline from mathematical formulation to FEniCSx code to verification tests.
agent: numerical-analysis
---

# Implement New Reaction-Diffusion System

Follow this workflow to add a new RDS to the cell motility framework:

## Step 1: Mathematical Specification
- Write down the reaction terms f(a) and g(a) explicitly
- Identify all parameters and their biologically meaningful ranges
- Determine the homogeneous steady state (a*, b*)
- Compute the Jacobian at steady state
- Check Turing instability conditions: trace < 0, det > 0, d·f_a + g_b > 0, (d·f_a + g_b)² > 4d·det

## Step 2: Implement Reaction Class
Create a new file in `src/rds/` that inherits from `base.py`:
- `reaction_f(a1, a2, params)` → UFL expression for f
- `reaction_g(a1, a2, params)` → UFL expression for g
- `steady_state(params)` → tuple (a1*, a2*)
- `turing_space(params)` → dict with critical wavenumber, γ range

## Step 3: Integration Test
- Solve RDS on a **fixed** unit circle first (no evolution)
- Verify pattern formation matches Turing analysis (number of peaks vs predicted wavenumber)
- Check mass conservation: ∫(a1 + a2) should be preserved (or evolve predictably)

## Step 4: Coupled Test
- Couple with evolution law using baseline mechanical parameters (Table 4.1)
- Run short simulation (T_f = 10) and check:
  - Area conservation
  - Mesh quality (h_max)
  - Pattern shape (polar vs multi-peak)

## Step 5: Document
- Add parameter table to experiment config
- Write brief mathematical notes in docs/math/
- Update CLAUDE.md if new conventions are needed
