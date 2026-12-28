---
name: debug-sim
description: Diagnose and fix numerical issues in cell motility simulations — crashes, instabilities, area blow-up, mesh degradation.
agent: numerical-analysis
---

# Simulation Debugging Workflow

When a simulation crashes or produces non-physical results, follow this diagnostic checklist:

## 1. Identify the Failure Mode
- **Area blow-up**: A(t) → ∞ → Check λ ODE parameters, protrusion force magnitude
- **Area collapse**: A(t) → 0 → Check if λ₀ is too large, or ks/kb too high
- **Mesh tangling**: Self-intersection of Γ_h → Check h_max, look for projection uniqueness violation (Fig. 3.1b)
- **NaN/Inf in solution**: → Check PETSc solver convergence, matrix conditioning
- **Oscillatory λ**: → β₁ too large or β₂ too small (see Fig. 4.1)
- **Protrusion blow-up**: Single protrusion grows without bound → kb too small, need mesh refinement

## 2. Diagnostic Outputs
Generate and examine:
- Plot A(t) and λ(t) up to crash time
- Plot h_max(t) — sudden spike indicates mesh degradation
- Snapshot of membrane at crash time with element sizes color-coded
- Species (a1, a2) distribution at crash time
- PETSc solver residual history for the last successful and first failed step

## 3. Common Fixes
- **Reduce time step** τ by factor 2–10
- **Increase kb** to penalize large curvature variations
- **Increase ks** to resist membrane stretching
- **Adjust β₂** upward for stronger λ damping
- **Implement mesh redistribution** (De Boor algorithm) between time steps
- **Add maximum velocity clamp** as safety measure
- **Check initial perturbation amplitude** — too large can trigger immediate instability

## 4. Regression Test
After fixing, verify the fix doesn't break previously working cases.
Run the baseline Schnakenberg experiment (Table 4.1, Experiment 4) and confirm results match.
