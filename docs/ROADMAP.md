# PhD Implementation Roadmap
## From Schnakenberg to Meinhardt: Extending the Cell Motility Framework

### Phase 1: Reproduce & Refactor (Weeks 1–3)
**Goal**: Clean up thesis code into the modular structure, verify reproducibility.

1. **Refactor existing FEniCSx code** into the `src/` module structure
   - Extract RDS terms → `src/rds/schnakenberg.py` ✅
   - Extract evolution law → `src/mechanics/evolution_law.py`
   - Extract area ODE → `src/mechanics/area_conservation.py`
   - Extract ESFEM assembly → `src/esfem/`
   - Create main solver loop → `src/solvers/coupled_solver.py`

2. **Reproduce thesis baselines**
   - Table 4.1 parameters, Experiment 4 (λ₀=0.1, β₂=0.1) → must match Fig. 4.3
   - Table 4.3 parameters, Experiment 1 (β₁=0.01) → must match Fig. 4.6
   - Table 4.4, Experiment 3 (d₁=0.5, d₂=50, γ=10) → must crash at t≈19

3. **Write verification tests**
   - Area conservation on fixed circle (no RDS, no protrusion)
   - Convergence rate of curvature computation
   - Schnakenberg pattern on fixed domain matches linear stability analysis

### Phase 2: Meinhardt 2-Species Implementation (Weeks 4–6)
**Goal**: Replace Schnakenberg with Meinhardt, achieve stable polarization.

1. **Implement 2-species Meinhardt** (Elliott et al. formulation) ✅ (skeleton done)
   - Wire `meinhardt.py` into the coupled solver
   - Key change: reaction terms in `reaction_f`, `reaction_g`
   - **CRITICAL**: Add regularization for a₁²/a₂ term (ε ≈ 1e-10)

2. **Test on fixed domain first**
   - Unit circle, no evolution, just RDS
   - Verify single-peak formation (unlike Schnakenberg multi-peak)
   - Sweep γ to find critical value for pattern onset
   - Compare number of peaks with Turing analysis predictions

3. **Couple with evolution law**
   - Use Elliott et al. 2012 parameter set as starting point
   - Expect: single protrusion → directional motion → keratocyte-like behavior
   - Compare centroid trajectory with thesis Fig. 4.13 (Experiment 3)

4. **Parameter study for Meinhardt**
   - σ_a: controls basal activation (low → sharp peaks, high → broad)
   - d₁/d₂ ratio: controls peak width vs. global inhibition range
   - γ: controls onset and speed of pattern formation
   - Document in format of thesis Tables 4.2–4.4

### Phase 3: Fix Mesh Quality Issues (Weeks 7–9)
**Goal**: Prevent simulation crashes from mesh degradation.

1. **Implement mesh redistribution**
   - De Boor equidistribution algorithm (Ref [20])
   - Or: MacDonald et al. 2016 (Ref [44]) mesh movement strategy
   - Trigger: when h_max / h_min > threshold (e.g., 3.0)

2. **Add mesh quality monitoring**
   - Track h_max(t), h_min(t), aspect ratios
   - Automatic time step reduction when mesh quality degrades
   - Save mesh quality metrics alongside simulation data

3. **Test with problematic cases**
   - Reproduce and fix: Experiment 4 (β₁=10) crash at t≈76
   - Reproduce and fix: Experiment 3 (d₁=0.5) crash at t≈19
   - Target: complete T_f = 100 simulations without crashes

### Phase 4: Chemotactic Extension (Weeks 10–12)
**Goal**: Add external signal coupling for directed migration.

1. **Space-dependent activation**
   - Make ρ_a(x) = ρ_a⁰ · (1 + α · S(x)) where S(x) is external signal
   - Test with simple linear gradient: S(x) = x₁ (gradient along x-axis)

2. **Compare with chemokinesis**
   - Uniform S(x) = const → should recover random motion (chemokinesis)
   - Gradient S(x) → should produce directed migration (chemotaxis)
   - Quantify: persistence index, mean squared displacement

3. **Biological comparison**
   - Compare with neutrophil trajectories (Fig. 4.14, Al-Omari et al.)
   - Compare with keratocyte shapes (Elliott et al. 2012)

### Phase 5: Three-Species Meinhardt (Months 4–6)
**Goal**: Full substrate dynamics for more realistic polarization.

1. Extend solver to 3 coupled PDEs on Γ(t)
2. Implement substrate depletion → automatic peak number control
3. Study transitions between polar and multi-polar states
4. Connect to Rho GTPase pathway (RhoA rear / Rac1-Cdc42 front)

---

## Key Differences: Schnakenberg vs. Meinhardt

| Feature | Schnakenberg | Meinhardt |
|---------|-------------|-----------|
| Peak count | Multiple (6–9 typical) | Single dominant peak |
| Stability | Oscillatory, no steady state | Stable polar pattern |
| Polarization | Not inherent | Natural LEGI mechanism |
| Chemotaxis | Not supported | Via spatially-dependent ρ_a |
| Biological mapping | Generic activator-inhibitor | Maps to GTPase pathway |
| Protrusion type | Filopodia-like (thin) | Lamellipodia-like (broad) |
| Implementation complexity | Simple | Needs regularization for a²/h |
