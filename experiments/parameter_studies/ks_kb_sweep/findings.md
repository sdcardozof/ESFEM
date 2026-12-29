# ks/kb sweep: findings (2026-12-29)

Study: Exp 17 (Meinhardt 3V spontaneous migration), T = 25, 11 runs, see `config.yaml`.
Numbers in `summary.md`; plots `trajectories.png`, `compare_*.png`; animations
`animation_all.gif` (all runs) and `<run>/animation.gif`.

## Numerics
- All 11 runs completed. Area conserved to ≤ 2e-12 relative error.
- Mesh stays good: h_max/h_min ≤ 1.24 for every run except the soft corner
  (ks = 5, kb = 0.3), which reaches 1.86 with max|H| = 2.18. That run deforms into an
  elongated, teardrop-like shape. It is the only one near a mesh-quality limit.
- λ settles to a constant that matches the force balance on a unit circle:
  **λ ≈ ks − kp·⟨a1⟩ − kb/2**. For example, ks=20, kb=3 gives 20 − 4.48 − 1.5 = 14.0
  (measured 13.94), and ks=80, kb=30 gives 60.5 (measured 60.50). λ becomes slightly
  negative for ks = 5. The Newton constraint handles this, but the thesis λ-ODE
  (Eq. 2.13, with λ in the denominators) would not.

## What ks and kb change
- **Shape only.** max|H| falls monotonically with ks (1.49 → 1.10 over ks = 5 → 80)
  and with kb (1.42 → 1.06 over kb = 0.3 → 30).
- **Not speed:** 2.72–2.83 in every run.
- **Not the turning clock:** turn period 4.84–5.26 in every run.
- **Not the turn angle, mostly:** 74–76° for kb ≤ 3. It is slightly larger (82–83°) for
  kb ≥ 10, and slightly smaller (69°) for the soft corner.

So the migration *pattern* (go straight for about 5 time units, then turn about 75°)
is set by the reaction kinetics, not the mechanics.

## Why the trajectories look so different
The paths differ only in the **direction** of each turn (left or right):
- Turns always the same way give a closed pentagon-like loop. This is the baseline,
  kb ≤ 1, and both corners, with persistence ≈ 0.1.
- Alternating turns give a zigzag that travels far: ks = 5 and kb = 10, with
  persistence ≈ 0.75.
- Mixed sequences fall in between.

The sign pattern has **no monotone trend** with ks or kb (ks = 5 zigzags, 20 circles,
40 and 80 are mixed). This suggests the left/right choice at each turn is decided by
small asymmetries, so it is sensitive to perturbations, not controlled by the mechanics.
The net-displacement and persistence differences in this study should therefore **not**
be read as mechanical effects.

## Suggested next step
Test that interpretation: rerun 2–3 parameter sets with different `ic_seed` values. If
the turn-sign sequence changes with the seed while the period and angle stay put, the
direction choice is effectively random. That would also make it the natural place for
a chemotactic signal (ηs > 0) to act.
