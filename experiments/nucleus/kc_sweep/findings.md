# Nucleus spring-stiffness sweep: findings (2026-12-29)

Model: `Meinhardt_nucleus.py` (see `docs/math/nucleus_model.md`). Exp 17 membrane and RDS,
nucleus r_N = 0.4, T = 25. Numbers in `summary.md`. Plots `trajectories.png` and
`compare_*.png`. Animations `animation_all.gif` and `<run>/animation.gif`.

## 1. Minimum coupling stiffness: 3 < k_c* < 5
- With k_c = 0, 1 or 3, the membrane runs over the nucleus during the initial
  polarisation burst (t = 0.33, 0.36, 0.56). The springs cannot accelerate the nucleus
  fast enough.
- With k_c ≥ 5, every run completes. The minimum gap is 0.31 at k_c = 5 and rises to
  0.58 at k_c = 100.
- The steady-state lag (below) would allow a smaller k_c. The binding constraint is the
  start-up transient.

## 2. Speed: set by total drag, independent of k_c

| case | measured | predicted v₀ / (1 + ω_N r_N / R) |
|---|---|---|
| ω_N = 1 | 1.85–1.88 | 2.75 / 1.4 = 1.96 |
| ω_N = 5 | 0.90 | 2.75 / 3.0 = 0.92 |

v₀ = 2.75 is the nucleus-free speed (ks/kb study). The protrusion force now drives the
drag of both curves, and normal drag on a translating circle scales with its radius.

## 3. Nucleus lag behind the cell centre: δ ≈ ω_N v r_N / k_c

Force balance on the nucleus: its drag ω_N v π r_N equals the spring restoring force
k_c π δ.

| run | measured δ | predicted |
|---|---|---|
| k_c = 5 | 0.156 | 0.150 |
| k_c = 10 | 0.077 | 0.075 |
| k_c = 100 | 0.008 | 0.0075 |
| k_c = 10, ω_N = 5 | 0.181 | 0.18 |

The nucleus sits behind the centre, toward the rear of the cell, as in migrating
keratocytes. Front springs are stretched and rear springs compressed (see the
animations).

## 4. Nucleus stiffness barely matters (at this loading)
The soft nucleus (ks_N = 5, kb_N = 0.5) gives the same results as the reference to 3
digits. Spring forces are small and nearly uniform, so the nucleus is dragged as an
almost rigid body. To deform the nucleus, it needs higher loads (larger kp, or
confinement) or a much softer nucleus.

## 5. Turning dynamics unchanged
- Turn period 4.9–5.1 and turn angle 75–79°, the same as without a nucleus.
- Turn direction sequences again vary between runs (k_c = 5–10 circle, 30 and 100 mixed).
- So the nucleus changes the speed, but not the polarisation clock.

## Verification
- Both areas are conserved to ≤ 3e-12 in all completed runs.
- With k_c = 0, the membrane reproduces `Meinhardt_v3.py` to 1e-11.
- Predictions 2 and 3 match analytic force balances to 1–5 %.

## Possible next steps
- Deform the nucleus: increase kp, or soften the nucleus by another 10×.
- Make the springs nonlinear or limit their extension (stiffening fibres), which would
  lower k_c* for the start-up transient.
- Add chemotaxis (ηs > 0) and check whether the nucleus lag aligns with the gradient.
