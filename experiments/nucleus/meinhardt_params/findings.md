# Meinhardt parameter sets on the cell with a nucleus: findings (2026-12-29)

Model: `Meinhardt_nucleus.py` with k_c = 10 (chosen from `../kc_sweep`). T = 25.
Parameter sets: Hernández-Aristizábal (2021) Exp 8 and Exp 17
(`docs/meinhardt_model.md`). Signal source at (6, 0). Numbers in `summary.md`.
Animations `animation_all.gif` and `<run>/animation.gif`.

## Exp 17 kinetics (k2 = 0.005, d1 = 1, d3 = 2): turning, exploratory migration
- Every run turns about every 5 time units, by 76–78°. Speed is about 1.8–1.9 (with the
  nucleus).
- **The turn direction is effectively random.** Changing only the random seed of the
  initial condition gives completely different paths:
  - seed 42: a closed pentagon, net displacement 4.6
  - seed 1: a pentagon, net displacement 2.1
  - seed 2: a zigzag, net displacement 24.9
  - ηn = 0.01 noise: a zigzag, net displacement 30.5

  The period and the angle do not change. This confirms the hypothesis from the ks/kb
  study: the left/right choice at each turn is decided by small perturbations.
- **Strong chemotaxis.** With ηs = 0.02, the cell reverses its spontaneous direction
  (−x), turns toward the source and reaches it (distance 1.5) at t = 2.43. Its
  chemotactic index is +0.77.
- These behaviours match the thesis summary: "two competing pseudopods, zigzag
  trajectory", which is more deformable (max|H| about 1.25).

## Exp 8 kinetics (k2 = 0.0025, d1 = 10, d3 = 20): fast, straight, persistent
- **No turns at all**, with persistence 1.00. Speed is 4.5, about 2.4× faster than
  Exp 17. The cell is nearly round (max|H| = 1.02), matching the "round-like cell
  shape" of the thesis.
- **Noise does nothing:** the path with ηn = 0.01 is almost identical to the one without.
- **Signal: biases the initial choice, but no homing.** The cell polarises within about
  1 time unit, toward the source side (heading about +45°). It then keeps going straight
  and passes the source at a closest distance of 4.95 (t = 1.2). It ends at (+91, +64),
  with chemotactic index +0.81 (measured from the origin).
- So once polarised, Exp 8 does not re-orient on the time scale of this run. This is
  consistent with the thesis's adaptation time of about 135 time units after a signal
  change.
- The nucleus lag of 0.184 matches the force-balance prediction ω_N v r_N / k_c =
  4.5·0.4/10 = 0.18 at the higher speed.

## Summary

|  | Exp 17 | Exp 8 |
|---|---|---|
| migration | turning every ~5 t.u., random direction | straight line |
| speed (with nucleus) | 1.8–1.9 | 4.5 |
| shape | deformed (max\|H\| ≈ 1.25) | round (max\|H\| ≈ 1.02) |
| sensitivity to noise / initial condition | high | none |
| chemotaxis to a source at distance 6 | reaches it in 2.4 t.u. | biased start, then misses it |

## Notes and next steps
- The signal source position is not in the thesis summary, so (6, 0) is my choice. For
  Exp 8, the more informative test is the thesis's protocol: let the cell polarise,
  then **move the source** and measure the re-orientation time. That needs T ≳ 150.
- Exp 17 reaches a source at distance 6 before it completes a single turn cycle. A
  farther source (e.g. distance 20) would show whether chemotaxis biases the turn
  sequence.
- Only Exp 8 and Exp 17 are documented here. Other experiments of the thesis need its
  full table of variable parameters.
