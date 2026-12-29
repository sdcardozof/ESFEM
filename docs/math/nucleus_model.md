# Cell with an elastic nucleus: membrane–nucleus spring coupling

Implementation: `Meinhardt_nucleus.py` (parameters `params_nucleus.py`).
Extends the single-membrane model of `Meinhardt_v3.py`.

## 1. Geometry

- Membrane Γ(t): closed curve with enclosed area |Ω(t)|. It starts as a circle of radius R = 1.
- Nucleus Γ_N(t) ⊂ Ω(t): closed curve with enclosed area |Ω_N(t)|. It starts as a
  concentric circle of radius r_N (default 0.4, i.e. 16 % of the cell area).

Discretisation: both curves use quadratic (P2) Lagrange elements. The nucleus mesh is
the membrane mesh scaled by r_N/R. Node *i* of the membrane and node *i* of the nucleus
therefore start on the same ray from the centre. This pairing is fixed for the whole
simulation and defines the springs ("spokes").

> Implementation note: the nucleus mesh must have its **own** `ufl.Mesh` domain. If it
> reuses the membrane's, forms written on the membrane silently integrate over the
> nucleus, because UFL identifies meshes by domain.

## 2. Springs

For each pair (X_i on Γ, Y_i on Γ_N):

    d_i = X_i − Y_i,   ℓ_i = |d_i|,   e_i = d_i/ℓ_i,   s_i = ℓ_i − L₀,   L₀ = R − r_N

Hookean force densities, per unit length of the curve they act on:

    on the membrane:   f_M(X_i) = −k_c s_i e_i
    on the nucleus:    f_N(Y_i) = +k_c s_i e_i · w_M,i / w_N,i

Here w_·,i = ∫ φ_i ds are the lumped (nodal) arclength weights. With them,
Σ_i w_N,i f_N(Y_i) = −Σ_i w_M,i f_M(X_i): the total force on the nucleus is exactly
minus the total force on the membrane (action–reaction), although the nucleus is
about 1/r_N times shorter.

k_c has units of force per unit membrane length per unit stretch. A stretched spring
(s_i > 0) pulls the membrane inward and the nucleus outward, toward each other.

## 3. Laws of motion

Both curves follow the overdamped evolution law of the thesis (Table 2.1), with the
spring force added:

    membrane:        V   · ν   = kp a₁ − ks H   + kb(Δ_Γ H − ½H³)          + λ   + f_M · ν
    nucleus:   ω_N  V_N · ν_N  =       − ks_N H_N + kb_N(Δ_Γ H_N − ½H_N³) + λ_N + f_N · ν_N

- λ and λ_N enforce |Ω(t)| = |Ω(0)| and |Ω_N(t)| = |Ω_N(0)|. Each is found every step
  by Newton's method with the two-RHS trick (Bonito–Nochetto–Pauletti 2010), exactly as
  for the membrane in `Meinhardt_v3.py`.
- ω_N is a drag coefficient of the nucleus relative to the membrane (ω = 1).
- The nucleus carries no reaction–diffusion. It moves only through the springs and its
  own tension and bending.
- The membrane RDS (a₁, a₂, a₃) is unchanged.

## 4. Time stepping

At step m → m+1:

1. Compute the spring forces f_M, f_N from the step-m positions (explicit).
2. Membrane BGN solve for (X^{m+1}, H^{m+1}), with f_M·ν φ on the right-hand side, and λ^{m+1} by Newton.
3. Nucleus BGN solve for (Y^{m+1}, H_N^{m+1}), with f_N·ν_N φ on the right-hand side, and λ_N^{m+1} by Newton.
4. Meinhardt RDS on the new membrane, then the a₂ ODE (as in v3).
5. Checks: stop if the nucleus is not strictly inside the membrane polygon.

Explicit springs are stable roughly for τ·k_c ≲ 1 on the membrane and
τ·k_c/(ω_N r_N) ≲ 1 on the nucleus (k_c ≲ 400 at τ = 1e-3, r_N = 0.4).

## 5. Equilibrium values (unit circle and concentric nucleus, no stretch)

The area multipliers settle to the circle force balance:

    λ   ≈ ks − kp⟨a₁⟩ − ½kb          (H = 1)
    λ_N ≈ ks_N/r_N − ½kb_N/r_N³       (H_N = 1/r_N)

With the defaults, λ_N = 50 − 23.44 = 26.56. This matches the simulation exactly.

## 6. Limitations

- **Only normal force components move the curves.** The BGN scheme has no tangential
  force, so the springs cannot transmit torque, and the nucleus cannot rotate relative
  to the membrane through the springs.
- **The spoke pairing is by node index.** The BGN tangential redistribution keeps nodes
  roughly equally spaced on both curves, so a spoke links points at the same relative
  arclength position, not fixed material points.
- **No cytoplasm.** The space between the curves has no flow or pressure. Contact is
  only detected, not resolved: the run stops if the nucleus leaves the cell.

## 7. Verification

- With k_c = 0 and contact checking off, the membrane reproduces `Meinhardt_v3.py` to
  ≤ 1e-11 (Area, λ, a₂ over 400 steps). The nucleus stays exactly at the origin with
  exact area and λ_N = 26.5625.
- Both areas are conserved to machine precision in coupled runs.
