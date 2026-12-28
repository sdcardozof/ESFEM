# Meinhardt Model for Cell Polarisation & Migration

> Reference: Hernández-Aristizábal, D. (2021). *Simulation of Chemotactic Migration of a Crawling Cell by Finite Elements in a Two-dimensional Framework*. Universidad Nacional de Colombia. Chapter 3.

---

## 1. Domain Setup

- **Ω(t) ∈ ℝ² × [0,T]**: 2D evolving domain representing the cell (cytoplasm)
- **Γ(t)**: boundary of Ω(t), a 2D evolving hypersurface representing the plasma membrane
- Initial domain: circle of radius 1 centred at (0,0)

---

## 2. Plasma-Membrane System (on Γ(t)) — Meinhardt RDS

### 2.1 General reaction-diffusion on evolving surface (Eq. 3.8)

```
∂•aₖ + aₖ ∇_Γ · v − dₖ Δ_Γ aₖ = fₖ(a)
```

Where:
- `∂•aₖ = ∂aₖ/∂t + v · ∇_Γ aₖ` (material derivative)
- `∇_Γ` = tangential gradient operator (projection of ∇ onto Γ)
- `Δ_Γ` = Laplace-Beltrami operator
- `v` = material velocity

### 2.2 Meinhardt model (Eq. 3.9)

Three variables: `a1` (autocatalytic activator), `a2` (global inhibitor), `a3` (local inhibitor).

**Activator a1** (space-dependent, on Γ(t)):
```
∂•a1 + a1 ∇_Γ · v − d1 Δ_Γ a1 = γ * [ se * (a1² / a2 + k1) / ((s3 + a3)(1 + s1 * a1²)) − r1 * a1 ]
```

**Global inhibitor a2** (space-independent ODE):
```
da2/dt = γ * (r2 * â1 − r2 * a2)
```
where `â1` is the average (mean) value of `a1` over Γ(t).

**Local inhibitor a3** (space-dependent, on Γ(t)):
```
∂•a3 + a3 ∇_Γ · v − d3 Δ_Γ a3 = γ * (k2 * a1 − r3 * a3)
```

### 2.3 Signalling parameter se (Eq. 3.10)

```
se = r1 * (1 + ηs * |Γ(t)| / Hx²(x)) * (1 + ηn * RND)
```

Where:
- `ηs` = strength of chemotactic signal
- `ηn` = noise strength
- `|Γ(t)|` = size (length) of the membrane at time t
- `Hx(x)` = distance from point x on the membrane to the signalling source point
- `RND` = random number
- For **spontaneous migration**: set `ηs = 0` and `ηn = 0`

---

## 3. Cytoplasmic Polarisation (in Ω(t)) — Bulk equation

### 3.1 Full time-dependent model (Eqs. 3.11–3.12)

```
∂ab/∂t + ∇·(v * ab) = db Δab − Cb * ab    in Ω(t)
ab = a3                                      on Γ(t)   (Dirichlet BC)
```

### 3.2 Simplified steady-state version used in implementation (Eqs. 3.25–3.26)

```
0 = db Δab − Cb * ab    in Ω
ab = a3                  on Γ
```

> Note: The thesis simplified to steady-state to reduce computational cost.
> The boundary condition uses `a3` (local inhibitor) because its profile is smoother than `a1` and unlike `a2` it is space-dependent.

---

## 4. Mechanical Model (in Ω(t) and on Γ(t))

### 4.1 Momentum equation (Eqs. 3.13–3.14)

```
∇·(σ(∇u) − σp(ab) + σc(λ)) = Ψ * u       in Ω(t)
(σ − σp + σc) · n = T = λ * δ * κ           on Γ(t)
```

Where:
- `σ` = Cauchy stress (plane stress, Hooke's law)
- `σp` = protrusive stress (driven by actin variable `ab`)
- `σc` = contractile stress (driven by area-control variable `λ`)
- `Ψ` = elastic constant ~ adhesion strength
- `κ` = mean curvature vector: `κ = −Δ_Γ x`
- `δ` = membrane rigidity proportionality factor

### 4.2 Constitutive relations (Eqs. 3.16–3.19)

**Plane-stress Hooke's law:**
```
σ = D * ε

D = E/(1−ν²) * [[1,  ν,    0     ],
                  [ν,  1,    0     ],
                  [0,  0, (1−ν)/2  ]]
```

**Protrusive stress:**
```
σp = ab * D * [ε0, ε0, 0]ᵀ
```

**Contractile stress:**
```
σc = λ * D * [ε0, ε0, 0]ᵀ
```

### 4.3 Area-control variable λ (Eq. 3.20)

```
dλ/dt = β1 * λ * (A − A0 + dA/dt) / (A0 * (λ + β1)) − β2 * λ
λ(t=0) = λ0
```

Where:
- `A` = current area of Ω
- `A0` = initial area of Ω
- `dA/dt` = rate of change of area

---

## 5. Parameters

### 5.1 Meinhardt RDS — Fixed parameters (Table 3.2)

| Parameter | Value  | Description                              |
|-----------|--------|------------------------------------------|
| γ         | 2500   | Reaction strength                        |
| k1        | 0.1    | Basic production of activator            |
| s3        | 0.2    | Michaelis-Menten constant                |
| r1        | 0.02   | Consumption rate of activator            |
| r2        | 0.03   | Production/consumption rate of global inh.|
| r3        | 0.013  | Consumption rate of local inhibitor      |
| ηs        | 0.02   | Chemotactic signal strength              |
| ηn        | 0.01   | Noise strength                           |
| a10       | 1.0    | Initial condition for a1                 |
| a20       | 1.0    | Initial condition for a2                 |
| a30       | 1.0    | Initial condition for a3                 |

### 5.2 Meinhardt RDS — Variable parameters

**Experiment 8 (used for chemotactic migration):**

| Parameter | Value  |
|-----------|--------|
| k2        | 0.0025 |
| s1        | 0.005  |
| d1        | 10     |
| d3        | 20     |

**Experiment 17 (used for spontaneous migration, with ηs=0, ηn=0):**

| Parameter | Value  |
|-----------|--------|
| k2        | 0.005  |
| s1        | 0.005  |
| d1        | 1      |
| d3        | 2      |

### 5.3 Biomechanical model parameters (Table 3.3)

| Parameter | Value    | Description                                  |
|-----------|----------|----------------------------------------------|
| Ψ         | 0.1      | Adhesion elastic constant                    |
| ν         | 0.45     | Poisson's ratio                              |
| E         | 1        | Young's modulus                              |
| δ         | 0.001    | Membrane rigidity proportionality            |
| β1        | 0.2      | Area-control parameter                       |
| β2        | 0.001    | Area-control parameter                       |
| λ0        | 2.0      | Initial value of λ                           |
| Q*min     | 0.55     | Minimum allowed element quality              |
| Itemax    | 10       | Max smoothing iterations                     |
| Itetol    | 0.001    | Smoothing iteration tolerance                |
| ε0        | 0.000025 | Protrusive/contractile strain proportionality|

### 5.4 Discretisation

| Parameter         | Value |
|-------------------|-------|
| τ (time step)     | 0.001 |
| Surface nodes     | 2000  |
| Bulk mesh size    | 0.025 |

---

## 6. Reaction Terms Summary (for implementation)

For use in FEniCS weak forms, the **reaction terms** (right-hand sides) are:

```python
# Activator a1
f1 = gamma * (se * (a1**2 / a2 + k1) / ((s3 + a3) * (1 + s1 * a1**2)) - r1 * a1)

# Global inhibitor a2 (ODE, Forward Euler)
a2_new = (a2_old + gamma * tau * r2 * a1_mean) / (1 + gamma * tau * r2)

# Local inhibitor a3
f3 = gamma * (k2 * a1 - r3 * a3)
```

---

## 7. Numerical Method Overview

1. **Surface PDEs (a1, a3)**: Evolving Surface Finite Element Method (ESFEM) with Backward Euler (Eq. 3.23)
2. **Global inhibitor (a2)**: Forward Euler (Eq. 3.24)
3. **Bulk variable (ab)**: Standard linear FEM on triangulation (steady-state solve each step)
4. **Mechanical (u, κ)**: Standard linear FEM (plane stress) + quadratic FEM for curvature
5. **Area control (λ)**: Forward Euler (Eq. 3.33)
6. **Mesh management**: de Boor equidistribution (surface) + Durand smoothing (bulk) + Engwirda remeshing (fallback)

### Algorithm per time step:
1. Solve a1, a3 on Γ via ESFEM (implicit, Newton-Raphson for nonlinear a1)
2. Update a2 via Forward Euler
3. Solve ab in Ω (steady-state FEM with Dirichlet BC = a3)
4. Solve mechanical system for u and κ
5. Update λ via Forward Euler
6. Move mesh, apply smoothing/remeshing if needed

---

## 8. Key Behaviours to Expect

- **Chemotactic migration (Exp. 8)**: Single travelling wave along membrane, directional movement toward signal source, round-like cell shape, adaptation when signal source changes
- **Spontaneous migration (Exp. 17)**: Two competing pseudopods, zigzag trajectory with directional persistence, more deformation than chemotactic case
- **Polarisation time**: ~1.1 time units to reach stable polarised state from homogeneous initial condition
- **Adaptation time**: ~135 time units to reorient after signal change (from t=15 to t≈150)
