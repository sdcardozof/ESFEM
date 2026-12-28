"""Parameters for the Meinhardt 3-variable model simulation.

Kinetics (Hernández-Aristizábal 2021, §3, Eqs. 3.8–3.10):
  a1 — autocatalytic activator      (surface PDE, diffusion d1)
  a2 — global inhibitor             (scalar ODE, space-independent)
  a3 — local inhibitor              (surface PDE, diffusion d3)

  f1 = γ [ se·(a1²/a2 + k1) / ((s3+a3)(1+s1·a1²)) − r1·a1 ]
  f3 = γ [ k2·a1 − r3·a3 ]
  da2/dt = γ·r2·(â1 − a2)   where â1 = mean(a1)

Default: Experiment 17 — spontaneous migration (Table 3.2).
         Set eta_s=0.02, eta_n=0.01, d1=10, d3=20, k2=0.0025
         for Experiment 8 (chemotactic migration).
"""

# Mesh / geometry
h = 0.02         # Characteristic mesh size
R = 1.0           # Circle radius

# Time integration
dt = 1e-3

# ── Fixed kinetic parameters (Table 3.2) ──────────────────────────────────
gamma = 2500.0    # Reaction strength γ
k1    = 0.1       # Basal activator production
s3    = 0.2       # Michaelis-Menten constant (local inhibitor saturation)
r1    = 0.02      # Activator consumption rate / basal se level
r2    = 0.03      # Global inhibitor production/consumption rate
r3    = 0.013     # Local inhibitor consumption rate

# ── Variable parameters — Experiment 17 (spontaneous migration) ───────────
d1    = 1.0       # Activator diffusion
d3    = 2.0       # Local inhibitor diffusion
k2    = 0.005     # Local inhibitor production rate
s1    = 0.005     # Activator saturation constant

# ── Signalling (Eq. 3.10) — set both to 0 for spontaneous migration ───────
eta_s  = 0.0      # Chemotactic signal strength ηs  (0 = spontaneous)
eta_n  = 0.0      # Noise strength ηn               (0 = no noise)
# Signal source position (used only when eta_s > 0)
signal_source = (3.0, 0.0)

# ── Initial conditions ─────────────────────────────────────────────────────
a1_0 = 1.0
a2_0 = 1.0
a3_0 = 1.0
ic_amplitude = 0.05   # Random perturbation amplitude relative to IC value
ic_seed      = 42

# ── Geometry / area-constraint parameters ─────────────────────────────────
lamb_0    = 11
beta1     = 1
beta2     = 1e-3
ks        = 20
kb        = 3
kp        = 2.0   # Protrusion coefficient (scalar; a1 drives protrusion)

# ── Solver / output controls ───────────────────────────────────────────────
tol       = 1e-4
norm_stop = 1e-7
impresion = 100       # Write VTK output every <impresion> steps
ci_steps  = 3         # Steps used in CI smoke test
max_steps = 10000
area_min  = 1e-6
area_max  = 1e2
output_dir = "Meinhardt3V/exp17"
