"""Parameters of the cell participant (passive, adherent, soft membrane in Re = 100 flow).

Overdamped rigid translation under a total fluid force F (per unit depth):
ω v π R = F  →  v = F / (π ω R). Drag at Re = 100 is F ≈ 1.4 (Cd ≈ 1.4), so ω = 20
keeps the downstream drift ≈ 0.02 per time unit (the fluid mesh only morphs, no remeshing).
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))
from params_meinhardt import (  # noqa: E402,F401  (Meinhardt kinetics, used if active)
    gamma, k1, k2, s1, s3, r1, r2, r3, d1, d3, a1_0, a2_0, a3_0, ic_amplitude, ic_seed,
)

R = 1.0
h = 0.05            # membrane element size (≈ fluid face size on the cell, 0.049)
dt = 1e-3           # cell time step (10 sub-steps per preCICE window of 0.01)
omega = 20.0        # adhesion drag
ks = 1.0            # tension (soft, to see the deformation)
kb = 0.1            # bending
active = False      # Meinhardt activity off: passive cell
kp = 2.0            # protrusion (used only if active)
lamb_0 = 1.0
fluid_scale = 1.0   # multiplies the fluid traction
area_min, area_max = 0.1, 100.0
impresion = 100     # snapshot every 0.1 time units
output_dir = "output/passive"
