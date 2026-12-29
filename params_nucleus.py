"""Parameters for Meinhardt_nucleus.py: Exp 17 cell + elastic nucleus on springs.

Membrane and RDS parameters are those of params_meinhardt.py (Experiment 17).
"""

from params_meinhardt import *  # noqa: F401,F403

# ── Nucleus geometry and mechanics ─────────────────────────────────────────
r_N     = 0.4     # nucleus radius (cell radius R = 1): nucleus area = 16 % of the cell
ks_N    = 20.0    # nucleus tension (same as membrane ks)
kb_N    = 3.0     # nucleus bending (same as membrane kb)
omega_N = 1.0     # nucleus drag coefficient relative to membrane (ω = 1)

# ── Springs (membrane ↔ nucleus "spokes") ──────────────────────────────────
k_c     = 10.0    # stiffness: force per unit membrane length per unit stretch.
                  # Protrusion force varies by ≈ kp·Δa1 ≈ 11, so k_c = 10 makes a
                  # stretch of ~1 comparable to it. Explicit-in-time: needs
                  # dt·k_c/(omega_N·r_N) ≲ 1 → k_c ≲ 400 at dt = 1e-3.
stop_on_contact = True   # stop if the nucleus leaves the membrane

# ── Run control ────────────────────────────────────────────────────────────
max_steps  = 25000        # T = 25
impresion  = 250          # VTK + snapshot every t = 0.25
output_dir = "Nucleus/kc10"
