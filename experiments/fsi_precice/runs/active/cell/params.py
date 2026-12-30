"""Active Meinhardt cell (Exp 17 kinetics and mechanics) migrating in Re = 100 flow.

Co-moving frame (the fluid window follows the cell). Fluid drag on the cell at U0 = 1 is
≈ 2.3, i.e. a drift ≈ F/(π ω R) ≈ 0.7 against an active speed ≈ 2.7: the flow biases but
does not dominate migration.
"""
from params_cell import *  # noqa: F401,F403
from params_meinhardt import kp as _kp, ks as _ks, kb as _kb, lamb_0 as _l0  # noqa: E402

active = True
omega = 1.0
ks, kb, kp, lamb_0 = _ks, _kb, _kp, _l0    # 20, 3, 2, 11
h = 0.03                                    # finer membrane for the RDS pattern
comoving = True
U0, t_ramp = 1.0, 1.0
gust = None                                 # the polarised cell breaks the symmetry itself
impresion = 250
output_dir = "output"
