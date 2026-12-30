"""Passive soft cell in Re = 100 flow, co-moving frame, transverse gust to trigger shedding.

Lower adhesion than params_cell (ω = 5 instead of 20) so the cell responds visibly to the
oscillating wake; the co-moving frame lets it drift downstream without wrecking the mesh.
"""
from params_cell import *  # noqa: F401,F403

omega = 5.0
ks, kb = 1.0, 0.1
comoving = True
U0, t_ramp = 1.0, 1.0
gust = (0.3, 3.0, 5.0)     # transverse gust U_y = 0.3 sin² over t in [3, 5]
impresion = 250            # cell snapshot every 0.25
output_dir = "output"
