"""Experiment 17 (spontaneous migration), extended to T = 50.

Identical to params_meinhardt.py except for the run length and output directory.
"""

from params_meinhardt import *  # noqa: F401,F403

max_steps  = 50000                 # T = max_steps * dt = 50
output_dir = "Meinhardt3V/exp17_T50"
impresion  = 250                   # VTK frame every t = 0.25 → 201 frames
