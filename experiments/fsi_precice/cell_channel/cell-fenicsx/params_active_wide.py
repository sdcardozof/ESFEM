"""Active Meinhardt cell in flow — wide window (H = 8) and frame force in OpenFOAM."""
from params_active import *  # noqa: F401,F403

domain = (-8.0, 20.0, 8.0)   # must match MESH_ARGS of the fluid mesh
include_fk = False           # frame force handled by OpenFOAM (system/fvOptions)
