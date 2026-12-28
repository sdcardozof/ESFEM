"""User-editable parameters for Meinhardt_v1.py."""

# Mesh / time step
h = 0.002
R = 1.0
dt = 1e-3

# Schnakenberg kinetics
k1 = 0.1
k2 = 1.2
gamma = 10.0
d1 = 0.5
d2 = 50.0

# Geometry / constraint parameters
beta1 = 1e-2
beta2 = 1e-7
ks = 2.0
kb = 2.0
kp_values = (-2.0, 1.0)

# Solver / output controls
tol = 1e-4
norm_stop = 0.1e-6
impresion = 100
ci_steps = 3
max_steps = 10000
area_min = 1e-6
area_max = 1e2
output_dir = "Schnakenberg2O/testdt"
