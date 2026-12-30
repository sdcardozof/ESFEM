# Active cell with and without flow (seed ensemble)

Window t = 2 … 15. Flow: Re = 100, U0 = 1 along +x (co-moving FSI, frame force in OpenFOAM). No flow: Meinhardt_v3, same cell (h = 0.03).

| case | seed | T | speed | persistence | net disp. | mean v_x | upstream fraction | cos(angle to flow) |
|---|---|---|---|---|---|---|---|---|
| flow | seed1 | 15.0 | 1.36 | 0.57 | 10.1 | -0.06 | 0.65 | -0.07 |
| flow | seed2 | 15.0 | 1.70 | 0.80 | 17.7 | +1.29 | 0.02 | +0.94 |
| flow | seed3 | 15.0 | 1.67 | 0.92 | 19.8 | +1.21 | 0.02 | +0.79 |
| flow | seed4 | 15.0 | 1.75 | 0.78 | 17.6 | +1.36 | 0.00 | +1.00 |
| flow | seed42 | 15.0 | 1.14 | 0.35 | 5.3 | -0.39 | 0.81 | -0.97 |
| flow | seed5 | 15.0 | 1.64 | 0.53 | 11.3 | +0.86 | 0.23 | +0.99 |
| no flow | seed1 | 15.0 | 2.75 | 0.61 | 21.8 | +1.59 | 0.12 | +0.95 |
| no flow | seed2 | 15.0 | 2.53 | 0.57 | 18.6 | -0.48 | 0.63 | -0.34 |
| no flow | seed3 | 15.0 | 2.74 | 0.48 | 16.9 | -1.16 | 0.79 | -0.89 |
| no flow | seed4 | 15.0 | 2.77 | 0.46 | 16.6 | -1.09 | 0.81 | -0.85 |
| no flow | seed42 | 15.0 | 2.59 | 0.57 | 19.1 | +0.16 | 0.54 | +0.11 |
| no flow | seed5 | 15.0 | 2.75 | 0.48 | 17.0 | -0.82 | 0.83 | -0.62 |

**Ensemble mean ± s.d.**

| case | n | speed | persistence | vx_mean | upstream | cos_flow |
|---|---|---|---|---|---|---|
| flow | 6 | +1.54 ± 0.24 | +0.66 ± 0.21 | +0.71 ± 0.75 | +0.29 ± 0.36 | +0.45 ± 0.81 |
| no flow | 6 | +2.69 ± 0.10 | +0.53 ± 0.06 | -0.30 ± 1.04 | +0.62 ± 0.27 | -0.27 ± 0.70 |
