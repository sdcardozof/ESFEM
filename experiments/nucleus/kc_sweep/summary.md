# kc_sweep: summary

Script `Meinhardt_nucleus.py`, base `params_nucleus`, T = 25.

| Run | params | Result | A err | A_N err | speed | net disp. | persistence | chemotactic index | nucleus lag | stretch [min, max] | min gap | max\|H\| | turns | period | mean \|turn\| | zigzag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kc0 | k_c=0 | stopped t=0.33 | 4e-16 | 4e-16 | – | 0.6 | 0.99 | – | – | [-0.60, +0.69] | 0.000 | 1.19 | 0 | – | –° | – |
| kc1 | k_c=1 | stopped t=0.36 | 6e-16 | 4e-16 | – | 0.8 | 0.99 | – | – | [-0.60, +0.69] | 0.001 | 1.19 | 0 | – | –° | – |
| kc3 | k_c=3 | stopped t=0.56 | 1e-15 | 2e-15 | – | 1.5 | 0.99 | – | – | [-0.60, +0.66] | 0.000 | 1.18 | 0 | – | –° | – |
| kc5 | k_c=5 | completed | 9e-14 | 7e-13 | 1.88 | 4.6 | 0.09 | – | 0.156 | [-0.29, +0.36] | 0.313 | 1.24 | 5 | 4.95 | 75° | 0.00 |
| kc7 | k_c=7 | completed | 1e-13 | 7e-13 | 1.88 | 4.6 | 0.09 | – | 0.110 | [-0.19, +0.28] | 0.407 | 1.24 | 5 | 4.95 | 76° | 0.00 |
| kc10 | k_c=10 | completed | 1e-13 | 7e-13 | 1.88 | 4.6 | 0.09 | – | 0.077 | [-0.13, +0.21] | 0.473 | 1.23 | 5 | 4.95 | 76° | 0.00 |
| kc30 | k_c=30 | completed | 4e-13 | 3e-12 | 1.85 | 23.1 | 0.45 | – | 0.025 | [-0.05, +0.10] | 0.550 | 1.22 | 5 | 5.06 | 79° | 0.33 |
| kc100 | k_c=100 | completed | 1e-13 | 8e-13 | 1.87 | 10.3 | 0.20 | – | 0.008 | [-0.02, +0.04] | 0.577 | 1.17 | 5 | 4.91 | 78° | 0.25 |
| kc10_soft | k_c=10, ks_N=5, kb_N=0.5 | completed | 9e-14 | 7e-13 | 1.87 | 4.6 | 0.09 | – | 0.077 | [-0.13, +0.21] | 0.471 | 1.24 | 5 | 4.95 | 76° | 0.00 |
| kc10_drag5 | k_c=10, omega_N=5 | completed | 3e-14 | 2e-13 | 0.90 | 2.2 | 0.08 | – | 0.181 | [-0.34, +0.41] | 0.261 | 1.23 | 5 | 4.94 | 76° | 0.00 |

speed = mean membrane-centroid speed for t > 2; nucleus lag = mean distance of the nucleus centroid behind the membrane centroid along the direction of motion (t > 2); chemotactic index = displacement toward the source / path length (+1 = straight to the source, only for runs with a signal); stretch = spring length − rest length; min gap = smallest membrane–nucleus node distance; turns/period/zigzag as in the ks/kb study.

## Stopped runs

- **kc0**: nucleus left the membrane at t=0.3300
- **kc1**: nucleus left the membrane at t=0.3580
- **kc3**: nucleus left the membrane at t=0.5640
