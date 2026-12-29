# meinhardt_params: summary

Script `Meinhardt_nucleus.py`, base `params_nucleus`, T = 25.

| Run | params | Result | A err | A_N err | speed | net disp. | persistence | chemotactic index | nucleus lag | stretch [min, max] | min gap | max\|H\| | turns | period | mean \|turn\| | zigzag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exp17 |  | completed | 1e-13 | 7e-13 | 1.88 | 4.6 | 0.09 | – | 0.077 | [-0.13, +0.21] | 0.473 | 1.23 | 5 | 4.95 | 76° | 0.00 |
| exp17_seed1 | ic_seed=1 | completed | 1e-13 | 8e-13 | 1.80 | 2.1 | 0.04 | – | 0.073 | [-0.12, +0.20] | 0.475 | 1.25 | 4 | 4.93 | 76° | 0.00 |
| exp17_seed2 | ic_seed=2 | completed | 2e-13 | 1e-12 | 1.77 | 24.9 | 0.51 | – | 0.073 | [-0.13, +0.21] | 0.475 | 1.25 | 4 | 5.13 | 78° | 0.67 |
| exp17_noise | eta_n=0.01 | completed | 3e-13 | 1e-12 | 1.88 | 30.5 | 0.58 | – | 0.077 | [-0.13, +0.21] | 0.473 | 1.24 | 5 | 4.92 | 77° | 0.67 |
| exp17_chemo | eta_s=0.02, eta_n=0.01 | stopped t=2.43 | 3e-15 | 8e-15 | 2.72 | 4.5 | 0.77 | +0.77 | 0.105 | [-0.14, +0.20] | 0.457 | 1.25 | 1 | – | –° | – |
| exp8_spont | k2=0.0025, d1=10, d3=20 | completed | 9e-12 | 6e-11 | 4.50 | 111.0 | 1.00 | – | 0.184 | [-0.18, +0.19] | 0.421 | 1.02 | 0 | – | –° | – |
| exp8_noise | k2=0.0025, d1=10, d3=20, eta_n=0.01 | completed | 8e-12 | 5e-11 | 4.50 | 111.0 | 1.00 | – | 0.184 | [-0.18, +0.19] | 0.421 | 1.02 | 0 | – | –° | – |
| exp8_chemo | k2=0.0025, d1=10, d3=20, eta_s=0.02, eta_n=0.01 | completed | 7e-12 | 5e-11 | 4.50 | 110.6 | 1.00 | +0.81 | 0.184 | [-0.18, +0.19] | 0.420 | 1.02 | 0 | – | –° | – |

speed = mean membrane-centroid speed for t > 2; nucleus lag = mean distance of the nucleus centroid behind the membrane centroid along the direction of motion (t > 2); chemotactic index = displacement toward the source / path length (+1 = straight to the source, only for runs with a signal); stretch = spring length − rest length; min gap = smallest membrane–nucleus node distance; turns/period/zigzag as in the ks/kb study.

## Stopped runs

- **exp17_chemo**: reached the signal source at t=2.4300
