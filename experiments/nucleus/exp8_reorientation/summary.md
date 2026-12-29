# exp8_reorientation: summary

Script `Meinhardt_nucleus.py`, base `params_nucleus`, T = 150.

| Run | params | Result | A err | A_N err | speed | net disp. | persistence | chemotactic index | nucleus lag | stretch [min, max] | min gap | max\|H\| | turns | period | mean \|turn\| | zigzag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_switch | eta_s=0.02 | completed | 3e-11 | 3e-10 | 4.53 | 670.2 | 0.99 | – | 0.185 | [-0.18, +0.19] | 0.420 | 1.02 | 0 | – | –° | – |
| switch90 | eta_s=0.02, switch_time=15, switch_angle=90, max_steps=100000 | stopped t=100.00 | 5e-15 | 7e-15 | 4.52 | 404.6 | 0.90 | – | 0.185 | [-0.18, +0.19] | 0.420 | 1.02 | 0 | – | –° | – |
| switch180 | eta_s=0.02, switch_time=15, switch_angle=180 | completed | 7e-11 | 1e-09 | 4.52 | 345.2 | 0.51 | – | 0.185 | [-0.18, +0.19] | 0.420 | 1.02 | 0 | – | –° | – |
| switch180_strong | eta_s=0.2, switch_time=15, switch_angle=180 | completed | 8e-12 | 6e-11 | 4.72 | 514.2 | 0.73 | – | 0.194 | [-0.19, +0.20] | 0.409 | 1.02 | 0 | – | –° | – |

speed = mean membrane-centroid speed for t > 2; nucleus lag = mean distance of the nucleus centroid behind the membrane centroid along the direction of motion (t > 2); chemotactic index = displacement toward the source / path length (+1 = straight to the source, only for runs with a signal); stretch = spring length − rest length; min gap = smallest membrane–nucleus node distance; turns/period/zigzag as in the ks/kb study.

## Stopped runs

- **switch90**: successful simulation
