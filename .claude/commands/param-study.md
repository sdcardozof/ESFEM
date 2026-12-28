---
name: param-study
description: Design and run systematic parameter studies for the cell motility model. Generates experiment configs, runs simulations, and produces comparison plots.
agent: numerical-analysis
---

# Parameter Study Workflow

## Step 1: Define Study
- Which parameter(s) are being varied?
- What is the baseline configuration? (reference a specific experiment from thesis)
- What is the expected effect? (cite relevant literature or thesis section)
- How many experiments? Use logarithmic spacing for parameters spanning orders of magnitude.

## Step 2: Generate Configs
Create YAML config files in `experiments/parameter_studies/`:
```yaml
experiment_name: "lambda0_sweep"
baseline: "table_4_1"  # reference
parameter_varied: "lambda_0"
values: [0.01, 0.05, 0.1, 0.15, 0.5, 1.0]
fixed_params:
  beta1: 1.0
  beta2: 0.001
  kp: [0.15, 0.0]
  ks: 0.002
  kb: 0.0005
  d1: 1
  d2: 10
  gamma: 100
  k1: 0.1
  k2: 0.9
  tau: 0.001
  T_f: 100
  n_elements: 3430
```

## Step 3: Run & Monitor
For each experiment, track and save:
- A(t), λ(t) time series
- Centroid trajectory (x_c(t), y_c(t))
- h_max(t)
- Species extrema: max(a1), min(a1), max(a2), min(a2)
- Number of peaks at final time
- Runtime and convergence info
- Whether simulation completed or crashed (and at what time)

## Step 4: Summary Table
Generate a summary table in the format of thesis Tables 4.2–4.3:
| Experiment | param_value | A_f | λ_f | n_peaks | Result |

## Step 5: Comparison Plots
- Overlay A(t) curves for all parameter values (like Fig. 4.2)
- Overlay λ(t) curves
- Centroid trajectories side by side (like Fig. 4.7)
- h_max evolution comparison
