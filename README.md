# DiffSpring

**Differentiable Simulation for Inverse Parameter Estimation and Optimal Control of Mass–Spring Networks**

Independent research project by Marco Mangini.

DiffSpring is a JAX-based differentiable simulator of damped planar mass–spring networks. It investigates two distinct optimization problems: identifying unknown mechanical parameters from observed trajectories and designing finite-horizon, open-loop control forces for known dynamics. The central question is when minimizing a numerical objective leads to a physically meaningful solution.

**[Read the complete research manuscript (PDF, version 1.0)](paper/DiffSpring_v1.pdf)**

## Methodology

- Graph-based spring networks with viscous damping, fixed boundary conditions and external forcing.
- Semi-implicit Euler integration with `jax.lax.scan` and automatic differentiation through discrete trajectories.
- Gradient-based inverse estimation, sensitivity Jacobians, singular-value analysis, regularization and excitation design.
- Local sensor selection and physically constrained damage reconstruction on a two-dimensional lattice.
- Bounded open-loop force optimization for indirect actuation and sustained target tracking.

## Selected findings

The manuscript reports the following results in controlled synthetic experiments:

| Experiment | Finding |
| --- | --- |
| Gradient verification | Relative discrepancy of 3.63 × 10⁻⁵ between automatic differentiation and centered finite differences in a scalar stiffness test. |
| Noisy 20-spring inverse | A smoothness prior reduces mean stiffness MAE from 1.095 to 0.687 across ten held-out noise realizations. |
| Excitation design | Two independent excitations reduce local Jacobian condition number from 16.19 to 8.27 and mean MAE from 0.632 to 0.491 relative to repeated measurements of the same excitation. |
| Structural identification | Three of 42 grid stiffnesses are structurally unobservable due to fixed–fixed edges. In a calibrated, noiseless six-edge damage test, a damage-only constraint yields a damage-fraction MAE of 6.74 × 10⁻⁶ using four position sensors. |
| Optimal control | Optimizing a final tracking window rather than terminal position reduces window position RMSE from 0.0914 to 0.0121 in the reported known-model experiment. |

These results are specific to the tested configurations; they do not establish global identifiability, robustness to arbitrary model mismatch, or general control optimality. Identification and control are investigated separately.

## Repository structure

```text
src/
    simulator.py         # Spring forces, time integration and controlled rollouts
    systems.py           # Chain and grid construction, rigid-motion removal
notebooks/               # Seven experimental notebooks with saved outputs
paper/
    DiffSpring_v1.pdf    # Complete manuscript
requirements.txt
```

## Experiments

| Notebook | Contents |
| --- | --- |
| [01 — Physics core](notebooks/01_physics_core.ipynb) | Forward simulation and physical validation |
| [02 — Differentiability](notebooks/02_differentiability.ipynb) | Gradient checks and inverse parameter estimation |
| [03 — Control](notebooks/03_control.ipynb) | Differentiable force optimization on a spring chain |
| [04 — Robustness](notebooks/04_robustness.ipynb) | Noise, initialization, inverse landscape and estimated computational work |
| [05 — High-dimensional inverse](notebooks/05_high_dim_inverse.ipynb) | Stiffness-field estimation, local conditioning, regularization and excitation design |
| [06 — 2D grid](notebooks/06_grid_2d.ipynb) | Structural observability, sensor selection and damage reconstruction |
| [07 — Optimal control in 2D](notebooks/07_optimal_control_2d.ipynb) | Bounded indirect actuation, tracking and control trade-offs |

## Getting started

The archived notebooks were saved with Python 3.11.15. Python 3.11 is recommended. From the repository root, using an active Python environment:

```bash
python -m pip install -r requirements.txt
cd notebooks
python -m jupyterlab
```

Open the notebooks in JupyterLab and run each from top to bottom. Start with notebook 01 and follow the numbered order. Launching from `notebooks/` ensures that the existing relative imports of `src` resolve correctly. The observations are generated synthetically within the notebooks; no external dataset is required.

Saved outputs are included for inspection without executing the experiments. The dependency list reflects the imported packages; exact original package versions have not yet been recorded or independently validated in a clean environment.

## Manuscript

[DiffSpring: Differentiable Simulation for Inverse Parameter Estimation and Optimal Control of Mass–Spring Networks](paper/DiffSpring_v1.pdf), complete manuscript, version 1.0. This is an independent research manuscript, not a peer-reviewed publication.
