# 2D Navier-Stokes denoising in a channel

The reference is steady Poiseuille flow between two plates,
u(y) = 4·U_max·(y/H)(1 − y/H), v = 0, p(x) = (∂p/∂x)·x with
∂p/∂x = −8νU_max/H². Gaussian noise with σ = 0.1 is added to the velocity
components, and the network cleans them up against the steady
incompressible NS equations.

Unlike the heat experiments this problem is vectorial, nonlinear and has
three unknown fields. The pressure is missing from the data, exactly as it
is in MRI measurements, so the network has to infer it from the equations
alone.

## Running

```bash
python data/generate_data.py                        # writes clean/noisy csv + vtp
python run_experiment.py                            # full run, about 45 s on a GPU
python run_experiment.py --epochs 500 --no-lbfgs    # quick check
python run_experiment.py --w-pde 0.5 --w-data 10    # weight sweep
WANDB_MODE=disabled python run_experiment.py        # no run logging
```

The generated data is not tracked. When the csv files are missing the
experiment builds the same data inline from the same seed.

## Setup (reference run)

| | |
|---|---|
| Domain | L = 1, H = 0.5, ν = 0.01, ρ = 1, U_max = 1 |
| Measurements | 30 × 20 grid (600 points), σ = 0.1 on (u, v) only, seed 42 |
| Network | 4 hidden layers of 64, tanh |
| Training | Adam 10000 epochs at lr 1e-3, then L-BFGS-B, 1500 iterations |
| Loss weights | w_pde = 1, w_data = 5, w_bc = 10 |
| Residual weights | Ru = Rv = 1, Rc = 5 |
| Boundary weights | walls 10, inlet 5, no condition on the outlet |
| Collocation | 5000 interior, 100 per wall, 50 on the inlet |

## Output (reference run)

`results/` holds `metrics.json`, `config_snapshot.json` and
`checkpoint.weights.h5`.

| | |
|---|---|
| RMSE of the noisy input | 0.09887 |
| RMSE of the reconstruction | 0.00454 |
| relative L2 error | 0.90% |
| improvement factor | 21.8 |

Every run also writes five working figures into `results/figures/` (gitignored):
the comparison panel, the velocity profile at mid-channel, residual maps of
all three equations, loss curves, and the pressure diagnostic that puts the
recovered field next to the analytical one.

Clean / noisy / predicted point clouds for ParaView go to
`results/paraview/` (gitignored).
