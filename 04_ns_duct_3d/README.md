# 3D Navier-Stokes denoising in a duct

The three-dimensional counterpart of the channel in experiment 03. The
reference is the product of two parabolas,
u(y,z) = 16·U_max·(y/H)(1 − y/H)(z/W)(1 − z/W), v = w = 0, and σ = 0.1
Gaussian noise goes on all three velocity components.

The difference against 03 is that this reference is only approximate. Its
Laplacian is not constant, so no choice of pressure satisfies the momentum
equation exactly and the residual stays small but nonzero even for a perfect
reconstruction. Continuity it does satisfy exactly, since u does not depend
on x and v = w = 0. The exact solution for a rectangular duct is an infinite
series and adds nothing to the benchmark.

## Running

```bash
python data/generate_data.py                        # writes clean/noisy csv + vtp
python run_experiment.py                            # full run, about 90 s on a GPU
python run_experiment.py --epochs 500 --no-lbfgs    # quick check
python run_experiment.py --w-pde 0.5 --w-data 10    # weight sweep
WANDB_MODE=disabled python run_experiment.py        # no run logging
```

The generated data is not tracked. When the csv files are missing the
experiment builds the same data inline from the same seed.

## Setup (reference run)

| | |
|---|---|
| Domain | L = 1, H = W = 0.5, ν = 0.01, ρ = 1, U_max = 1 |
| Measurements | 15 × 12 × 12 grid (2160 points), σ = 0.1 on (u, v, w), seed 42 |
| Network | 4 hidden layers of 64, tanh |
| Training | Adam 10000 epochs at lr 1e-3, then L-BFGS-B, 1500 iterations |
| Loss weights | w_pde = 1, w_data = 5, w_bc = 10 |
| Residual weights | Ru = Rv = Rw = 1, Rc = 5 |
| Boundary weights | walls 10, inlet 5, no condition on the outlet |
| Collocation | 8000 interior, 100 per wall, 100 on the inlet |

## Output (reference run)

`results/` holds `metrics.json`, `config_snapshot.json` and
`checkpoint.weights.h5`.

| | |
|---|---|
| RMSE of the noisy input | 0.09976 |
| RMSE of the reconstruction | 0.01344 |
| relative L2 error | 4.76% |
| improvement factor | 7.42 |

Every run also writes five working figures into `results/figures/` (gitignored):
the mid-z comparison panel, the duct profile cut, residual maps of all four
equations, loss curves, and a diagnostic with the centerline pressure next to
the per-component errors.

Clean / noisy / predicted point clouds for ParaView go to
`results/paraview/` (gitignored).
