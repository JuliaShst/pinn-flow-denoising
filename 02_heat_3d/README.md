# 3D heat denoising

Experiment 01 one dimension up. The clean field is the separable sinusoidal
mode u(x,y,z,t) = exp(-λt) sin(πx/Lx) sin(πy/Ly) sin(πz/Lz) with
λ = 3απ², everything else stays the same. The network never sees the clean
field, the initial condition is supervised with the noisy measurements at
t = 0 just like in 01.

## Running

```bash
python run_experiment.py                            # full run, about 20 s on a GPU
python run_experiment.py --epochs 200               # quick check
python run_experiment.py --w-pde 0.5 --w-data 10    # weight sweep
WANDB_MODE=disabled python run_experiment.py        # no run logging
```

## Setup (reference run)

| | |
|---|---|
| Domain | Lx = Ly = Lz = 1, T = 0.5, α = 0.1 |
| Measurements | 12 × 12 × 12 × 6 grid (10368 points), 10% of the signal std, seed 42 |
| Network | 4 hidden layers of 64, tanh |
| Training | Adam, lr 1e-3, 5000 epochs, no L-BFGS phase |
| Loss weights | w_pde = w_bc = w_ic = 1, w_data = 5 |
| Collocation | 6000 interior, 50 per face, 600 initial |

## Output (reference run)

`results/` holds `metrics.json`, `config_snapshot.json` and
`checkpoint.weights.h5`.

| | |
|---|---|
| RMSE of the noisy input | 0.01547 |
| RMSE of the reconstruction | 0.00495 |
| relative L2 error | 2.65% |
| improvement factor | 3.13 |

Every run also writes five working figures into `results/figures/` (gitignored):
the mid-z slice as a comparison panel, line cuts along x, the residual map
on the same slice, loss curves, and a two-panel diagnostic with the energy
decay next to RMSE over time.

Clean / noisy / predicted point clouds for ParaView, animated over t, go
to `results/paraview/` (gitignored).
