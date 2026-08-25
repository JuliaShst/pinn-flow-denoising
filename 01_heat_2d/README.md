# 2D heat denoising

The clean field is the separable sinusoidal mode
u(x,y,t) = exp(-λt) sin(πx/Lx) sin(πy/Ly) with λ = 2απ². Gaussian noise is
added on top of it to stand in for measurement error, and the heat equation
is what holds the reconstruction together. The network never sees the clean
field, the initial condition is supervised with the noisy measurements at
t = 0, otherwise the answer would leak in through it.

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
| Domain | Lx = Ly = 1, T = 0.5, α = 0.1 |
| Measurements | 25 × 25 × 11 grid, 10% of the signal std, seed 42 |
| Network | 4 hidden layers of 64, tanh |
| Training | Adam, lr 1e-3, 5000 epochs, no L-BFGS phase |
| Loss weights | w_pde = w_bc = w_ic = 1, w_data = 5 |
| Collocation | 5000 interior, 100 per boundary, 500 initial |

The physics term acts as a regulariser here, it pulls the reconstruction
towards a smooth solution of the equation. `--w-pde` and `--w-data` change
that balance, `--alpha` and `--noise` change the problem itself.

## Output (reference run)

`results/` holds `metrics.json`, `config_snapshot.json` and
`checkpoint.weights.h5`.

| | |
|---|---|
| RMSE of the noisy input | 0.02162 |
| RMSE of the reconstruction | 0.00522 |
| relative L2 error | 1.62% |
| improvement factor | 4.14 |

Every run also writes five working figures into `results/figures/` (gitignored): the
comparison panel, line profiles, the residual map, loss curves and the
thermal energy decay.


Clean / noisy / predicted point clouds for ParaView, animated over t, go
to `results/paraview/` (gitignored).
