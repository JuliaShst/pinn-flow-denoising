# 3D Navier-Stokes denoising in an S-shaped tube

Experiment 04 on a curved geometry, which is what real vessels look like.
The tube has a circular cross-section of radius R = 0.15 and its axis is an
S: three straight pieces of length 0.4, 0.3 and 0.4 joined by two
quarter-circle bends of radius 0.2, about 1.73 long in total.

The reference is not written in (x, y, z) but relative to the axis. Every
point gets an arc-length coordinate s of the nearest point on the axis and a
perpendicular distance r from it, and the velocity is a parabolic profile
dragged along the tangent T(s):

    v(s, r) = U_max · (1 − r²/R²) · T(s),    p(s) = −s / S_total

On the straight pieces this is exact, it is Hagen-Poiseuille flow. In the
bends it is not. Real flow through a bend develops secondary motion: the
faster core carries more inertia, pushes towards the outer wall, and the
slower fluid near the walls circles back. The reference keeps the same
symmetric parabola centred on the axis everywhere, so in the bends it
describes flow that is not there.

## Why w_pde is 0.1 here

At w_pde = 1, the value every earlier experiment used, the reconstruction
came out with an improvement factor of **0.80** - worse than the noisy input
it started from. The equations pulled the network towards the true flow in a
curved tube, the data term pulled it towards the reference, and the result
matched neither.

Dropping it to 0.1 leaves the physics acting as smoothing only and the factor
rises to 1.77. Raise it again only with a reference that really does solve
the equations.

## Running

```bash
python data/generate_data.py                        # csv, vtp, aux_coords, centerline
python run_experiment.py                            # full run, about 100 s on a GPU
python run_experiment.py --epochs 500 --no-lbfgs    # quick check
python run_experiment.py --w-pde 0.05               # weight sweep
WANDB_MODE=disabled python run_experiment.py        # no run logging
```

The generator also writes `aux_coords.csv` with the curvilinear (s, r) of
every point and `centerline.vtp`. None of it is tracked; when the files are
missing the experiment builds the same data inline from the same seed.

## Setup (reference run)

| | |
|---|---|
| Geometry | R_tube = 0.15, bends R = 0.2, segments 0.4 / 0.3 / 0.4, S_total ≈ 1.728 |
| Physics | ν = 0.01, ρ = 1, U_max = 1 |
| Measurements | 5820 points inside the tube, σ = 0.1 on (u, v, w), seed 42 |
| Network | 4 hidden layers of 64, tanh |
| Training | Adam 10000 epochs at lr 1e-3, then L-BFGS-B, 1500 iterations |
| Loss weights | **w_pde = 0.1**, w_data = 5, w_bc = 10 |
| Residual weights | Ru = Rv = Rw = 1, Rc = 5 |
| Boundary weights | wall 10, inlet 5 |
| Collocation | 10000 interior, 200 on the wall, 100 on the inlet |

As in 03 and 04 the boundary weights multiply, so the wall contributes
10 × 10 = 100 and the inlet 10 × 5 = 50. The inlet prescribes the full
profile including p = 0, so the pressure is pinned absolutely rather than up
to a constant.

## Output (reference run)

`results/` holds `metrics.json`, `config_snapshot.json` and
`checkpoint.weights.h5`.

| | |
|---|---|
| RMSE of the noisy input | 0.10078 |
| RMSE of the reconstruction | 0.05703 |
| relative L2 error | 14.3% |
| improvement factor | 1.77 |

This is the weakest result of the series, and the reason is the reference
rather than the network: it stops solving the equations exactly the moment
the tube bends.

Every run also writes five working figures into `results/figures/` (gitignored):
the comparison panel, profile cuts, the centerline speed, residual maps and
loss curves.

Predictions also go to `results/predicted_*.vtp`; in ParaView they overlay
with `data/clean.vtp` and `data/centerline.vtp`.
