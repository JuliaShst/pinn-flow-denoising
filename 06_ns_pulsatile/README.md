# Unsteady pulsatile flow denoising

Experiments 04 and 05 extended in time. The inlet pulses as

    u_in(t) = U0 + A·sin(2πft),    U0 = 1, A = 0.3, f = 2

over t ∈ [0, 1], so two whole periods. The reference is the steady profile of
the matching geometry scaled by the instantaneous inlet velocity, so only the
amplitude changes in time and the spatial shape stays put.

That definition assumes the flow follows every change of the inlet
immediately. Real fluid has inertia and lags, so the reference does not
satisfy the momentum equation - substituting it leaves the time term
∂v/∂t behind, and the balance between advection, pressure and viscosity
breaks too, because advection grows with the square of the velocity while the
other two grow linearly. Continuity it still satisfies exactly. As in 04 and
05 the physics is therefore a weak regulariser, w_pde = 0.05.

Both geometries are run, the straight duct and the S-tube. The network takes
(t, x, y, z) and has five layers of 80 neurons.

## Input encoding

This is what the experiment is really about. Without encoding the network
gets the phase of the pulse right but damps its amplitude: low frequencies
are learned first (spectral bias) and the pulse is a fast one. Random Fourier
features map the coordinates onto sines and cosines of random frequencies
drawn from N(0, σ²) before the first layer.

σ decides which frequencies get through. Too small and the amplitude stays
damped, too large and the network starts fitting the noise, which between
neighbouring points is the highest frequency there is.

| encoding | straight | S-tube |
|---|---|---|
| none | 3.97 | 2.04 |
| σ = (0.25) | 5.37 | 3.40 |
| **σ = (0.3)** | **5.44** | **3.66** |
| σ = (0.4) | 3.81 | 3.89 |
| σ = (0.5) | 3.67 | 3.60 |
| σ = (1) | 2.19 | 2.62 |
| σ = (1, 5, 10) | 1.77 | 2.30 |
| σ = (2) | 0.58 | 0.87 |
| σ = (5) | 0.50 | 0.35 |

Below 1 means the reconstruction came out worse than the noisy input it
started from. From σ = 0.5 up, oscillations appear that are not in the
reference. σ = (0.3) is the one used: highest factor on the straight duct and
the closest time course on both geometries.

## Running

The data is around 72 MB and is not tracked, so it has to be made first:

```bash
python data/generate_data.py                        # writes data/straight/ + data/stube/

python run_singlephase.py --sigma 0.3               # physics from epoch 0, with RFF
python run_singlephase.py                           # the same without encoding
python run_singlephase.py --sigma 1,5,10            # three bands at once
python run_experiment.py                            # the older two-phase training
python run_singlephase.py --epochs 600 --no-lbfgs   # quick check
```

One geometry is about 10 minutes on a GPU. Both scripts take
`--geometry {straight,stube,both}`.

`run_singlephase.py` is what the thesis uses. `run_experiment.py` trains in
two phases, data first with w_pde = 0 and physics turned on afterwards from
the same weights; it came first and is kept for comparison, its results are
not part of this repository.

Every variant writes into its own directory so runs never overwrite each
other: `results_singlephase` for no encoding, `results_singlephase_rff03` and
so on for the encodings.

What is tracked from the encoding sweep are the numbers behind the table
above, `metrics.json` and `config_snapshot.json` for every run. The weights
are kept only for the chosen encoding and the no-encoding baseline.

`diagnose_temporal.py` checks how well the time axis is resolved.

## Setup (reference run, single phase)

| | |
|---|---|
| Geometries | straight duct (04) and S-tube (05) |
| Pulse | U0 = 1, A = 0.3, f = 2, t ∈ [0, 1] |
| Measurements | 20 time steps per geometry, σ = 0.1 on (u, v, w), seed 42 |
| Network | 5 hidden layers of 80, tanh, RFF σ = (0.3), 64 features |
| Training | Adam 60000 epochs at lr 1e-3, then L-BFGS-B, 500 iterations |
| Loss weights | w_pde = 0.05, w_data = 5, w_bc = 5, w_ic = 2 |
| Residual weights | all 1, continuity included |
| Collocation | 6000 interior, 200 per boundary, 500 initial |

Unlike the steady experiments continuity is not up-weighted here. The
boundary and initial weights multiply with the per-condition ones, so a wall
contributes 5 × 5 = 25 on the straight duct and 5 × 10 = 50 on the S-tube,
and the initial condition 2 × 2 = 4.

## Figures

Every run writes its figures into `results*/<geometry>/figures/`, which is not
tracked. The figures that went into the thesis were made with plotting scripts
that are not part of this repository.
