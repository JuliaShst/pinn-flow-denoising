# PINN flow denoising

Noisy velocity-field measurements, denoised with physics-informed neural
networks. Each numbered directory is one experiment: it trains a network
on noisy measurements with the governing equations in the loss, scores the
reconstruction against the clean reference, and exports clean / noisy /
predicted point clouds for ParaView.

The solver itself is a separate package,
[pinn-pde-solver](https://github.com/JuliaShst/pinn-pde-solver). This
repository holds the experiments built on top of it.

| Experiment | Physics | Geometry / data |
|---|---|---|
| `01_heat_2d` | heat equation | unit square, analytical reference |
| `02_heat_3d` | heat equation | unit cube, analytical reference |
| `03_ns_channel_2d` | steady NS | Poiseuille channel, pressure reconstructed |
| `04_ns_duct_3d` | steady NS | rectangular duct |
| `05_ns_stube_3d` | steady NS | S-shaped tube |
| `06_ns_pulsatile` | unsteady NS | pulsatile inlet, duct + S-tube, Fourier features |
| `07_patient_4dflow` | unsteady NS | 4D-Flow MRI - **not published** |

## Setup

```bash
pip install -r requirements.txt
```

That pulls the solver straight from the `main` branch of its repository, so
an install always gets the current version.

To work on the solver and the experiments at the same time, check the solver
out next to this repository and install it in editable mode instead:

```bash
pip uninstall -y pinn-pde-solver
pip install -e ../pinn-pde-solver
```

Editable mode links the checkout instead of copying it, so a change in the
solver takes effect without reinstalling.