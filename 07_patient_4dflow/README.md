# Patient 4D-Flow MRI denoising

**Not published.** This directory is a placeholder, only this file is tracked.

The experiment takes the setup of experiments 01 to 06 to real 4D-Flow MRI
measurements: a velocity field acquired over one cardiac cycle in an aortic
bifurcation with two implanted stents, denoised with the unsteady
incompressible Navier-Stokes equations as the physics constraint. The
reconstruction is compared against a lattice-Boltzmann data assimilation of
the same measurements.

What makes it different from everything else here is that there is no clean
reference. Experiments 01 to 03 have an exact analytical solution, 04 to 06
have an approximate one; here there are only noisy measurements. The quality
of a reconstruction therefore has to be argued rather than measured: against
the raw measurements inside the lumen mask, on points held out of training,
and against trivial baselines such as reusing the previous phase. Nor does
the comparison with the lattice-Boltzmann result say which method is more
accurate, only how far each one sits from the measurement and from the other.

The method and the results are written up in the thesis.
