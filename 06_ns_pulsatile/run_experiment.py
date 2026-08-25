import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# has to be set before tensorflow is imported, the c++ backend reads it once
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from pinn import PINN
from pinn.core.config import PINNConfig, TrainingConfig, SamplingConfig, ModelConfig, LossConfig
from pinn.core.base import BaseProblem, BaseSampler
from pinn.equations.navier_stokes import NavierStokes3DUnsteady
from pinn.utils.device import print_device_info

from common import (
    apply_style, save_figure, denoising_metrics, save_metrics_json,
    setup_wandb, make_wandb_callback, wandb_summary,
    wandb_finish, save_config_snapshot, export_comparison_sets,
)


def _import_module_from_path(module_name, file_path):
    """Import a module from a path, under a name of our own

    Both the S-tube experiment and this one have a generate_data.py, so without a
    name of our own the second import would just get the first module
    """
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_stube_gen = _import_module_from_path(
    "stube_generate_data",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "05_ns_stube_3d", "data", "generate_data.py"))
STubeCenterline = _stube_gen.STubeCenterline
sample_stube_grid = _stube_gen.sample_stube_grid
sample_stube_random = _stube_gen.sample_stube_random
poiseuille_stube = _stube_gen.poiseuille_stube

_pulse_gen = _import_module_from_path(
    "pulse_generate_data",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "data", "generate_data.py"))
pulsatile_amplitude = _pulse_gen.pulsatile_amplitude


EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_NAME = os.path.basename(EXPERIMENT_DIR)
OUTPUT_DIR = os.path.join(EXPERIMENT_DIR, "results")
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")

apply_style()


class StraightDuctUnsteadySampler(BaseSampler):
    """Samples points in space and time inside the straight duct"""

    def __init__(self, L=1.0, H=0.5, W=0.5, T_total=1.0):
        self.L = L
        self.H = H
        self.W = W
        self.T = T_total

    def sample_interior(self, n_points):
        t = np.random.uniform(0, self.T, (n_points, 1))
        x = np.random.uniform(0, self.L, (n_points, 1))
        y = np.random.uniform(0, self.H, (n_points, 1))
        z = np.random.uniform(0, self.W, (n_points, 1))
        return np.hstack([t, x, y, z]).astype(np.float32)

    def sample_boundary(self, n_points, boundary_name):
        t = np.random.uniform(0, self.T, (n_points, 1))
        x = np.random.uniform(0, self.L, (n_points, 1))
        y = np.random.uniform(0, self.H, (n_points, 1))
        z = np.random.uniform(0, self.W, (n_points, 1))

        if boundary_name == "inlet":
            x = np.zeros((n_points, 1))
        elif boundary_name == "outlet":
            x = self.L * np.ones((n_points, 1))
        elif boundary_name == "wall_y0":
            y = np.zeros((n_points, 1))
        elif boundary_name == "wall_yH":
            y = self.H * np.ones((n_points, 1))
        elif boundary_name == "wall_z0":
            z = np.zeros((n_points, 1))
        elif boundary_name == "wall_zW":
            z = self.W * np.ones((n_points, 1))
        else:
            raise ValueError(f"Unknown boundary: {boundary_name}")
        return np.hstack([t, x, y, z]).astype(np.float32)

    def sample_initial(self, n_points):
        t = np.zeros((n_points, 1))
        x = np.random.uniform(0, self.L, (n_points, 1))
        y = np.random.uniform(0, self.H, (n_points, 1))
        z = np.random.uniform(0, self.W, (n_points, 1))
        return np.hstack([t, x, y, z]).astype(np.float32)

    def get_boundary_names(self):
        return ["inlet", "outlet", "wall_y0", "wall_yH", "wall_z0", "wall_zW"]


class StubeUnsteadySampler(BaseSampler):
    """The same for the S-tube"""

    def __init__(self, centerline, T_total=1.0):
        self.cl = centerline
        self.T = T_total

    def sample_interior(self, n_points):
        pts, _, _ = sample_stube_random(self.cl, n_points)
        t = np.random.uniform(0, self.T, (n_points, 1))
        return np.hstack([t, pts]).astype(np.float32)

    def sample_boundary(self, n_points, boundary_name):
        R = self.cl.R_tube
        t = np.random.uniform(0, self.T, (n_points, 1))

        if boundary_name == "inlet":
            pts = self._sample_cross_section(0.0, n_points)
        elif boundary_name == "outlet":
            pts = self._sample_cross_section(self.cl.S_total, n_points)
        elif boundary_name == "wall":
            s = np.random.uniform(0, self.cl.S_total, n_points)
            alpha = np.random.uniform(0, 2 * np.pi, n_points)
            C, T_vec, N, B = self.cl.evaluate_batch(s)
            pts = (C + R * np.cos(alpha[:, None]) * N
                   + R * np.sin(alpha[:, None]) * B).astype(np.float32)
        else:
            raise ValueError(f"Unknown boundary: {boundary_name}")

        return np.hstack([t, pts]).astype(np.float32)

    def _sample_cross_section(self, s_val, n_points):
        R = self.cl.R_tube
        C, T_vec, N, B = self.cl.evaluate(s_val)
        r = R * np.sqrt(np.random.uniform(0, 1, n_points))
        alpha = np.random.uniform(0, 2 * np.pi, n_points)
        pts = C[None, :] + r[:, None] * np.cos(alpha[:, None]) * N[None, :] + \
              r[:, None] * np.sin(alpha[:, None]) * B[None, :]
        return pts.astype(np.float32)

    def sample_initial(self, n_points):
        pts, _, _ = sample_stube_random(self.cl, n_points)
        t = np.zeros((n_points, 1))
        return np.hstack([t, pts]).astype(np.float32)

    def get_boundary_names(self):
        return ["inlet", "outlet", "wall"]


class StraightDuctUnsteady(BaseProblem):
    """Pulsatile duct flow, in goes (t, x, y, z) and out comes (u, v, w, p)"""

    def __init__(self, L=1.0, H=0.5, W=0.5, T_total=1.0,
                 U0=1.0, A=0.3, f=2.0, nu=0.01,
                 noise_sigma=0.1, seed=42, data_dir=None):
        self.L = L
        self.H = H
        self.W = W
        self.T_total = T_total
        self.U0 = U0
        self.A = A
        self.f = f
        self.nu = nu
        self.noise_sigma = noise_sigma
        self.seed = seed

        self._equation = NavierStokes3DUnsteady(
            rho=1.0, nu=nu,
            scale_t=T_total / 2.0,
            scale_x=L / 2.0,
            scale_y=H / 2.0,
            scale_z=W / 2.0,
        )
        self._sampler = StraightDuctUnsteadySampler(L, H, W, T_total)

        np.random.seed(seed)
        self._load_or_generate_data(data_dir)

    def _analytical_solution(self, points_4d):
        t, x, y, z = points_4d[:, 0], points_4d[:, 1], points_4d[:, 2], points_4d[:, 3]
        amp = pulsatile_amplitude(t, U0=self.U0, A=self.A, f=self.f)
        u_base = 16.0 * (y / self.H) * (1.0 - y / self.H) * (z / self.W) * (1.0 - z / self.W)
        u = amp * u_base
        v = np.zeros_like(u)
        w = np.zeros_like(u)
        p = -amp * x / self.L
        return np.column_stack([u, v, w, p]).astype(np.float32)

    def _load_or_generate_data(self, data_dir=None):
        if data_dir is not None:
            csv_path = os.path.join(data_dir, "straight", "clean.csv")
            noisy_path = os.path.join(data_dir, "straight", "noisy.csv")
            if os.path.exists(csv_path) and os.path.exists(noisy_path):
                print(f"Loading straight-duct data from {data_dir}/straight/")
                clean = np.loadtxt(csv_path, delimiter=',', skiprows=1, dtype=np.float32)
                noisy = np.loadtxt(noisy_path, delimiter=',', skiprows=1, dtype=np.float32)
                self.X_data = clean[:, :4]
                self.U_clean = clean[:, 4:]
                self.U_noisy = noisy[:, 4:]
                self.noise_rmse = float(np.sqrt(np.mean(
                    (self.U_noisy[:, :3] - self.U_clean[:, :3])**2)))
                return

        print("Data files not found; generating straight-duct data inline.")
        times = np.linspace(0, self.T_total, 10)
        pts_3d = np.column_stack(np.meshgrid(
            np.linspace(0, self.L, 10),
            np.linspace(0, self.H, 8),
            np.linspace(0, self.W, 8),
            indexing='ij'
        )).reshape(-1, 3).astype(np.float32)

        all_4d = []
        for t_val in times:
            t_col = np.full((pts_3d.shape[0], 1), t_val, dtype=np.float32)
            all_4d.append(np.hstack([t_col, pts_3d]))
        self.X_data = np.vstack(all_4d)
        self.U_clean = self._analytical_solution(self.X_data)

        noise_uvw = self.noise_sigma * np.random.randn(self.X_data.shape[0], 3).astype(np.float32)
        self.U_noisy = self.U_clean.copy()
        self.U_noisy[:, :3] += noise_uvw
        self.noise_rmse = float(np.sqrt(np.mean(
            (self.U_noisy[:, :3] - self.U_clean[:, :3])**2)))

    @property
    def equation(self):
        return self._equation

    @property
    def sampler(self):
        return self._sampler

    @property
    def name(self):
        return "StraightDuctUnsteady"

    def normalize_inputs(self, points):
        normalized = points.copy()
        normalized[:, 0] = 2.0 * normalized[:, 0] / self.T_total - 1.0
        normalized[:, 1] = 2.0 * normalized[:, 1] / self.L - 1.0
        normalized[:, 2] = 2.0 * normalized[:, 2] / self.H - 1.0
        normalized[:, 3] = 2.0 * normalized[:, 3] / self.W - 1.0
        return normalized.astype(np.float32)

    def get_boundary_conditions(self):
        def wall_bc(points):
            return np.zeros((points.shape[0], 3), dtype=np.float32)

        def inlet_bc(points):
            return self._analytical_solution(points)

        return {
            "wall_y0": {"type": "dirichlet", "value": wall_bc, "weight": 5.0, "n_points": 100},
            "wall_yH": {"type": "dirichlet", "value": wall_bc, "weight": 5.0, "n_points": 100},
            "wall_z0": {"type": "dirichlet", "value": wall_bc, "weight": 5.0, "n_points": 100},
            "wall_zW": {"type": "dirichlet", "value": wall_bc, "weight": 5.0, "n_points": 100},
            "inlet":   {"type": "dirichlet", "value": inlet_bc, "weight": 5.0, "n_points": 150},
        }

    def get_initial_conditions(self):
        return {"value": self._analytical_solution, "weight": 2.0, "n_points": 500}

    def get_data_points(self):
        return self.X_data, self.U_noisy[:, :3]

    def get_clean_data(self):
        return self.X_data, self.U_clean


class StubeUnsteady(BaseProblem):
    """The same in the S-tube"""

    def __init__(self, centerline=None, T_total=1.0,
                 U0=1.0, A=0.3, f=2.0, nu=0.01,
                 noise_sigma=0.1, seed=42, data_dir=None):
        if centerline is None:
            centerline = STubeCenterline()
        self.cl = centerline
        self.T_total = T_total
        self.U0 = U0
        self.A = A
        self.f = f
        self.nu = nu
        self.noise_sigma = noise_sigma
        self.seed = seed

        n_probe = 500
        s_probe = np.linspace(0, self.cl.S_total, n_probe)
        C_probe, _, _, _ = self.cl.evaluate_batch(s_probe)
        R = self.cl.R_tube
        self.bb_min = C_probe.min(axis=0) - R
        self.bb_max = C_probe.max(axis=0) + R
        self.bb_range = np.maximum(self.bb_max - self.bb_min, 2 * R)

        self._equation = NavierStokes3DUnsteady(
            rho=1.0, nu=nu,
            scale_t=T_total / 2.0,
            scale_x=self.bb_range[0] / 2.0,
            scale_y=self.bb_range[1] / 2.0,
            scale_z=self.bb_range[2] / 2.0,
        )
        self._sampler = StubeUnsteadySampler(centerline, T_total)

        np.random.seed(seed)
        self._load_or_generate_data(data_dir)

    def _load_or_generate_data(self, data_dir=None):
        if data_dir is not None:
            csv_path = os.path.join(data_dir, "stube", "clean.csv")
            noisy_path = os.path.join(data_dir, "stube", "noisy.csv")
            if os.path.exists(csv_path) and os.path.exists(noisy_path):
                print(f"Loading S-tube data from {data_dir}/stube/")
                clean = np.loadtxt(csv_path, delimiter=',', skiprows=1, dtype=np.float32)
                noisy = np.loadtxt(noisy_path, delimiter=',', skiprows=1, dtype=np.float32)
                self.X_data = clean[:, :4]
                self.U_clean = clean[:, 4:]
                self.U_noisy = noisy[:, 4:]
                self.noise_rmse = float(np.sqrt(np.mean(
                    (self.U_noisy[:, :3] - self.U_clean[:, :3])**2)))
                return

        print("Data files not found; generating S-tube data inline.")
        pts_3d, s_vals, r_vals = sample_stube_grid(
            self.cl, n_axial=30, n_radial=5, n_angular=8)

        times = np.linspace(0, self.T_total, 10)
        all_4d, all_clean, all_noisy = [], [], []
        for t_val in times:
            amp = pulsatile_amplitude(t_val, U0=self.U0, A=self.A, f=self.f)
            U_clean = poiseuille_stube(pts_3d, s_vals, r_vals, self.cl, U_max=1.0)
            U_clean[:, :3] *= amp
            U_clean[:, 3] *= amp

            noise_uvw = self.noise_sigma * np.random.randn(pts_3d.shape[0], 3).astype(np.float32)
            U_noisy = U_clean.copy()
            U_noisy[:, :3] += noise_uvw

            t_col = np.full((pts_3d.shape[0], 1), t_val, dtype=np.float32)
            all_4d.append(np.hstack([t_col, pts_3d]))
            all_clean.append(U_clean)
            all_noisy.append(U_noisy)

        self.X_data = np.vstack(all_4d)
        self.U_clean = np.vstack(all_clean)
        self.U_noisy = np.vstack(all_noisy)
        self.noise_rmse = float(np.sqrt(np.mean(
            (self.U_noisy[:, :3] - self.U_clean[:, :3])**2)))

    @property
    def equation(self):
        return self._equation

    @property
    def sampler(self):
        return self._sampler

    @property
    def name(self):
        return "StubeUnsteady"

    def normalize_inputs(self, points):
        normalized = points.copy()
        normalized[:, 0] = 2.0 * normalized[:, 0] / self.T_total - 1.0
        for i in range(3):
            normalized[:, i + 1] = 2.0 * (normalized[:, i + 1] - self.bb_min[i]) / self.bb_range[i] - 1.0
        return normalized.astype(np.float32)

    def get_boundary_conditions(self):
        def wall_bc(points):
            return np.zeros((points.shape[0], 3), dtype=np.float32)

        def inlet_bc(points):
            t = points[:, 0]
            xyz = points[:, 1:4]
            R = self.cl.R_tube
            C, T_vec, _, _ = self.cl.evaluate(0.0)

            disp = xyz - C[None, :]
            r = np.sqrt(np.sum(disp**2, axis=1))
            amp = pulsatile_amplitude(t, U0=self.U0, A=self.A, f=self.f)
            speed = amp * (1.0 - np.clip(r / R, 0, 1)**2)
            p = np.zeros(points.shape[0], dtype=np.float32)
            return np.column_stack(
                [speed * T_vec[0], speed * T_vec[1], speed * T_vec[2], p]).astype(np.float32)

        return {
            "wall":  {"type": "dirichlet", "value": wall_bc,  "weight": 10.0, "n_points": 200},
            "inlet": {"type": "dirichlet", "value": inlet_bc, "weight": 5.0,  "n_points": 150},
        }

    def get_initial_conditions(self):
        def ic_value(points):
            # just takes the nearest point of the centerline, good enough for
            # a few hundred points
            xyz = points[:, 1:4]
            n = points.shape[0]
            amp0 = pulsatile_amplitude(0.0, U0=self.U0, A=self.A, f=self.f)
            R = self.cl.R_tube
            s_test = np.linspace(0, self.cl.S_total, 100)
            C_test, _, _, _ = self.cl.evaluate_batch(s_test)

            results = np.zeros((n, 4), dtype=np.float32)
            for i in range(n):
                dists = np.sqrt(np.sum((C_test - xyz[i])**2, axis=1))
                j_closest = np.argmin(dists)
                r_dist = dists[j_closest]
                _, T_, _, _ = self.cl.evaluate(s_test[j_closest])
                speed = amp0 * max(0.0, 1.0 - (r_dist / R)**2)
                results[i, :3] = speed * T_
            return results

        return {"value": ic_value, "weight": 2.0, "n_points": 300}

    def get_data_points(self):
        return self.X_data, self.U_noisy[:, :3]

    def get_clean_data(self):
        return self.X_data, self.U_clean


def compute_ns_residuals(pinn, X_phys):
    import tensorflow as tf
    X_norm = pinn.problem.normalize_inputs(X_phys)
    residuals = pinn.problem.equation.compute_residuals(
        pinn.model, tf.constant(X_norm, dtype=tf.float32))
    return {k: v.numpy() for k, v in residuals.items()}


def _model_config(no_rff=False):
    # one mild fourier band, sigma 1. enough to follow the pulse but far too
    # little to represent the noise, which between neighbouring points is the
    # highest frequency there is. the original sigma 10 fitted the noise
    # instead of removing it. --no-rff keeps the plain MLP for comparison,
    # that one damps the amplitude about threefold
    if no_rff:
        return ModelConfig(hidden_layers=(80, 80, 80, 80, 80), activation='tanh')
    return ModelConfig(
        hidden_layers=(80, 80, 80, 80, 80),
        activation='tanh',
        fourier_feature_sigmas=(1.0,),
        fourier_feature_dim=64,
    )


def _sampling_config():
    return SamplingConfig(n_interior=6000, n_boundary=200, n_initial=500, n_test=500)


def train(problem, epochs, w_pde, w_data, use_lbfgs, lbfgs_maxiter,
          wandb_callback=None, no_rff=False):
    """Training in two phases

    The first phase only fits the data, with w_pde = 0. The second one turns
    the physics on and carries on from the same weights. w_pde stays small
    because the reference does not really solve the equations
    """
    callbacks = [wandb_callback] if wandb_callback is not None else []

    phase1_epochs = int(epochs * 2 / 3)
    print(f"\nPhase 1: data fitting ({phase1_epochs} epochs, w_pde=0)")
    config_p1 = PINNConfig(
        model=_model_config(no_rff),
        training=TrainingConfig(
            adam_epochs=phase1_epochs, adam_lr=1e-3,
            use_lbfgs=False, adam_clipnorm=1.0,
            log_every=max(1, phase1_epochs // 10),
        ),
        sampling=_sampling_config(),
        loss=LossConfig(w_pde=0.0, w_bc=10.0, w_ic=5.0, w_data=w_data),
    )
    pinn = PINN(problem, config_p1)
    pinn.train(verbose=True, callbacks=callbacks, configure_device=False)

    phase2_epochs = epochs - phase1_epochs
    print(f"\nPhase 2: physics refinement ({phase2_epochs} epochs, w_pde={w_pde})")
    config = PINNConfig(
        model=_model_config(no_rff),
        training=TrainingConfig(
            adam_epochs=phase2_epochs, adam_lr=5e-4,
            use_lbfgs=use_lbfgs, lbfgs_maxiter=lbfgs_maxiter,
            adam_clipnorm=1.0,
            log_every=max(1, phase2_epochs // 10),
        ),
        sampling=_sampling_config(),
        loss=LossConfig(w_pde=w_pde, w_bc=5.0, w_ic=2.0, w_data=w_data,
                        pde_weights={"Rc": 1.0}),
    )
    pinn = PINN(problem, config, model=pinn.model)  # keep phase-1 weights
    history = pinn.train(verbose=True, callbacks=callbacks, configure_device=False)

    return pinn, history, config


def plot_comparison(X_data, U_clean, U_noisy, U_pred, figdir, n_slices=4):
    """Snapshots of the speed over time, clean, noisy and reconstruction"""
    times = np.unique(X_data[:, 0])
    n_slices = min(n_slices, len(times))
    slice_indices = np.linspace(0, len(times) - 1, n_slices, dtype=int)

    rows = [('Ground truth', U_clean), ('Noisy', U_noisy),
            ('PINN', U_pred)]

    fig, axes = plt.subplots(3, n_slices, figsize=(5 * n_slices, 12))
    for col, ti in enumerate(slice_indices):
        t_val = times[ti]
        mask = np.abs(X_data[:, 0] - t_val) < 1e-6
        x_plot = X_data[mask, 1]
        y_plot = X_data[mask, 2]
        vmax = np.sqrt(np.sum(U_clean[mask, :3]**2, axis=1)).max()

        for row, (label, U) in enumerate(rows):
            vmag = np.sqrt(np.sum(U[mask, :3]**2, axis=1))
            ax = axes[row, col]
            sc = ax.scatter(x_plot, y_plot, c=vmag, cmap='coolwarm',
                            s=5, vmin=0, vmax=vmax, alpha=0.7)
            ax.set_title(f'{label}, t = {t_val:.3f}')
            ax.set_aspect('equal')

    fig.suptitle('Velocity magnitude over time (x-y projection)', fontsize=14)
    save_figure(fig, "comparison", figdir)


def plot_loss(history, figdir):
    fig, ax = plt.subplots(figsize=(10, 5))
    for key in ["total", "pde", "bc", "ic", "data"]:
        vals = history.get(key, [])
        if vals and any(v > 0 for v in vals):
            ax.semilogy(vals, label=key, alpha=0.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss convergence (phase 2)')
    ax.legend(fontsize=8)
    save_figure(fig, "loss", figdir)


def plot_diagnostic(X_data, U_clean, U_pred, problem, figdir, pinn=None):
    """The inlet waveform and the speed at one probe on the axis over time"""
    unique_t = np.sort(np.unique(X_data[:, 0]))

    x_probe = np.median(X_data[:, 1])
    y_probe = np.median(X_data[:, 2])
    z_probe = np.median(X_data[:, 3])

    vmag_clean, vmag_pred = [], []
    probe_xyz = None
    for t_val in unique_t:
        mask = np.abs(X_data[:, 0] - t_val) < 1e-6
        dists = np.sqrt((X_data[mask, 1] - x_probe)**2 +
                        (X_data[mask, 2] - y_probe)**2 +
                        (X_data[mask, 3] - z_probe)**2)
        flat_idx = np.where(mask)[0][np.argmin(dists)]
        if probe_xyz is None:
            probe_xyz = X_data[flat_idx, 1:4]
        vmag_clean.append(np.sqrt(np.sum(U_clean[flat_idx, :3]**2)))
        vmag_pred.append(np.sqrt(np.sum(U_pred[flat_idx, :3]**2)))

    # the network is continuous in time, so the probe can be evaluated on a
    # fine grid and not only where the measurements are
    t_probe, vmag_fine = None, None
    if pinn is not None and probe_xyz is not None:
        t_probe = np.linspace(0, problem.T_total, 200).astype(np.float32)
        X_fine = np.column_stack([
            t_probe,
            np.full_like(t_probe, probe_xyz[0]),
            np.full_like(t_probe, probe_xyz[1]),
            np.full_like(t_probe, probe_xyz[2]),
        ])
        U_fine = pinn.predict(X_fine, normalize=True)
        vmag_fine = np.sqrt(np.sum(U_fine[:, :3]**2, axis=1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    t_fine = np.linspace(0, problem.T_total, 500)
    ax.plot(t_fine, pulsatile_amplitude(t_fine, problem.U0, problem.A, problem.f),
            'b-', lw=2)
    ax.axhline(problem.U0, color='gray', ls='--', label=f'U0 = {problem.U0}')
    ax.set_xlabel('Time t')
    ax.set_ylabel('u_inlet(t)')
    ax.set_title(f'Inlet: u(t) = {problem.U0} + {problem.A} sin(2π {problem.f} t)')
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(unique_t, vmag_clean, 'ko-', lw=2, ms=5, label='Ground truth (data instants)')
    if vmag_fine is not None:
        ax.plot(t_probe, vmag_fine, 'b-', lw=1.5, label='PINN (continuous)')
        ax.plot(unique_t, vmag_pred, 'b.', ms=8)
    else:
        ax.plot(unique_t, vmag_pred, 'b--', lw=1.5, label='PINN')
    ax.set_xlabel('Time')
    ax.set_ylabel('|v| at probe point')
    ax.set_title('Centerline probe over the pulse cycle')
    ax.legend(fontsize=9)

    save_figure(fig, "diagnostic", figdir)


def run_sub_experiment(problem, geometry_label, epochs, w_pde, w_data,
                       use_lbfgs, lbfgs_maxiter, no_rff=False):
    """Runs one geometry and gives back its metrics for metrics.json"""
    out_dir = os.path.join(OUTPUT_DIR, geometry_label)
    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)

    X_data, _ = problem.get_data_points()
    _, U_clean = problem.get_clean_data()
    U_noisy = problem.U_noisy
    rmse_noisy = problem.noise_rmse

    print(f"\n--- {geometry_label}: {X_data.shape[0]} data points, "
          f"noise RMSE {rmse_noisy:.6f} ---")

    t0 = time.time()

    pinn, history, config = train(
        problem, epochs, w_pde, w_data, use_lbfgs, lbfgs_maxiter,
        make_wandb_callback(geometry_label), no_rff=no_rff)
    U_pred = pinn.predict(X_data, normalize=True)
    pinn.save_model(os.path.join(out_dir, "checkpoint"))
    residuals = compute_ns_residuals(pinn, X_data)
    metrics = denoising_metrics(U_pred[:, :3], U_clean[:, :3], U_noisy[:, :3],
                                residuals, component_names=["u", "v", "w"])
    wandb_summary({f"{geometry_label}/final_rmse": metrics["rmse"],
                   f"{geometry_label}/improvement_factor": metrics["improvement_factor"]})
    print(f"{geometry_label}: RMSE {metrics['rmse']:.6f} "
          f"({metrics['improvement_factor']:.2f}x better than noisy input)")

    elapsed = time.time() - t0

    save_config_snapshot(
        os.path.join(out_dir, "config_snapshot.json"),
        problem_info={"geometry": geometry_label,
                      "U0": problem.U0, "A": problem.A, "f": problem.f,
                      "T_total": problem.T_total, "nu": problem.nu,
                      "noise_sigma": problem.noise_sigma, "seed": problem.seed,
                      "n_data": int(X_data.shape[0]),
                      "training": "two-phase (data fit, then physics refinement)"},
        pinn_config=config, elapsed_sec=elapsed,
    )

    plot_comparison(X_data, U_clean, U_noisy, U_pred, figdir)
    plot_loss(history, figdir)
    plot_diagnostic(X_data, U_clean, U_pred, problem, figdir, pinn=pinn)

    # clean / noisy / predicted VTP time series for ParaView
    timesteps = np.sort(np.unique(X_data[:, 0]))
    export_comparison_sets(
        os.path.join(out_dir, "paraview"), X_data[:, 1:4],
        {"clean": {"velocity": U_clean[:, :3], "p": U_clean[:, 3],
                   "velocity_magnitude": np.linalg.norm(U_clean[:, :3], axis=1)},
         "noisy": {"velocity": U_noisy[:, :3],
                   "velocity_magnitude": np.linalg.norm(U_noisy[:, :3], axis=1)},
         "predicted": {"velocity": U_pred[:, :3], "p": U_pred[:, 3],
                       "velocity_magnitude": np.linalg.norm(U_pred[:, :3], axis=1)}},
        timesteps=timesteps, time_values=X_data[:, 0],
    )

    return {"noisy_rmse": rmse_noisy, "modes": {"with_data": metrics}}


def main():
    parser = argparse.ArgumentParser(description="Pulsatile 3D NS PINN denoising")
    parser.add_argument("--geometry", choices=["straight", "stube", "both"],
                        default="both")
    parser.add_argument("--epochs", type=int, default=18000,
                        help="Total Adam epochs (split 2:1 over the two phases)")
    parser.add_argument("--no-lbfgs", action="store_true",
                        help="Skip the L-BFGS phase (for short runs)")
    parser.add_argument("--lbfgs-iters", type=int, default=500)
    parser.add_argument("--w-pde", type=float, default=0.05,
                        help="Phase-2 physics weight (regularizer)")
    parser.add_argument("--w-data", type=float, default=5.0)
    parser.add_argument("--no-rff", action="store_true",
                        help="Plain MLP without Fourier features (ablation)")
    args = parser.parse_args()

    use_lbfgs = not args.no_lbfgs

    print(f"== {EXPERIMENT_NAME} ==")
    print_device_info()
    print(f"Geometry: {args.geometry} | Epochs: {args.epochs} "
          f"| w_pde={args.w_pde}, w_data={args.w_data}")

    U0, A, f = 1.0, 0.3, 2.0
    T_total = 1.0
    nu = 0.01
    noise_sigma = 0.10

    setup_wandb(EXPERIMENT_NAME, {
        "geometry": args.geometry, "epochs": args.epochs,
        "U0": U0, "A": A, "f": f, "T_total": T_total,
        "nu": nu, "noise_sigma": noise_sigma,
        "hidden_layers": [80, 80, 80, 80, 80],
        "w_pde": args.w_pde, "w_data": args.w_data,
    }, run_name=f"{args.geometry}")

    geometries = {}

    if args.geometry in ("straight", "both"):
        problem = StraightDuctUnsteady(
            L=1.0, H=0.5, W=0.5, T_total=T_total,
            U0=U0, A=A, f=f, nu=nu,
            noise_sigma=noise_sigma, seed=42,
            data_dir=DATA_DIR,
        )
        geometries["straight"] = run_sub_experiment(
            problem, "straight", args.epochs, args.w_pde, args.w_data,
            use_lbfgs, args.lbfgs_iters, no_rff=args.no_rff)

    if args.geometry in ("stube", "both"):
        cl = STubeCenterline(L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2, R_tube=0.15)
        problem = StubeUnsteady(
            centerline=cl, T_total=T_total,
            U0=U0, A=A, f=f, nu=nu,
            noise_sigma=noise_sigma, seed=43,
            data_dir=DATA_DIR,
        )
        geometries["stube"] = run_sub_experiment(
            problem, "stube", args.epochs, args.w_pde, args.w_data,
            use_lbfgs, args.lbfgs_iters, no_rff=args.no_rff)

    save_metrics_json(os.path.join(OUTPUT_DIR, "metrics.json"), {
        "experiment": EXPERIMENT_NAME,
        "title": "Unsteady NS denoising (pulsatile)",
        "noise_level": noise_sigma,
        "epochs": args.epochs,
        "geometries": geometries,
    })

    print(f"\n{'Geometry':<12} {'RMSE':<12} {'Improvement':<12}")
    for geom, res in geometries.items():
        m = res["modes"]["with_data"]
        print(f"{geom:<12} {m['rmse']:<12.6f} {m['improvement_factor']:<12.2f}x")

    wandb_finish()
    print(f"\nResults in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
