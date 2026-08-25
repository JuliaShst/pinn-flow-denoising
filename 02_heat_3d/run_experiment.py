import argparse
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
from pinn.equations.heat import HeatEquation
from pinn.utils.device import print_device_info

from common import (
    apply_style, save_figure, denoising_metrics, save_metrics_json,
    setup_wandb, make_wandb_callback, wandb_summary,
    wandb_finish, save_config_snapshot, export_comparison_sets,
)

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_NAME = os.path.basename(EXPERIMENT_DIR)
OUTPUT_DIR = os.path.join(EXPERIMENT_DIR, "results")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

apply_style()


class Heat3DDenoisingSampler(BaseSampler):
    def __init__(self, Lx=1.0, Ly=1.0, Lz=1.0, T=1.0):
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.T = T

    def sample_interior(self, n_points):
        x = np.random.uniform(0, self.Lx, (n_points, 1))
        y = np.random.uniform(0, self.Ly, (n_points, 1))
        z = np.random.uniform(0, self.Lz, (n_points, 1))
        t = np.random.uniform(0, self.T, (n_points, 1))
        return np.hstack([x, y, z, t]).astype(np.float32)

    def sample_boundary(self, n_points, boundary_name):
        t = np.random.uniform(0, self.T, (n_points, 1))
        x = np.random.uniform(0, self.Lx, (n_points, 1))
        y = np.random.uniform(0, self.Ly, (n_points, 1))
        z = np.random.uniform(0, self.Lz, (n_points, 1))

        if boundary_name == "x_min":
            x = np.zeros((n_points, 1))
        elif boundary_name == "x_max":
            x = self.Lx * np.ones((n_points, 1))
        elif boundary_name == "y_min":
            y = np.zeros((n_points, 1))
        elif boundary_name == "y_max":
            y = self.Ly * np.ones((n_points, 1))
        elif boundary_name == "z_min":
            z = np.zeros((n_points, 1))
        elif boundary_name == "z_max":
            z = self.Lz * np.ones((n_points, 1))
        else:
            raise ValueError(f"Unknown boundary: {boundary_name}")
        return np.hstack([x, y, z, t]).astype(np.float32)

    def sample_initial(self, n_points):
        x = np.random.uniform(0, self.Lx, (n_points, 1))
        y = np.random.uniform(0, self.Ly, (n_points, 1))
        z = np.random.uniform(0, self.Lz, (n_points, 1))
        t = np.zeros((n_points, 1))
        return np.hstack([x, y, z, t]).astype(np.float32)

    def sample_grid(self, nx, ny, nz, nt):
        x = np.linspace(0, self.Lx, nx)
        y = np.linspace(0, self.Ly, ny)
        z = np.linspace(0, self.Lz, nz)
        t = np.linspace(0, self.T, nt)
        X, Y, Z, T_grid = np.meshgrid(x, y, z, t, indexing='ij')
        return np.column_stack(
            [X.ravel(), Y.ravel(), Z.ravel(), T_grid.ravel()]).astype(np.float32)

    def get_boundary_names(self):
        return ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]


class Heat3DDenoising(BaseProblem):
    """Measurement grid of the exact 3D solution with gaussian noise on top"""

    def __init__(self, Lx=1.0, Ly=1.0, Lz=1.0, T=0.5, alpha=0.1,
                 noise_level=0.1, seed=42):
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.T = T
        self.alpha = alpha
        self.noise_level = noise_level
        self.seed = seed

        self.lmbda = alpha * np.pi**2 * (1 / Lx**2 + 1 / Ly**2 + 1 / Lz**2)

        # scale = half-domain width per axis, because inputs go to [-1, 1]
        self._equation = HeatEquation(
            spatial_dim=3, alpha=alpha,
            scale_x=Lx / 2.0, scale_y=Ly / 2.0, scale_z=Lz / 2.0, scale_t=T / 2.0,
        )
        self._sampler = Heat3DDenoisingSampler(Lx=Lx, Ly=Ly, Lz=Lz, T=T)

        np.random.seed(seed)
        self._generate_data()

    def _analytical_solution(self, points):
        x, y, z, t = points[:, 0], points[:, 1], points[:, 2], points[:, 3]
        time_decay = np.exp(-self.lmbda * t)
        spatial = (np.sin(np.pi * x / self.Lx) *
                   np.sin(np.pi * y / self.Ly) *
                   np.sin(np.pi * z / self.Lz))
        u = time_decay * spatial
        return u.reshape(-1, 1).astype(np.float32)

    def _generate_data(self):
        self.X_data = self._sampler.sample_grid(nx=12, ny=12, nz=12, nt=6)
        self.U_clean = self._analytical_solution(self.X_data)

        signal_std = np.std(self.U_clean)
        noise = self.noise_level * signal_std * np.random.randn(*self.U_clean.shape)
        self.U_noisy = (self.U_clean + noise).astype(np.float32)

        self.noise_rmse = np.sqrt(np.mean((self.U_noisy - self.U_clean)**2))

    @property
    def equation(self):
        return self._equation

    @property
    def sampler(self):
        return self._sampler

    @property
    def name(self):
        return "Heat3DDenoising"

    def normalize_inputs(self, points):
        normalized = points.copy()
        normalized[:, 0] = 2 * normalized[:, 0] / self.Lx - 1
        normalized[:, 1] = 2 * normalized[:, 1] / self.Ly - 1
        normalized[:, 2] = 2 * normalized[:, 2] / self.Lz - 1
        normalized[:, 3] = 2 * normalized[:, 3] / self.T - 1
        return normalized.astype(np.float32)

    def get_boundary_conditions(self):
        return {
            name: {"type": "dirichlet", "value": 0.0, "weight": 1.0, "n_points": 50}
            for name in self._sampler.get_boundary_names()
        }

    def get_initial_conditions(self):
        # the initial condition gets the noisy t = 0 measurements, not the
        # analytical solution. with the clean one the answer would leak in
        t0 = self.X_data[:, 3] < 1e-6
        X0, U0 = self.X_data[t0, :3], self.U_noisy[t0]

        def ic_value(points):
            d2 = ((points[:, None, 0] - X0[None, :, 0]) ** 2 +
                  (points[:, None, 1] - X0[None, :, 1]) ** 2 +
                  (points[:, None, 2] - X0[None, :, 2]) ** 2)
            return U0[np.argmin(d2, axis=1)]

        return {"value": ic_value, "weight": 1.0, "n_points": 600}

    def get_data_points(self):
        return self.X_data, self.U_noisy

    def get_clean_data(self):
        return self.X_data, self.U_clean


def train(problem, epochs, w_pde, w_data, wandb_callback=None):
    config = PINNConfig(
        model=ModelConfig(hidden_layers=(64, 64, 64, 64), activation='tanh'),
        training=TrainingConfig(
            adam_epochs=epochs, adam_lr=1e-3,
            use_lbfgs=False, log_every=max(1, epochs // 10),
        ),
        sampling=SamplingConfig(
            n_interior=6000, n_boundary=50,
            n_initial=600, n_test=500,
        ),
        loss=LossConfig(w_pde=w_pde, w_bc=1.0, w_ic=1.0, w_data=w_data),
    )

    pinn = PINN(problem, config)

    print(f"\nTraining {epochs} epochs, w_pde={w_pde}, w_data={w_data}")

    callbacks = [wandb_callback] if wandb_callback is not None else []
    history = pinn.train(verbose=True, callbacks=callbacks, configure_device=False)
    return pinn, history, config


def compute_pde_residual(pinn, X_phys):
    import tensorflow as tf
    X_norm = pinn.problem.normalize_inputs(X_phys)
    residuals = pinn.problem.equation.compute_residuals(
        pinn.model, tf.constant(X_norm, dtype=tf.float32))
    return {k: v.numpy() for k, v in residuals.items()}


def _mid_slice(X_data):
    """Mask for the slice through the middle in z, at the second time"""
    unique_z = np.sort(np.unique(X_data[:, 2]))
    unique_t = np.sort(np.unique(X_data[:, 3]))
    z_mid = unique_z[len(unique_z) // 2]
    t_early = unique_t[min(1, len(unique_t) - 1)]
    idx = ((np.abs(X_data[:, 2] - z_mid) < 1e-6) &
           (np.abs(X_data[:, 3] - t_early) < 1e-6))
    return idx, z_mid, t_early


def plot_comparison(X_data, U_clean, U_noisy, U_pred, rmse_noisy, rmse_pred):
    """The main panel at the mid-z slice, fields on top, errors below"""
    idx, z_mid, t_early = _mid_slice(X_data)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    vmin, vmax = U_clean[idx].min(), U_clean[idx].max()

    err_noisy = U_noisy - U_clean
    err_pred = U_pred - U_clean
    err_max = max(np.abs(err_noisy[idx]).max(),
                  np.abs(err_pred[idx]).max(), 1e-8)

    titles_top = ['Ground truth', 'Noisy input', 'PINN reconstruction']
    fields_top = [U_clean, U_noisy, U_pred]
    for j, (title, field) in enumerate(zip(titles_top, fields_top)):
        sc = axes[0, j].scatter(X_data[idx, 0], X_data[idx, 1],
                                c=field[idx, 0], cmap='hot', s=50,
                                vmin=vmin, vmax=vmax)
        axes[0, j].set_title(title)
        axes[0, j].set_xlabel('x')
        axes[0, j].set_ylabel('y')
        axes[0, j].set_aspect('equal')
    fig.colorbar(sc, ax=axes[0, :].tolist(), shrink=0.6, label='u')

    axes[1, 0].axis('off')
    for j, (ef, lbl) in enumerate([(err_noisy, f'Noisy error\nRMSE={rmse_noisy:.4f}'),
                                   (err_pred, f'PINN error\nRMSE={rmse_pred:.4f}')]):
        sc = axes[1, j + 1].scatter(X_data[idx, 0], X_data[idx, 1],
                                    c=ef[idx, 0], cmap='RdBu_r', s=50,
                                    vmin=-err_max, vmax=err_max)
        axes[1, j + 1].set_title(lbl)
        axes[1, j + 1].set_aspect('equal')
    fig.colorbar(sc, ax=axes[1, 1:].tolist(), shrink=0.6, label='error')

    fig.suptitle(f'3D heat denoising (z = {z_mid:.2f}, t = {t_early:.3f})', fontsize=14)
    save_figure(fig, "comparison", FIGURES_DIR)


def plot_profiles(X_data, U_clean, U_noisy, U_pred):
    """Cuts of u(x) along the middle in y and z for a few times"""
    unique_y = np.sort(np.unique(X_data[:, 1]))
    unique_z = np.sort(np.unique(X_data[:, 2]))
    y_mid = unique_y[len(unique_y) // 2]
    z_mid = unique_z[len(unique_z) // 2]
    line_mask = ((np.abs(X_data[:, 1] - y_mid) < 1e-6) &
                 (np.abs(X_data[:, 2] - z_mid) < 1e-6))

    unique_t = np.sort(np.unique(X_data[line_mask, 3]))
    n_cols = min(4, len(unique_t))
    t_vals = unique_t[np.linspace(0, len(unique_t) - 1, n_cols, dtype=int)]

    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4), sharey=True)
    if n_cols == 1:
        axes = [axes]

    for ax, t_val in zip(axes, t_vals):
        mask = line_mask & (np.abs(X_data[:, 3] - t_val) < 1e-6)
        x_pts = X_data[mask, 0]
        order = np.argsort(x_pts)

        ax.plot(x_pts[order], U_clean[mask, 0][order], 'k-', lw=2, label='Ground truth')
        ax.scatter(x_pts[order], U_noisy[mask, 0][order],
                   c='red', alpha=0.5, s=20, label='Noisy')
        ax.plot(x_pts[order], U_pred[mask, 0][order], 'b--', lw=1.5, label='PINN')
        ax.set_xlabel('x')
        ax.set_title(f't = {t_val:.3f}')

    axes[0].set_ylabel('u')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Profiles along x at y = {y_mid:.2f}, z = {z_mid:.2f}', fontsize=13)
    save_figure(fig, "profiles", FIGURES_DIR)


def plot_residuals(X_data, residuals):
    """Map of the residual at the mid-z slice"""
    idx, z_mid, t_early = _mid_slice(X_data)

    fig, ax = plt.subplots(figsize=(7, 5))
    r = residuals["heat"][idx, 0]
    vmax = max(np.abs(r).max(), 1e-8)
    sc = ax.scatter(X_data[idx, 0], X_data[idx, 1],
                    c=r, cmap='RdBu_r', s=50, vmin=-vmax, vmax=vmax)
    ax.set_title(f'Heat equation residual (z = {z_mid:.2f}, t = {t_early:.3f})\n'
                 f'L2 = {np.sqrt(np.mean(r**2)):.3e}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    fig.colorbar(sc, ax=ax)
    save_figure(fig, "residuals", FIGURES_DIR)


def plot_loss(history):
    fig, ax = plt.subplots(figsize=(10, 5))
    for key in ["total", "pde", "bc", "ic", "data"]:
        vals = history.get(key, [])
        if vals and any(v > 0 for v in vals):
            ax.semilogy(vals, label=key, alpha=0.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss convergence')
    ax.legend(fontsize=8)
    save_figure(fig, "loss", FIGURES_DIR)


def plot_diagnostic(X_data, U_clean, U_noisy, U_pred, problem):
    """Energy decay against the exact rate, and the RMSE in each time slice"""
    unique_t = np.sort(np.unique(X_data[:, 3]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    E0 = None
    for label, U, fmt in [('Ground truth', U_clean, 'k-'), ('Noisy', U_noisy, 'r--'),
                          ('PINN', U_pred, 'b-o')]:
        energy = [np.mean(U[np.abs(X_data[:, 3] - t) < 1e-6]**2) for t in unique_t]
        if label == 'Ground truth':
            E0 = energy[0]
        ax.plot(unique_t, energy, fmt, lw=1.5, ms=4, alpha=0.85, label=label)

    t_fine = np.linspace(0, problem.T, 100)
    ax.plot(t_fine, E0 * np.exp(-2 * problem.lmbda * (t_fine - unique_t[0])),
            'k:', lw=1, alpha=0.5, label=r'Exact $\sim e^{-2\lambda t}$')
    ax.set_xlabel('Time')
    ax.set_ylabel(r'Mean $u^2$')
    ax.set_title('Thermal energy decay')
    ax.legend(fontsize=8)

    ax = axes[1]
    rmse_t = [float(np.sqrt(np.mean(
        (U_pred[np.abs(X_data[:, 3] - t) < 1e-6]
         - U_clean[np.abs(X_data[:, 3] - t) < 1e-6])**2))) for t in unique_t]
    ax.plot(unique_t, rmse_t, 'b-o', lw=1.5, ms=4)
    ax.set_xlabel('Time')
    ax.set_ylabel('RMSE')
    ax.set_title('Reconstruction error over time')

    save_figure(fig, "diagnostic", FIGURES_DIR)


def main():
    parser = argparse.ArgumentParser(description="3D heat equation PINN denoising")
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="diffusion coefficient, lambda*T is about 1.5 at 0.1")
    parser.add_argument("--noise", type=float, default=0.10,
                        help="Noise level relative to signal std")
    parser.add_argument("--w-pde", type=float, default=1.0)
    parser.add_argument("--w-data", type=float, default=5.0)
    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    print(f"== {EXPERIMENT_NAME} ==")
    print_device_info()

    problem = Heat3DDenoising(
        Lx=1.0, Ly=1.0, Lz=1.0, T=0.5,
        alpha=args.alpha, noise_level=args.noise, seed=42,
    )

    X_data, U_noisy = problem.get_data_points()
    _, U_clean = problem.get_clean_data()
    rmse_noisy = float(np.sqrt(np.mean((U_noisy - U_clean)**2)))

    print(f"Data grid: {X_data.shape[0]} points, "
          f"noise {problem.noise_level*100:.0f}% -> input RMSE {rmse_noisy:.6f}")

    setup_wandb(EXPERIMENT_NAME, {
        "epochs": args.epochs, "noise_level": args.noise,
        "hidden_layers": [64, 64, 64, 64],
        "w_pde": args.w_pde, "w_data": args.w_data,
        "alpha": problem.alpha, "T": problem.T,
    })

    t0 = time.time()

    pinn, history, config = train(
        problem, args.epochs, args.w_pde, args.w_data, make_wandb_callback("train"))
    U_pred = pinn.predict(X_data, normalize=True)
    pinn.save_model(os.path.join(OUTPUT_DIR, "checkpoint"))
    residuals = compute_pde_residual(pinn, X_data)
    metrics = denoising_metrics(U_pred, U_clean, U_noisy, residuals)
    wandb_summary({"final_rmse": metrics["rmse"],
                   "improvement_factor": metrics["improvement_factor"]})
    print(f"PINN: RMSE {metrics['rmse']:.6f} "
          f"({metrics['improvement_factor']:.2f}x better than noisy input)")

    elapsed = time.time() - t0

    save_metrics_json(os.path.join(OUTPUT_DIR, "metrics.json"), {
        "experiment": EXPERIMENT_NAME,
        "title": "3D heat denoising",
        "noise_level": args.noise,
        "epochs": args.epochs,
        "noisy_rmse": rmse_noisy,
        "modes": {"with_data": metrics},
    })

    save_config_snapshot(
        os.path.join(OUTPUT_DIR, "config_snapshot.json"),
        problem_info={"Lx": problem.Lx, "Ly": problem.Ly, "Lz": problem.Lz,
                      "T": problem.T, "alpha": problem.alpha,
                      "noise_level": problem.noise_level, "seed": problem.seed,
                      "n_data": int(X_data.shape[0])},
        pinn_config=config, elapsed_sec=elapsed,
    )

    plot_comparison(X_data, U_clean, U_noisy, U_pred, rmse_noisy, metrics["rmse"])
    plot_profiles(X_data, U_clean, U_noisy, U_pred)
    plot_residuals(X_data, residuals)
    plot_loss(history)
    plot_diagnostic(X_data, U_clean, U_noisy, U_pred, problem)

    # clean / noisy / predicted point clouds for ParaView, animated over t
    export_comparison_sets(
        os.path.join(OUTPUT_DIR, "paraview"), X_data[:, :3],
        {"clean": {"u": U_clean[:, 0]},
         "noisy": {"u": U_noisy[:, 0]},
         "predicted": {"u": U_pred[:, 0]}},
        timesteps=np.sort(np.unique(X_data[:, 3])), time_values=X_data[:, 3],
    )

    wandb_finish()
    print(f"\nDone in {elapsed:.1f}s. Results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
