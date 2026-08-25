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
from pinn.equations.navier_stokes import NavierStokes2DSteady
from pinn.utils.device import print_device_info

from common import (
    apply_style, save_figure, denoising_metrics, save_metrics_json,
    setup_wandb, make_wandb_callback, wandb_summary,
    wandb_finish, save_config_snapshot, export_comparison_sets,
)

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT_NAME = os.path.basename(EXPERIMENT_DIR)
OUTPUT_DIR = os.path.join(EXPERIMENT_DIR, "results")
DATA_DIR = os.path.join(EXPERIMENT_DIR, "data")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

apply_style()


class NS2DDenoisingSampler(BaseSampler):
    def __init__(self, L=1.0, H=0.5):
        self.L = L
        self.H = H

    def sample_interior(self, n_points):
        x = np.random.uniform(0, self.L, (n_points, 1))
        y = np.random.uniform(0, self.H, (n_points, 1))
        return np.hstack([x, y]).astype(np.float32)

    def sample_boundary(self, n_points, boundary_name):
        if boundary_name == "inlet":
            x = np.zeros((n_points, 1))
            y = np.random.uniform(0, self.H, (n_points, 1))
        elif boundary_name == "outlet":
            x = self.L * np.ones((n_points, 1))
            y = np.random.uniform(0, self.H, (n_points, 1))
        elif boundary_name == "wall_bottom":
            x = np.random.uniform(0, self.L, (n_points, 1))
            y = np.zeros((n_points, 1))
        elif boundary_name == "wall_top":
            x = np.random.uniform(0, self.L, (n_points, 1))
            y = self.H * np.ones((n_points, 1))
        else:
            raise ValueError(f"Unknown boundary: {boundary_name}")
        return np.hstack([x, y]).astype(np.float32)

    def sample_grid(self, nx, ny):
        x = np.linspace(0, self.L, nx)
        y = np.linspace(0, self.H, ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        return np.column_stack([X.ravel(), Y.ravel()]).astype(np.float32)

    def get_boundary_names(self):
        return ["inlet", "outlet", "wall_bottom", "wall_top"]


class NS2DDenoising(BaseProblem):
    """Poiseuille channel flow with noise on the velocity"""

    def __init__(self, L=1.0, H=0.5, U_max=1.0, nu=0.01, noise_sigma=0.1, seed=42,
                 data_dir=None):
        self.L = L
        self.H = H
        self.U_max = U_max
        self.nu = nu
        self.noise_sigma = noise_sigma
        self.seed = seed
        self.dpdx = -8 * nu * U_max / H**2

        self._equation = NavierStokes2DSteady(
            rho=1.0, nu=nu, scale_x=L / 2.0, scale_y=H / 2.0)
        self._sampler = NS2DDenoisingSampler(L=L, H=H)

        np.random.seed(seed)
        self._load_or_generate_data(data_dir)

    def _analytical_solution(self, points):
        y = points[:, 1]
        u = 4 * self.U_max * (y / self.H) * (1 - y / self.H)
        v = np.zeros_like(u)
        p = self.dpdx * points[:, 0]
        return np.column_stack([u, v, p]).astype(np.float32)

    def _load_or_generate_data(self, data_dir=None):
        if data_dir is not None:
            clean_csv = os.path.join(data_dir, "clean.csv")
            noisy_csv = os.path.join(data_dir, "noisy.csv")
            if os.path.exists(clean_csv) and os.path.exists(noisy_csv):
                print(f"Loading data from {data_dir}/")
                clean = np.loadtxt(clean_csv, delimiter=',', skiprows=1, dtype=np.float32)
                noisy = np.loadtxt(noisy_csv, delimiter=',', skiprows=1, dtype=np.float32)
                self.X_data = clean[:, :2]
                self.U_clean = clean[:, 2:]
                self.U_noisy = noisy[:, 2:]
                self.noise_rmse = float(np.sqrt(np.mean(
                    (self.U_noisy[:, :2] - self.U_clean[:, :2])**2)))
                return
            print(f"Data files not found in {data_dir}/ "
                  f"(run data/generate_data.py); generating inline.")

        self.X_data = self._sampler.sample_grid(nx=30, ny=20)
        self.U_clean = self._analytical_solution(self.X_data)

        noise_uv = self.noise_sigma * np.random.randn(self.X_data.shape[0], 2)
        self.U_noisy = self.U_clean.copy()
        self.U_noisy[:, :2] += noise_uv
        self.U_noisy = self.U_noisy.astype(np.float32)

        self.noise_rmse = float(np.sqrt(np.mean(
            (self.U_noisy[:, :2] - self.U_clean[:, :2])**2)))

    @property
    def equation(self):
        return self._equation

    @property
    def sampler(self):
        return self._sampler

    @property
    def name(self):
        return "NS2DDenoising"

    def normalize_inputs(self, points):
        normalized = points.copy()
        normalized[:, 0] = 2 * normalized[:, 0] / self.L - 1
        normalized[:, 1] = 2 * normalized[:, 1] / self.H - 1
        return normalized.astype(np.float32)

    def get_boundary_conditions(self):
        def wall_bc(points):
            return np.zeros((points.shape[0], 2), dtype=np.float32)

        def inlet_bc(points):
            # only u and v are prescribed, the pressure column stays free
            return self._analytical_solution(points)[:, :2]

        return {
            "wall_bottom": {"type": "dirichlet", "value": wall_bc, "weight": 10.0, "n_points": 100},
            "wall_top": {"type": "dirichlet", "value": wall_bc, "weight": 10.0, "n_points": 100},
            "inlet": {"type": "dirichlet", "value": inlet_bc, "weight": 5.0, "n_points": 50},
        }

    def get_data_points(self):
        # velocity only, the pressure never enters the data term
        return self.X_data, self.U_noisy[:, :2]

    def get_clean_data(self):
        return self.X_data, self.U_clean


def train(problem, epochs, w_pde, w_data, use_lbfgs, lbfgs_maxiter,
          wandb_callback=None):
    config = PINNConfig(
        model=ModelConfig(hidden_layers=(64, 64, 64, 64), activation='tanh'),
        training=TrainingConfig(
            adam_epochs=epochs, adam_lr=1e-3,
            use_lbfgs=use_lbfgs, lbfgs_maxiter=lbfgs_maxiter,
            log_every=max(1, epochs // 10),
        ),
        sampling=SamplingConfig(
            n_interior=5000, n_boundary=100,
            n_initial=0, n_test=500,
        ),
        loss=LossConfig(
            w_pde=w_pde, w_bc=10.0, w_ic=0.0, w_data=w_data,
            pde_weights={"Rc": 5.0},   # continuity weighted above momentum
        ),
    )

    pinn = PINN(problem, config)

    print(f"\nTraining {epochs} epochs"
          f"{', then L-BFGS' if use_lbfgs else ''}, w_pde={w_pde}, w_data={w_data}")

    callbacks = [wandb_callback] if wandb_callback is not None else []
    history = pinn.train(verbose=True, callbacks=callbacks, configure_device=False)
    return pinn, history, config


def compute_ns_residuals(pinn, X_phys):
    import tensorflow as tf
    X_norm = pinn.problem.normalize_inputs(X_phys)
    residuals = pinn.problem.equation.compute_residuals(
        pinn.model, tf.constant(X_norm, dtype=tf.float32))
    return {k: v.numpy() for k, v in residuals.items()}


def plot_comparison(X_data, U_clean, U_noisy, U_pred, rmse_noisy, rmse_pred):
    """The u field, clean next to noisy next to the reconstruction"""
    error_noisy = U_noisy[:, 0] - U_clean[:, 0]
    error_pred = U_pred[:, 0] - U_clean[:, 0]

    vmin, vmax = U_clean[:, 0].min(), U_clean[:, 0].max()
    err_max = max(np.abs(error_noisy).max(), np.abs(error_pred).max(), 1e-8)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    titles_top = ['Ground truth u', 'Noisy u', 'PINN reconstruction']
    fields_top = [U_clean[:, 0], U_noisy[:, 0], U_pred[:, 0]]
    for j, (title, field) in enumerate(zip(titles_top, fields_top)):
        sc = axes[0, j].scatter(X_data[:, 0], X_data[:, 1], c=field,
                                cmap='coolwarm', s=20, vmin=vmin, vmax=vmax)
        axes[0, j].set_title(title)
        axes[0, j].set_aspect('equal')
    fig.colorbar(sc, ax=axes[0, :].tolist(), shrink=0.6, label='u')

    axes[1, 0].axis('off')
    for j, (ef, lbl) in enumerate([(error_noisy, f'Noisy error\nRMSE={rmse_noisy:.4f}'),
                                   (error_pred, f'PINN error\nRMSE={rmse_pred:.4f}')]):
        sc = axes[1, j + 1].scatter(X_data[:, 0], X_data[:, 1], c=ef,
                                    cmap='RdBu_r', s=20,
                                    vmin=-err_max, vmax=err_max)
        axes[1, j + 1].set_title(lbl)
        axes[1, j + 1].set_aspect('equal')
    fig.colorbar(sc, ax=axes[1, 1:].tolist(), shrink=0.6, label='error')

    fig.suptitle('2D Navier-Stokes denoising', fontsize=14)
    save_figure(fig, "comparison", FIGURES_DIR)


def plot_profiles(X_data, U_clean, U_noisy, U_pred, problem):
    """The parabolic profile u(y) in the middle of the channel"""
    x_mid = problem.L / 2
    unique_x = np.unique(X_data[:, 0])
    x_closest = unique_x[np.argmin(np.abs(unique_x - x_mid))]
    mask = np.abs(X_data[:, 0] - x_closest) < 1e-6
    y_pts = X_data[mask, 1]
    order = np.argsort(y_pts)

    fig = plt.figure(figsize=(10, 6))
    plt.plot(y_pts[order], U_clean[mask, 0][order], 'k-', lw=3, label='Ground truth')
    plt.scatter(y_pts[order], U_noisy[mask, 0][order], c='red',
                alpha=0.5, s=50, label='Noisy')
    plt.plot(y_pts[order], U_pred[mask, 0][order], 'b--', lw=2, label='PINN')
    plt.xlabel('y')
    plt.ylabel('u(y)')
    plt.title(f'Velocity profile at x = {x_closest:.3f}')
    plt.legend()
    save_figure(fig, "profiles", FIGURES_DIR)


def plot_residuals(X_data, residuals):
    """Maps of the momentum residuals Ru, Rv and of the continuity Rc"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for ax, comp in zip(axes, ["Ru", "Rv", "Rc"]):
        r = residuals[comp][:, 0]
        vmax = max(np.abs(r).max(), 1e-8)
        sc = ax.scatter(X_data[:, 0], X_data[:, 1], c=r,
                        cmap='RdBu_r', s=20, vmin=-vmax, vmax=vmax)
        ax.set_title(f'{comp}, L2 = {np.sqrt(np.mean(r**2)):.3e}')
        ax.set_aspect('equal')
        fig.colorbar(sc, ax=ax)

    fig.suptitle('Navier-Stokes residuals (momentum + continuity)', fontsize=14)
    save_figure(fig, "residuals", FIGURES_DIR)


def plot_loss(history):
    fig, ax = plt.subplots(figsize=(10, 5))
    for key in ["total", "pde", "bc", "data"]:
        vals = history.get(key, [])
        if vals and any(v > 0 for v in vals):
            ax.semilogy(vals, label=key, alpha=0.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss convergence')
    ax.legend(fontsize=8)
    save_figure(fig, "loss", FIGURES_DIR)


def plot_diagnostic(X_data, U_clean, U_pred):
    """The pressure, which the network was never shown

    Only the data term on u and v and the equations hold it in place. The
    constant offset is taken out before comparing, the equations only fix
    the gradient
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    p_ref = U_clean[:, 2] - U_clean[:, 2].mean()
    p_min, p_max = p_ref.min(), p_ref.max()

    for ax, p_raw, title in [
        (axes[0], U_clean[:, 2], 'Analytical'),
        (axes[1], U_pred[:, 2], 'PINN reconstruction'),
    ]:
        p = p_raw - p_raw.mean()  # pressure is defined up to a constant
        sc = ax.scatter(X_data[:, 0], X_data[:, 1], c=p,
                        cmap='plasma', s=20, vmin=p_min, vmax=p_max)
        ax.set_title(title)
        ax.set_aspect('equal')
        fig.colorbar(sc, ax=ax, shrink=0.8, label='p (centered)')

    fig.suptitle('Pressure field - never supervised, inferred from physics', fontsize=14)
    save_figure(fig, "diagnostic", FIGURES_DIR)


def main():
    parser = argparse.ArgumentParser(description="2D Navier-Stokes PINN denoising")
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--no-lbfgs", action="store_true",
                        help="Skip the L-BFGS phase (for short runs)")
    parser.add_argument("--lbfgs-iters", type=int, default=1500)
    parser.add_argument("--w-pde", type=float, default=1.0)
    parser.add_argument("--w-data", type=float, default=5.0)
    args = parser.parse_args()

    use_lbfgs = not args.no_lbfgs

    os.makedirs(FIGURES_DIR, exist_ok=True)
    print(f"== {EXPERIMENT_NAME} ==")
    print_device_info()

    problem = NS2DDenoising(
        L=1.0, H=0.5, U_max=1.0,
        nu=0.01, noise_sigma=0.10, seed=42,
        data_dir=DATA_DIR,
    )

    X_data, _ = problem.get_data_points()
    _, U_clean = problem.get_clean_data()
    U_noisy = problem.U_noisy
    rmse_noisy = problem.noise_rmse

    print(f"Data: {X_data.shape[0]} points, velocity noise RMSE {rmse_noisy:.6f}")

    setup_wandb(EXPERIMENT_NAME, {
        "epochs": args.epochs, "use_lbfgs": use_lbfgs,
        "hidden_layers": [64, 64, 64, 64],
        "w_pde": args.w_pde, "w_bc": 10.0, "w_data": args.w_data,
        "w_continuity": 5.0,
        "noise_sigma": problem.noise_sigma, "nu": problem.nu,
    })

    t0 = time.time()

    pinn, history, config = train(
        problem, args.epochs, args.w_pde, args.w_data,
        use_lbfgs, args.lbfgs_iters, make_wandb_callback("train"))
    U_pred = pinn.predict(X_data, normalize=True)
    pinn.save_model(os.path.join(OUTPUT_DIR, "checkpoint"))
    residuals = compute_ns_residuals(pinn, X_data)
    metrics = denoising_metrics(U_pred[:, :2], U_clean[:, :2], U_noisy[:, :2],
                                residuals, component_names=["u", "v"])
    wandb_summary({"final_rmse": metrics["rmse"],
                   "improvement_factor": metrics["improvement_factor"]})
    print(f"PINN: velocity RMSE {metrics['rmse']:.6f} "
          f"({metrics['improvement_factor']:.2f}x better than noisy input)")

    elapsed = time.time() - t0

    save_metrics_json(os.path.join(OUTPUT_DIR, "metrics.json"), {
        "experiment": EXPERIMENT_NAME,
        "title": "2D NS denoising (Poiseuille)",
        "noise_level": problem.noise_sigma,
        "epochs": args.epochs,
        "noisy_rmse": rmse_noisy,
        "modes": {"with_data": metrics},
    })

    save_config_snapshot(
        os.path.join(OUTPUT_DIR, "config_snapshot.json"),
        problem_info={"L": problem.L, "H": problem.H, "U_max": problem.U_max,
                      "nu": problem.nu, "noise_sigma": problem.noise_sigma,
                      "dpdx": problem.dpdx, "seed": problem.seed,
                      "n_data": int(X_data.shape[0]),
                      "data_loss": "velocity only (u, v); pressure unsupervised"},
        pinn_config=config, elapsed_sec=elapsed,
    )

    plot_comparison(X_data, U_clean, U_noisy, U_pred, rmse_noisy, metrics["rmse"])
    plot_profiles(X_data, U_clean, U_noisy, U_pred, problem)
    plot_residuals(X_data, residuals)
    plot_loss(history)
    plot_diagnostic(X_data, U_clean, U_pred)

    # clean / noisy / predicted point clouds for ParaView
    def _vel3(U):
        return np.column_stack([U[:, 0], U[:, 1], np.zeros(len(U))])
    export_comparison_sets(
        os.path.join(OUTPUT_DIR, "paraview"), X_data,
        {"clean": {"velocity": _vel3(U_clean), "u": U_clean[:, 0],
                   "v": U_clean[:, 1], "p": U_clean[:, 2]},
         "noisy": {"velocity": _vel3(U_noisy), "u": U_noisy[:, 0],
                   "v": U_noisy[:, 1]},
         "predicted": {"velocity": _vel3(U_pred), "u": U_pred[:, 0],
                       "v": U_pred[:, 1], "p": U_pred[:, 2]}},
    )

    wandb_finish()
    print(f"\nDone in {elapsed:.1f}s. Results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
