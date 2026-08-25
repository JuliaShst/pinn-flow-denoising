import argparse
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

# has to be set before tensorflow is imported, the c++ backend reads it once
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from pinn import PINN
from pinn.core.config import PINNConfig, TrainingConfig, SamplingConfig, ModelConfig, LossConfig
from pinn.core.base import BaseProblem, BaseSampler
from pinn.equations.navier_stokes import NavierStokes3DSteady
from pinn.utils.device import print_device_info

from generate_data import (STubeCenterline, sample_stube_grid, sample_stube_random,
                           poiseuille_stube)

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


class StubeFlowSampler(BaseSampler):
    """Samples in the curvilinear (s, r, alpha) of the tube and maps to xyz"""

    def __init__(self, centerline):
        self.cl = centerline

    def sample_interior(self, n_points):
        pts, _, _ = sample_stube_random(self.cl, n_points)
        return pts

    def sample_boundary(self, n_points, boundary_name):
        R = self.cl.R_tube
        if boundary_name == "inlet":
            return self._sample_cross_section(0.0, n_points)
        elif boundary_name == "outlet":
            return self._sample_cross_section(self.cl.S_total, n_points)
        elif boundary_name == "wall":
            s = np.random.uniform(0, self.cl.S_total, n_points)
            alpha = np.random.uniform(0, 2 * np.pi, n_points)
            C, T, N, B = self.cl.evaluate_batch(s)
            pts = C + R * np.cos(alpha[:, None]) * N + R * np.sin(alpha[:, None]) * B
            return pts.astype(np.float32)
        else:
            raise ValueError(f"Unknown boundary: {boundary_name}")

    def _sample_cross_section(self, s_val, n_points):
        R = self.cl.R_tube
        C, T, N, B = self.cl.evaluate(s_val)
        r = R * np.sqrt(np.random.uniform(0, 1, n_points))
        alpha = np.random.uniform(0, 2 * np.pi, n_points)
        pts = C[None, :] + r[:, None] * np.cos(alpha[:, None]) * N[None, :] + \
              r[:, None] * np.sin(alpha[:, None]) * B[None, :]
        return pts.astype(np.float32)

    def get_boundary_names(self):
        return ["inlet", "outlet", "wall"]


class StubeDenoising(BaseProblem):
    """S-tube flow with noise on the velocity

    The network gets physical (x, y, z), the normalization maps the bounding
    box of the tube onto [-1, 1] in every direction
    """

    def __init__(self, centerline=None, U_max=1.0, nu=0.01,
                 noise_sigma=0.1, seed=42, data_dir=None):
        if centerline is None:
            centerline = STubeCenterline()
        self.cl = centerline
        self.U_max = U_max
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

        self._equation = NavierStokes3DSteady(
            rho=1.0, nu=nu,
            scale_x=self.bb_range[0] / 2.0,
            scale_y=self.bb_range[1] / 2.0,
            scale_z=self.bb_range[2] / 2.0,
        )
        self._sampler = StubeFlowSampler(centerline)

        np.random.seed(seed)
        self._load_or_generate_data(data_dir)

    def _load_or_generate_data(self, data_dir=None):
        if data_dir is not None:
            clean_csv = os.path.join(data_dir, "clean.csv")
            noisy_csv = os.path.join(data_dir, "noisy.csv")
            aux_csv = os.path.join(data_dir, "aux_coords.csv")
            if os.path.exists(clean_csv) and os.path.exists(noisy_csv):
                print(f"Loading data from {data_dir}/")
                clean = np.loadtxt(clean_csv, delimiter=',', skiprows=1, dtype=np.float32)
                noisy = np.loadtxt(noisy_csv, delimiter=',', skiprows=1, dtype=np.float32)
                self.X_data = clean[:, :3]
                self.U_clean = clean[:, 3:]
                self.U_noisy = noisy[:, 3:]
                self.noise_rmse = float(np.sqrt(np.mean(
                    (self.U_noisy[:, :3] - self.U_clean[:, :3])**2)))

                if os.path.exists(aux_csv):
                    aux = np.loadtxt(aux_csv, delimiter=',', skiprows=1, dtype=np.float32)
                    self.s_vals = aux[:, 0]
                    self.r_vals = aux[:, 1]
                else:
                    self.s_vals = None
                    self.r_vals = None
                return

        print("Data files not found; generating inline.")
        pts, s_vals, r_vals = sample_stube_grid(
            self.cl, n_axial=40, n_radial=6, n_angular=10)
        self.X_data = pts
        self.s_vals = s_vals
        self.r_vals = r_vals
        self.U_clean = poiseuille_stube(pts, s_vals, r_vals, self.cl, self.U_max)

        noise_uvw = self.noise_sigma * np.random.randn(pts.shape[0], 3).astype(np.float32)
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
        return "StubeDenoising"

    def normalize_inputs(self, points):
        normalized = points.copy()
        for i in range(3):
            normalized[:, i] = 2.0 * (normalized[:, i] - self.bb_min[i]) / self.bb_range[i] - 1.0
        return normalized.astype(np.float32)

    def denormalize_inputs(self, points):
        physical = points.copy()
        for i in range(3):
            physical[:, i] = (physical[:, i] + 1.0) / 2.0 * self.bb_range[i] + self.bb_min[i]
        return physical.astype(np.float32)

    def get_boundary_conditions(self):
        def wall_bc(points):
            # no-slip on the velocity, the pressure column stays free
            return np.zeros((points.shape[0], 3), dtype=np.float32)

        def inlet_bc(points):
            # parabolic profile along the inlet tangent, p = 0 so the pressure
            # is not just fixed up to a constant
            R = self.cl.R_tube
            C, T, _, _ = self.cl.evaluate(0.0)
            disp = points - C[None, :]
            r = np.sqrt(np.sum(disp**2, axis=1))
            speed = self.U_max * (1.0 - np.clip(r / R, 0, 1)**2)
            p = np.zeros(points.shape[0], dtype=np.float32)
            return np.column_stack(
                [speed * T[0], speed * T[1], speed * T[2], p]).astype(np.float32)

        return {
            "wall":  {"type": "dirichlet", "value": wall_bc,  "weight": 10.0, "n_points": 200},
            "inlet": {"type": "dirichlet", "value": inlet_bc, "weight": 5.0,  "n_points": 100},
        }

    def get_data_points(self):
        # velocity only, the pressure never enters the data term
        return self.X_data, self.U_noisy[:, :3]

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
            n_interior=10000,   # the curved geometry needs a denser cloud
            n_boundary=300,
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


def plot_comparison(X_data, U_clean, U_noisy, U_pred):
    """Speed along the tube, projected into the x-y plane"""
    vmag = {
        'Ground truth': np.sqrt(np.sum(U_clean[:, :3]**2, axis=1)),
        'Noisy input': np.sqrt(np.sum(U_noisy[:, :3]**2, axis=1)),
        'PINN reconstruction': np.sqrt(np.sum(U_pred[:, :3]**2, axis=1)),
    }
    vmin, vmax = 0, vmag['Ground truth'].max()

    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    for ax, (title, field) in zip(axes, vmag.items()):
        sc = ax.scatter(X_data[:, 0], X_data[:, 1], c=field, cmap='coolwarm',
                        s=3, vmin=vmin, vmax=vmax, alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        fig.colorbar(sc, ax=ax, shrink=0.7, label='|v|')

    fig.suptitle('S-tube velocity magnitude (x-y projection)', fontsize=14)
    save_figure(fig, "comparison", FIGURES_DIR)


def plot_profiles(U_clean, U_pred, problem):
    """Radial profiles of the speed in the inlet leg, the bend and the outlet"""
    if problem.s_vals is None:
        return

    locations = [
        (0.15 * problem.cl.S_total, "Inlet leg (s = 15%)"),
        (0.50 * problem.cl.S_total, "Bend (s = 50%)"),
        (0.85 * problem.cl.S_total, "Outlet leg (s = 85%)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, (s_target, label) in zip(axes, locations):
        s_unique = np.unique(problem.s_vals)
        s_closest = s_unique[np.argmin(np.abs(s_unique - s_target))]
        idx = np.abs(problem.s_vals - s_closest) < 1e-6
        if np.sum(idx) < 3:
            continue

        r_local = problem.r_vals[idx]
        vmag_clean = np.sqrt(np.sum(U_clean[idx, :3]**2, axis=1))
        vmag_pred = np.sqrt(np.sum(U_pred[idx, :3]**2, axis=1))

        order = np.argsort(r_local)
        R = problem.cl.R_tube
        r_fine = np.linspace(0, R, 100)
        parabola = float(np.max(vmag_clean)) * (1 - (r_fine / R)**2)

        ax.plot(r_fine, parabola, 'k:', lw=1.5, label='Poiseuille')
        ax.scatter(r_local[order], vmag_clean[order], c='k', s=30,
                   zorder=5, label='Ground truth')
        ax.plot(r_local[order], vmag_pred[order], 'b--', lw=1.8, label='PINN')
        ax.set_xlabel('Radial distance r')
        ax.set_ylabel('|v|')
        ax.set_title(label)
        ax.legend(fontsize=9)

    fig.suptitle('Radial velocity profiles along the S-tube', fontsize=14)
    save_figure(fig, "profiles", FIGURES_DIR)


def plot_centerline(U_clean, U_noisy, U_pred, problem):
    """Speed along the centerline against the arc length"""
    if problem.r_vals is None:
        return

    near_center = problem.r_vals < 0.02 * problem.cl.R_tube
    if np.sum(near_center) < 5:
        near_center = problem.r_vals < 0.1 * problem.cl.R_tube

    s_line = problem.s_vals[near_center]
    order = np.argsort(s_line)
    s_sorted = s_line[order]

    def vmag(U):
        return np.sqrt(np.sum(U[near_center, :3]**2, axis=1))[order]

    fig = plt.figure(figsize=(12, 5))
    plt.plot(s_sorted, vmag(U_clean), 'k-', lw=3, label='Ground truth')
    plt.scatter(s_sorted, vmag(U_noisy), c='red', alpha=0.4, s=30, label='Noisy')
    plt.plot(s_sorted, vmag(U_pred), 'b--', lw=2, label='PINN')
    plt.xlabel('Arc length s')
    plt.ylabel('|v| at centerline')
    plt.title('Velocity along the tube centerline')
    plt.legend()
    save_figure(fig, "centerline", FIGURES_DIR)


def plot_residuals(X_data, residuals):
    """Size of the whole NS residual along the tube"""
    r = np.sqrt(sum(residuals[k][:, 0]**2 for k in ("Ru", "Rv", "Rw", "Rc")))

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(X_data[:, 0], X_data[:, 1], c=r, cmap='magma',
                    s=3, vmin=0, vmax=max(r.max(), 1e-8), alpha=0.8)
    ax.set_title(f'NS residual magnitude, |R| L2 = {np.sqrt(np.mean(r**2)):.3e}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    fig.colorbar(sc, ax=ax, label='|R|')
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


def main():
    parser = argparse.ArgumentParser(description="S-tube 3D NS PINN denoising")
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--no-lbfgs", action="store_true",
                        help="Skip the L-BFGS phase (for short runs)")
    parser.add_argument("--lbfgs-iters", type=int, default=1500)
    parser.add_argument("--w-pde", type=float, default=0.1,
                        help="Small default: the reference flow only "
                             "approximates NS, the physics term regularizes")
    parser.add_argument("--w-data", type=float, default=5.0)
    args = parser.parse_args()

    use_lbfgs = not args.no_lbfgs

    os.makedirs(FIGURES_DIR, exist_ok=True)
    print(f"== {EXPERIMENT_NAME} ==")
    print_device_info()

    cl = STubeCenterline(L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2, R_tube=0.15)
    problem = StubeDenoising(
        centerline=cl,
        U_max=1.0, nu=0.01, noise_sigma=0.10, seed=42,
        data_dir=DATA_DIR,
    )

    X_data, _ = problem.get_data_points()
    _, U_clean = problem.get_clean_data()
    U_noisy = problem.U_noisy
    rmse_noisy = problem.noise_rmse

    print(f"S-tube arc length {cl.S_total:.4f}, "
          f"{X_data.shape[0]} data points, velocity noise RMSE {rmse_noisy:.6f}")

    setup_wandb(EXPERIMENT_NAME, {
        "epochs": args.epochs, "use_lbfgs": use_lbfgs,
        "hidden_layers": [64, 64, 64, 64],
        "w_pde": args.w_pde, "w_bc": 10.0, "w_data": args.w_data,
        "w_continuity": 5.0,
        "noise_sigma": problem.noise_sigma, "nu": problem.nu,
        "S_total": round(cl.S_total, 6), "R_tube": cl.R_tube,
    })

    t0 = time.time()

    pinn, history, config = train(
        problem, args.epochs, args.w_pde, args.w_data,
        use_lbfgs, args.lbfgs_iters, make_wandb_callback("train"))
    U_pred = pinn.predict(X_data, normalize=True)
    pinn.save_model(os.path.join(OUTPUT_DIR, "checkpoint"))
    residuals = compute_ns_residuals(pinn, X_data)
    metrics = denoising_metrics(U_pred[:, :3], U_clean[:, :3], U_noisy[:, :3],
                                residuals, component_names=["u", "v", "w"])
    wandb_summary({"final_rmse": metrics["rmse"],
                   "improvement_factor": metrics["improvement_factor"]})
    print(f"PINN: velocity RMSE {metrics['rmse']:.6f} "
          f"({metrics['improvement_factor']:.2f}x better than noisy input)")

    elapsed = time.time() - t0

    save_metrics_json(os.path.join(OUTPUT_DIR, "metrics.json"), {
        "experiment": EXPERIMENT_NAME,
        "title": "3D NS denoising (S-tube)",
        "noise_level": problem.noise_sigma,
        "epochs": args.epochs,
        "noisy_rmse": rmse_noisy,
        "modes": {"with_data": metrics},
    })

    save_config_snapshot(
        os.path.join(OUTPUT_DIR, "config_snapshot.json"),
        problem_info={"geometry": "S-tube",
                      "L1": cl.L1, "L_vert": cl.L_vert, "L2": cl.L2,
                      "R_bend": cl.R_bend, "R_tube": cl.R_tube,
                      "S_total": round(cl.S_total, 6),
                      "U_max": problem.U_max, "nu": problem.nu,
                      "noise_sigma": problem.noise_sigma, "seed": problem.seed,
                      "n_data": int(X_data.shape[0]),
                      "data_loss": "velocity only (u, v, w); pressure unsupervised"},
        pinn_config=config, elapsed_sec=elapsed,
    )

    plot_comparison(X_data, U_clean, U_noisy, U_pred)
    plot_profiles(U_clean, U_pred, problem)
    plot_centerline(U_clean, U_noisy, U_pred, problem)
    plot_residuals(X_data, residuals)
    plot_loss(history)

    # clean / noisy / predicted point clouds for ParaView
    def fields(U, with_p=True):
        f = {"velocity": U[:, :3],
             "velocity_magnitude": np.linalg.norm(U[:, :3], axis=1)}
        if with_p and U.shape[1] > 3:
            f["p"] = U[:, 3]
        if problem.s_vals is not None:
            f["arc_length"] = problem.s_vals
            f["radial_distance"] = problem.r_vals
        return f

    export_comparison_sets(
        os.path.join(OUTPUT_DIR, "paraview"), X_data,
        {"clean": fields(U_clean),
         "noisy": fields(U_noisy, with_p=False),
         "predicted": fields(U_pred)},
    )

    wandb_finish()
    print(f"\nDone in {elapsed:.1f}s. Results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
