import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EXP_DIR)
DATA_DIR = os.path.join(EXP_DIR, "data")
sys.path.insert(0, ROOT)

spec = importlib.util.spec_from_file_location(
    "exp_10", os.path.join(EXP_DIR, "run_experiment.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# has to be set before tensorflow is imported, the c++ backend reads it once
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from pinn import PINN
from pinn.core.config import (PINNConfig, TrainingConfig, ModelConfig,
                              LossConfig)
from common import denoising_metrics, save_metrics_json, save_config_snapshot

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.titleweight": "bold",
    "font.size": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
})

U0, A, f = 1.0, 0.3, 2.0
T_total, nu, noise_sigma = 1.0, 0.01, 0.10
T_TARGETS = [0.0, 0.37, 0.63]
GEOMETRIES = ("straight", "stube")


def parse_sigmas(text):
    if not text:
        return None
    return tuple(float(part) for part in text.split(",") if part.strip())


def variant_tag(sigmas):
    """Makes the directory suffix out of sigma, empty when there is no encoding"""
    if not sigmas:
        return ""
    parts = []
    for sigma in sigmas:
        if float(sigma).is_integer():
            parts.append(str(int(sigma)))
        else:
            parts.append(f"{sigma:g}".replace("0.", "0", 1))
    return "_rff" + "".join(parts)


def build_problem(geometry):
    if geometry == "straight":
        return mod.StraightDuctUnsteady(
            L=1.0, H=0.5, W=0.5, T_total=T_total, U0=U0, A=A, f=f, nu=nu,
            noise_sigma=noise_sigma, seed=42, data_dir=DATA_DIR)
    cl = mod.STubeCenterline(L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2,
                             R_tube=0.15)
    return mod.StubeUnsteady(
        centerline=cl, T_total=T_total, U0=U0, A=A, f=f, nu=nu,
        noise_sigma=noise_sigma, seed=43, data_dir=DATA_DIR)


def save_fig(fig, figdir, stem):
    os.makedirs(figdir, exist_ok=True)
    out = os.path.join(figdir, f"{stem}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}", flush=True)


def probe_series(problem, X_data, U, pinn=None):
    """Velocity magnitude in one point over time

    The point is taken as the median of the coordinates, so roughly the axis.
    When pinn is passed it also evaluates on a fine time grid
    """
    unique_t = np.sort(np.unique(X_data[:, 0]))
    x_p, y_p, z_p = (np.median(X_data[:, 1]), np.median(X_data[:, 2]),
                     np.median(X_data[:, 3]))
    vals, probe_xyz = [], None
    for t_val in unique_t:
        mask = np.abs(X_data[:, 0] - t_val) < 1e-6
        d = np.sqrt((X_data[mask, 1] - x_p)**2 + (X_data[mask, 2] - y_p)**2 +
                    (X_data[mask, 3] - z_p)**2)
        idx = np.where(mask)[0][np.argmin(d)]
        if probe_xyz is None:
            probe_xyz = X_data[idx, 1:4]
        vals.append(np.sqrt(np.sum(U[idx, :3]**2)))
    if pinn is None:
        return unique_t, np.array(vals)
    t_f = np.linspace(0, problem.T_total, 200).astype(np.float32)
    X_f = np.column_stack([t_f,
                           np.full_like(t_f, probe_xyz[0]),
                           np.full_like(t_f, probe_xyz[1]),
                           np.full_like(t_f, probe_xyz[2])])
    U_f = pinn.predict(X_f, normalize=True)
    return unique_t, np.array(vals), t_f, np.sqrt(np.sum(U_f[:, :3]**2, axis=1))


def plot_quiver(problem, X_data, U_clean, U_noisy, U_pred, figdir):
    rows = [('Reference', U_clean), ('Zašuměná data', U_noisy),
            ('PINN', U_pred)]
    times = np.sort(np.unique(X_data[:, 0]))
    t_vals = [times[np.argmin(np.abs(times - t))] for t in T_TARGETS]
    z_all = X_data[:, 3]
    z_uni = np.sort(np.unique(np.round(z_all, 6)))
    z_mid = z_uni[len(z_uni) // 2]
    z_tol = 1e-6 if isinstance(problem, mod.StraightDuctUnsteady) else 0.02

    vmax, masks = 0.0, {}
    for t_val in t_vals:
        m = (np.abs(X_data[:, 0] - t_val) < 1e-6) & \
            (np.abs(z_all - z_mid) < z_tol)
        masks[t_val] = m
        vmax = max(vmax, np.sqrt(np.sum(U_clean[m, :3]**2, axis=1)).max())

    fig, axes = plt.subplots(3, len(t_vals),
                             figsize=(5.2 * len(t_vals), 3.4 * 3))
    for col, t_val in enumerate(t_vals):
        m = masks[t_val]
        for row, (label, U) in enumerate(rows):
            ax = axes[row, col]
            vmag = np.sqrt(np.sum(U[m, :3]**2, axis=1))
            q = ax.quiver(X_data[m, 1], X_data[m, 2], U[m, 0], U[m, 1], vmag,
                          cmap='coolwarm', clim=(0, vmax),
                          angles='xy', scale_units='xy',
                          scale=8.0, width=0.006)
            ax.set_aspect('equal')
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.margins(0.05)
            if row == 0:
                ax.set_title(f't = {t_val:.3f}')
            if row == 2:
                ax.set_xlabel('x')
            if col == 0:
                ax.set_ylabel(f'{label}\ny', multialignment='center')
    fig.colorbar(q, ax=axes.ravel().tolist(), shrink=0.75, label='|v|')
    save_fig(fig, figdir, "quiver_singlephase")


def plot_diagnostic(problem, X_data, U_clean, U_noisy, U_pred, pinn, figdir):
    t_i, v_clean, t_f, v_fine = probe_series(problem, X_data, U_clean, pinn)
    _, v_noisy = probe_series(problem, X_data, U_noisy)
    _, v_pred = probe_series(problem, X_data, U_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    tt = np.linspace(0, problem.T_total, 500)
    ax.plot(tt, mod.pulsatile_amplitude(tt, problem.U0, problem.A, problem.f),
            'b-', lw=2)
    ax.axhline(problem.U0, color='gray', ls='--',
               label=f'$U_0$ = {problem.U0}')
    ax.set_xlabel('čas t')
    ax.set_ylabel(r'$u_{\mathrm{vstup}}(t)$')
    ax.set_title(f'Vstup: u(t) = {problem.U0} + {problem.A} '
                 f'sin(2π·{problem.f}·t)', fontweight='normal')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()

    ax = axes[1]
    ax.plot(t_i, v_clean, 'ko-', lw=2, ms=5,
            label='Reference (měřicí okamžiky)')
    ax.scatter(t_i, v_noisy, c='red', alpha=0.6, s=35, zorder=5,
               label='Zašuměná data')
    ax.plot(t_f, v_fine, 'b-', lw=1.5, label='PINN (spojitě v čase)')
    ax.plot(t_i, v_pred, 'b.', ms=8)
    ax.set_xlabel('čas t')
    ax.set_ylabel('|v| v kontrolním bodě')
    ax.set_title('Kontrolní bod na ose během pulzního cyklu',
                 fontweight='normal')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, figdir, "diagnostic_singlephase")


def plot_probe(probe_store, tag):
    """Both geometries next to each other, one figure per encoding"""
    panels = [(g, t) for g, t in
              [("straight", 'Přímý kanál'), ("stube", 'Trubice tvaru S')]
              if g in probe_store]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5),
                             sharey=True, squeeze=False)
    for ax, (geometry, title) in zip(axes[0], panels):
        (t_i, v_clean, t_f, v_fine), v_noisy = probe_store[geometry]
        ax.plot(t_i, v_clean, 'ko-', lw=2, ms=5,
                label='Reference (měřicí okamžiky)')
        ax.scatter(t_i, v_noisy, c='red', alpha=0.6, s=35, zorder=5,
                   label='Zašuměná data')
        ax.plot(t_f, v_fine, 'b-', lw=1.5, label='PINN (spojitě v čase)')
        ax.set_xlabel('čas t')
        ax.set_title(title)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.margins(x=0.02, y=0.05)
    axes[0][0].set_ylabel('|v| v kontrolním bodě')
    axes[0][0].legend()
    fig.tight_layout()
    save_fig(fig, os.path.join(EXP_DIR, "figures"),
             f"probe{tag}_singlephase")


def run_one(geometry, sigmas, tag, args, probe_store):
    out_dir = os.path.join(EXP_DIR, f"results_singlephase{tag}", geometry)
    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)

    print(f"\n===== {geometry}: single-phase, sigmas={sigmas} =====",
          flush=True)
    problem = build_problem(geometry)
    X_data, _ = problem.get_data_points()
    _, U_clean = problem.get_clean_data()
    U_noisy = problem.U_noisy
    print(f"{X_data.shape[0]} data points, noise RMSE "
          f"{problem.noise_rmse:.6f}", flush=True)

    config = PINNConfig(
        model=ModelConfig(hidden_layers=(80, 80, 80, 80, 80),
                          activation='tanh',
                          fourier_feature_sigmas=sigmas,
                          fourier_feature_dim=64),
        training=TrainingConfig(
            adam_epochs=args.epochs, adam_lr=1e-3,
            use_lbfgs=not args.no_lbfgs, lbfgs_maxiter=args.lbfgs_iters,
            adam_clipnorm=1.0,
            log_every=max(1, args.epochs // 20),
        ),
        sampling=mod._sampling_config(),
        loss=LossConfig(w_pde=0.05, w_bc=5.0, w_ic=2.0, w_data=5.0,
                        pde_weights={"Rc": 1.0}),
    )

    t0 = time.time()
    pinn = PINN(problem, config)
    history = pinn.train(verbose=True, configure_device=False)
    elapsed = time.time() - t0

    U_pred = pinn.predict(X_data, normalize=True)
    pinn.save_model(os.path.join(out_dir, "checkpoint"))
    residuals = mod.compute_ns_residuals(pinn, X_data)
    metrics = denoising_metrics(U_pred[:, :3], U_clean[:, :3],
                                U_noisy[:, :3], residuals,
                                component_names=["u", "v", "w"])
    print(f"{geometry}: velocity RMSE {metrics['rmse']:.6f} "
          f"({metrics['improvement_factor']:.2f}x vs noisy) "
          f"relL2 {metrics['relative_l2']*100:.1f}% in {elapsed:.0f}s",
          flush=True)

    save_metrics_json(os.path.join(out_dir, "metrics.json"), {
        "experiment": "06_ns_pulsatile",
        "variant": f"single_phase{tag}",
        "geometry": geometry,
        "epochs": args.epochs,
        "fourier_feature_sigmas": list(sigmas) if sigmas else None,
        "noisy_rmse": problem.noise_rmse,
        "modes": {"with_data": metrics},
    })
    save_config_snapshot(
        os.path.join(out_dir, "config_snapshot.json"),
        problem_info={"geometry": geometry,
                      "variant": f"single-phase, RFF sigmas={sigmas}",
                      "U0": U0, "A": A, "f": f, "T_total": T_total,
                      "nu": nu, "noise_sigma": noise_sigma,
                      "n_data": int(X_data.shape[0])},
        pinn_config=config, elapsed_sec=elapsed,
    )
    with open(os.path.join(out_dir, "history.json"), "w") as fh:
        json.dump({k: [float(v) for v in vals]
                   for k, vals in history.items()}, fh)

    plot_quiver(problem, X_data, U_clean, U_noisy, U_pred, figdir)
    plot_diagnostic(problem, X_data, U_clean, U_noisy, U_pred, pinn, figdir)

    probe_store[geometry] = (
        probe_series(problem, X_data, U_clean, pinn),
        probe_series(problem, X_data, U_noisy)[1],
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Training in one phase, physics on from the start")
    parser.add_argument("--sigma", default=None,
                        help="RFF sigma, comma separated (0.3 or 1,5,10), "
                             "leave out for no encoding")
    parser.add_argument("--epochs", type=int, default=60000)
    parser.add_argument("--lbfgs-iters", type=int, default=500)
    parser.add_argument("--no-lbfgs", action="store_true")
    parser.add_argument("--geometry", choices=[*GEOMETRIES, "both"],
                        default="both")
    args = parser.parse_args()

    sigmas = parse_sigmas(args.sigma)
    tag = variant_tag(sigmas)
    geometries = GEOMETRIES if args.geometry == "both" else (args.geometry,)

    results, probe_store = {}, {}
    for geometry in geometries:
        results[geometry] = run_one(geometry, sigmas, tag, args, probe_store)

    plot_probe(probe_store, tag)

    print(f"\n===== SUMMARY (single-phase, sigmas={sigmas}) =====", flush=True)
    for name, m in results.items():
        print(f"{name:<10} impr {m['improvement_factor']:.2f} "
              f"rmse {m['rmse']:.4f} relL2 {m['relative_l2']*100:.1f}%",
              flush=True)


if __name__ == "__main__":
    main()
