import os
import sys
import argparse
import numpy as np
import yaml

# the vtk writer is shared, see common/vtkio.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.vtkio import save_vtp

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def poiseuille_2d(points, H=0.5, U_max=1.0, nu=0.01):
    """Exact 2D Poiseuille flow in a channel"""
    y = points[:, 1]
    dpdx = -8.0 * nu * U_max / H**2
    u = 4.0 * U_max * (y / H) * (1.0 - y / H)
    v = np.zeros_like(u)
    p = dpdx * points[:, 0]
    return np.column_stack([u, v, p]).astype(np.float32)


def make_grid(nx, ny, L=1.0, H=0.5):
    """Structured grid over the whole channel"""
    x = np.linspace(0, L, nx)
    y = np.linspace(0, H, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return np.column_stack([X.ravel(), Y.ravel()]).astype(np.float32)


def save_csv(path, points, uvp):
    """Coordinates plus velocity and pressure as csv"""
    header = "x,y,u,v,p"
    data = np.hstack([points, uvp])
    np.savetxt(path, data, delimiter=',', header=header, comments='',
               fmt='%.8e')
    print(f"  CSV saved: {path}  ({points.shape[0]} rows)")


def generate(nx=30, ny=20, L=1.0, H=0.5, U_max=1.0, nu=0.01,
             noise_sigma=0.1, seed=42):
    """Makes the clean and the noisy data and writes all the files"""

    print("Generating 2D Poiseuille channel flow data")
    np.random.seed(seed)

    points = make_grid(nx, ny, L, H)
    N = points.shape[0]
    print(f"Grid: {nx} x {ny} = {N} points")
    print(f"Domain: [0,{L}] x [0,{H}]")

    U_clean = poiseuille_2d(points, H, U_max, nu)

    # only the velocity gets noise, pressure stays clean
    noise_uv = noise_sigma * np.random.randn(N, 2).astype(np.float32)
    U_noisy = U_clean.copy()
    U_noisy[:, :2] += noise_uv

    noise_rmse = float(np.sqrt(np.mean(noise_uv**2)))
    print(f"Noise sigma: {noise_sigma}, actual noise RMSE: {noise_rmse:.6f}")

    print("\nSaving CSV files...")
    save_csv(os.path.join(OUTPUT_DIR, "clean.csv"), points, U_clean)
    save_csv(os.path.join(OUTPUT_DIR, "noisy.csv"), points, U_noisy)

    print("\nSaving VTP files for ParaView...")
    # (u, v, 0) so the arrow glyphs in paraview work
    vel_clean_3d = np.column_stack([U_clean[:, :2], np.zeros(N)])
    vel_noisy_3d = np.column_stack([U_noisy[:, :2], np.zeros(N)])

    save_vtp(os.path.join(OUTPUT_DIR, "clean.vtp"), points, {
        "velocity": vel_clean_3d,
        "u": U_clean[:, 0],
        "v": U_clean[:, 1],
        "pressure": U_clean[:, 2],
        "velocity_magnitude": np.sqrt(np.sum(U_clean[:, :2]**2, axis=1)),
    })
    save_vtp(os.path.join(OUTPUT_DIR, "noisy.vtp"), points, {
        "velocity": vel_noisy_3d,
        "u": U_noisy[:, 0],
        "v": U_noisy[:, 1],
        "pressure": U_noisy[:, 2],
        "velocity_magnitude": np.sqrt(np.sum(U_noisy[:, :2]**2, axis=1)),
    })

    dpdx = -8.0 * nu * U_max / H**2
    params = {
        "experiment": "03_ns_channel_2d",
        "ground_truth": "2D Poiseuille (exact NS solution)",
        "formula": "u = 4*U_max*(y/H)(1-y/H), v=0, p=dpdx*x",
        "grid": {"nx": nx, "ny": ny, "n_total": N},
        "domain": {"L": L, "H": H},
        "physics": {"U_max": U_max, "nu": nu, "rho": 1.0, "dpdx": round(dpdx, 6)},
        "noise": {
            "sigma": noise_sigma,
            "applied_to": "u, v (NOT pressure)",
            "actual_rmse": round(noise_rmse, 6),
        },
        "seed": seed,
        "files": {
            "clean_csv": "clean.csv",
            "noisy_csv": "noisy.csv",
            "clean_vtp": "clean.vtp",
            "noisy_vtp": "noisy.vtp",
        },
    }
    params_path = os.path.join(OUTPUT_DIR, "params.yaml")
    with open(params_path, 'w') as f:
        yaml.dump(params, f, default_flow_style=False, sort_keys=False)
    print(f"\n  Params saved: {params_path}")

    print(f"\n  Open in ParaView:")
    print(f"    clean.vtp  - color by 'u' or 'velocity_magnitude'")
    print(f"    noisy.vtp  - same fields, with noise")
    print(f"    Use Glyph filter → Arrow to visualize velocity vectors")
    print("\nDone")

    return points, U_clean, U_noisy, noise_rmse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 2D Poiseuille data")
    parser.add_argument("--nx", type=int, default=30)
    parser.add_argument("--ny", type=int, default=20)
    parser.add_argument("--L", type=float, default=1.0)
    parser.add_argument("--H", type=float, default=0.5)
    parser.add_argument("--U_max", type=float, default=1.0)
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--noise_sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(**vars(args))
