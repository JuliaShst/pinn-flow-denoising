import os
import sys
import argparse
import numpy as np
import yaml

# the vtk writer is shared, see common/vtkio.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.vtkio import save_vtp

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def poiseuille_3d(points, L=1.0, H=0.5, W=0.5, U_max=1.0):
    """Approximate 3D Poiseuille flow in a rectangular duct

    u(y,z) = 16*U_max*(y/H)(1 - y/H)*(z/W)(1 - z/W), v = w = 0 and the
    pressure drops linearly, p = -x/L
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    u = 16.0 * U_max * (y / H) * (1.0 - y / H) * (z / W) * (1.0 - z / W)
    v = np.zeros_like(u)
    w = np.zeros_like(u)
    p = -x / L
    return np.column_stack([u, v, w, p]).astype(np.float32)


def make_grid(nx, ny, nz, L=1.0, H=0.5, W=0.5):
    """Structured grid over the whole duct"""
    x = np.linspace(0, L, nx)
    y = np.linspace(0, H, ny)
    z = np.linspace(0, W, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)


def save_csv(path, points, uvwp):
    """Coordinates plus velocity and pressure as csv"""
    header = "x,y,z,u,v,w,p"
    data = np.hstack([points, uvwp])
    np.savetxt(path, data, delimiter=',', header=header, comments='',
               fmt='%.8e')
    print(f"  CSV saved: {path}  ({points.shape[0]} rows)")


def generate(nx=15, ny=12, nz=12, L=1.0, H=0.5, W=0.5,
             U_max=1.0, nu=0.01, noise_sigma=0.1, seed=42):
    """Makes the clean and the noisy data and writes all the files"""

    print("Generating 3D Poiseuille duct flow data")
    np.random.seed(seed)

    points = make_grid(nx, ny, nz, L, H, W)
    N = points.shape[0]
    print(f"Grid: {nx} x {ny} x {nz} = {N} points")
    print(f"Domain: [0,{L}] x [0,{H}] x [0,{W}]")

    U_clean = poiseuille_3d(points, L, H, W, U_max)

    # only the velocity gets noise, pressure stays clean
    noise_uvw = noise_sigma * np.random.randn(N, 3).astype(np.float32)
    U_noisy = U_clean.copy()
    U_noisy[:, :3] += noise_uvw

    noise_rmse = float(np.sqrt(np.mean(noise_uvw**2)))
    print(f"Noise sigma: {noise_sigma}, actual noise RMSE: {noise_rmse:.6f}")

    print("\nSaving CSV files...")
    save_csv(os.path.join(OUTPUT_DIR, "clean.csv"), points, U_clean)
    save_csv(os.path.join(OUTPUT_DIR, "noisy.csv"), points, U_noisy)

    print("\nSaving VTP files for ParaView...")
    save_vtp(os.path.join(OUTPUT_DIR, "clean.vtp"), points, {
        "velocity": U_clean[:, :3],
        "u": U_clean[:, 0],
        "v": U_clean[:, 1],
        "w": U_clean[:, 2],
        "pressure": U_clean[:, 3],
        "velocity_magnitude": np.sqrt(np.sum(U_clean[:, :3]**2, axis=1)),
    })
    save_vtp(os.path.join(OUTPUT_DIR, "noisy.vtp"), points, {
        "velocity": U_noisy[:, :3],
        "u": U_noisy[:, 0],
        "v": U_noisy[:, 1],
        "w": U_noisy[:, 2],
        "pressure": U_noisy[:, 3],
        "velocity_magnitude": np.sqrt(np.sum(U_noisy[:, :3]**2, axis=1)),
    })

    params = {
        "experiment": "04_ns_duct_3d",
        "ground_truth": "3D Poiseuille (approximate)",
        "formula": "u = 16*U_max*(y/H)(1-y/H)*(z/W)(1-z/W), v=w=0, p=-x/L",
        "grid": {"nx": nx, "ny": ny, "nz": nz, "n_total": N},
        "domain": {"L": L, "H": H, "W": W},
        "physics": {"U_max": U_max, "nu": nu, "rho": 1.0},
        "noise": {
            "sigma": noise_sigma,
            "applied_to": "u, v, w (NOT pressure)",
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
    parser = argparse.ArgumentParser(description="Generate 3D Poiseuille data")
    parser.add_argument("--nx", type=int, default=15)
    parser.add_argument("--ny", type=int, default=12)
    parser.add_argument("--nz", type=int, default=12)
    parser.add_argument("--L", type=float, default=1.0)
    parser.add_argument("--H", type=float, default=0.5)
    parser.add_argument("--W", type=float, default=0.5)
    parser.add_argument("--U_max", type=float, default=1.0)
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--noise_sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(**vars(args))
