"""Clean and noisy pulsatile flow data in 3D plus time

Two geometries, the straight duct from experiment 04 and the S-tube from
experiment 05. The inlet pulses as u(t) = U0 + A*sin(2*pi*f*t) and the field
at each time is the steady Poiseuille profile scaled by that amplitude

Only the amplitude changes in time, the spatial shape stays the same. That
means the reference does not satisfy the momentum equation, the time term is
left over, so the physics is only a weak regulariser in this experiment

Per geometry it writes clean.csv and noisy.csv, one .vtp per time step, the
matching .pvd collection for animating in ParaView, and params.yaml

    python generate_data.py
    python generate_data.py --geometry both --n_timesteps 20
"""

import os
import argparse
import numpy as np
import yaml

# the S-tube geometry comes from the S-tube experiment, importlib so the module name
# does not clash with this file
import sys
import importlib.util

def _import_module_from_path(module_name, file_path):
    """Import a module from a path, under a name of our own"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_EXPERIMENTS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_stube_gen = _import_module_from_path(
    "stube_generate_data",
    os.path.join(_EXPERIMENTS_DIR,
                 "05_ns_stube_3d", "data", "generate_data.py"))

sys.path.insert(0, _EXPERIMENTS_DIR)
from common.vtkio import save_vtp, save_pvd

STubeCenterline = _stube_gen.STubeCenterline
sample_stube_grid = _stube_gen.sample_stube_grid
poiseuille_stube = _stube_gen.poiseuille_stube
run_sanity_checks = _stube_gen.run_sanity_checks
verify_centerline_consistency = _stube_gen.verify_centerline_consistency

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def pulsatile_amplitude(t, U0=1.0, A=0.3, f=1.0):
    """How much the inlet velocity is scaled at time t

    u(t) = U0 + A*sin(2*pi*f*t), so U0 is the mean and A the amplitude of the
    pulse. Keep A below U0, otherwise the flow reverses
    """
    return U0 + A * np.sin(2.0 * np.pi * f * t)


def straight_duct_grid(nx=15, ny=12, nz=12, L=1.0, H=0.5, W=0.5):
    """Structured grid, the s and r come back as None, the duct has no centerline"""
    x = np.linspace(0, L, nx)
    y = np.linspace(0, H, ny)
    z = np.linspace(0, W, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)
    return pts


def poiseuille_straight(points, L=1.0, H=0.5, W=0.5, U_max=1.0):
    """Steady 3D Poiseuille profile, the same approximation as in 04"""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    u = 16.0 * U_max * (y / H) * (1.0 - y / H) * (z / W) * (1.0 - z / W)
    v = np.zeros_like(u)
    w = np.zeros_like(u)
    p = -x / L
    return np.column_stack([u, v, w, p]).astype(np.float32)


def save_csv_4d(path, times, points, uvwp_list):
    """All time steps into one csv, columns are t,x,y,z,u,v,w,p"""
    rows = []
    for t_val, uvwp in zip(times, uvwp_list):
        t_col = np.full((points.shape[0], 1), t_val, dtype=np.float32)
        row = np.hstack([t_col, points, uvwp])
        rows.append(row)
    data = np.vstack(rows)
    header = "t,x,y,z,u,v,w,p"
    np.savetxt(path, data, delimiter=',', header=header, comments='', fmt='%.8e')
    print(f"  CSV saved: {path}  ({data.shape[0]} rows, {len(times)} timesteps)")


def generate_for_geometry(geometry, points, s_vals, r_vals, centerline,
                          n_timesteps, T_total, U0, A, f, nu,
                          noise_sigma, seed, out_dir):
    """Makes the clean and the noisy data for one geometry"""
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)

    N = points.shape[0]
    times = np.linspace(0, T_total, n_timesteps)

    print(f"\n--- Geometry: {geometry} ---")
    print(f"Points: {N}, Timesteps: {n_timesteps}, T=[0, {T_total}]")
    print(f"Inlet: u(t) = {U0} + {A}*sin(2π*{f}*t)")

    # tangents are only needed for the S-tube, the duct does not have them
    T_all = None
    if centerline is not None and s_vals is not None:
        _, T_all, _, _ = centerline.evaluate_batch(s_vals)

    clean_list = []
    noisy_list = []
    vtp_clean_names = []
    vtp_noisy_names = []

    for ti, t_val in enumerate(times):
        # the steady profile just gets scaled by the pulse
        amp = pulsatile_amplitude(t_val, U0=U0, A=A, f=f)
        if geometry == "straight":
            U_steady = poiseuille_straight(points, U_max=1.0)
        else:
            U_steady = poiseuille_stube(points, s_vals, r_vals, centerline, U_max=1.0)

        # pressure scales the same way, quasi-steady
        U_clean = U_steady.copy()
        U_clean[:, :3] *= amp
        U_clean[:, 3] *= amp  # pressure scales with velocity

        # noise on the velocity only
        noise_uvw = noise_sigma * np.random.randn(N, 3).astype(np.float32)
        U_noisy = U_clean.copy()
        U_noisy[:, :3] += noise_uvw

        clean_list.append(U_clean)
        noisy_list.append(U_noisy)

        # one vtp per time step
        tag = f"{ti:04d}"
        c_name = f"clean_{tag}.vtp"
        n_name = f"noisy_{tag}.vtp"
        vtp_clean_names.append(c_name)
        vtp_noisy_names.append(n_name)

        speed_clean = np.sqrt(np.sum(U_clean[:, :3] ** 2, axis=1))
        extra_fields = {}
        if T_all is not None:
            cos_sim = np.sum(U_clean[:, :3] * T_all, axis=1) / (speed_clean + 1e-30)
            extra_fields = {
                "tangent": T_all.astype(np.float32),
                "cos_similarity": cos_sim.astype(np.float32),
                "arc_length": s_vals,
                "radial_distance": r_vals,
            }

        save_vtp(os.path.join(out_dir, c_name), points, {
            "velocity": U_clean[:, :3],
            "u": U_clean[:, 0], "v": U_clean[:, 1], "w": U_clean[:, 2],
            "pressure": U_clean[:, 3],
            "velocity_magnitude": speed_clean,
            **extra_fields,
        })
        save_vtp(os.path.join(out_dir, n_name), points, {
            "velocity": U_noisy[:, :3],
            "u": U_noisy[:, 0], "v": U_noisy[:, 1], "w": U_noisy[:, 2],
            "pressure": U_noisy[:, 3],
            "velocity_magnitude": np.sqrt(np.sum(U_noisy[:, :3] ** 2, axis=1)),
        })

    save_pvd(os.path.join(out_dir, "clean.pvd"), times, vtp_clean_names)
    save_pvd(os.path.join(out_dir, "noisy.pvd"), times, vtp_noisy_names)

    save_csv_4d(os.path.join(out_dir, "clean.csv"), times, points, clean_list)
    save_csv_4d(os.path.join(out_dir, "noisy.csv"), times, points, noisy_list)

    all_noise = np.vstack([n[:, :3] - c[:, :3] for c, n in zip(clean_list, noisy_list)])
    noise_rmse = float(np.sqrt(np.mean(all_noise ** 2)))

    # --- Sanity checks on one representative timestep (middle of time range) ---
    mid_ti = n_timesteps // 2
    if geometry == "stube" and s_vals is not None:
        print(f"\n  Running sanity checks on timestep {mid_ti} (t={times[mid_ti]:.3f})...")
        sanity = run_sanity_checks(points, s_vals, r_vals, clean_list[mid_ti],
                                   centerline, label=f"clean t={times[mid_ti]:.3f}")
    else:
        sanity = None

    bbmin = points.min(axis=0)
    bbmax = points.max(axis=0)

    params = {
        "experiment": "06_ns_pulsatile",
        "geometry": geometry,
        "ground_truth": "Quasi-steady Poiseuille scaled by pulsatile amplitude",
        "formula": f"v(x,t) = [U0 + A*sin(2πft)] * v_poiseuille(x); "
                   f"U0={U0}, A={A}, f={f}",
        "time": {"T_total": T_total, "n_timesteps": n_timesteps,
                 "timesteps": [round(float(t), 6) for t in times]},
        "grid": {"n_points_per_step": N,
                 "n_total": N * n_timesteps},
        "bounding_box": {
            "x": [round(float(bbmin[0]), 4), round(float(bbmax[0]), 4)],
            "y": [round(float(bbmin[1]), 4), round(float(bbmax[1]), 4)],
            "z": [round(float(bbmin[2]), 4), round(float(bbmax[2]), 4)],
        },
        "physics": {"U0": U0, "A": A, "f": f, "nu": nu, "rho": 1.0},
        "noise": {"sigma": noise_sigma,
                  "applied_to": "u, v, w (NOT pressure)",
                  "actual_rmse": round(noise_rmse, 6)},
        "sanity_checks": {
            "performed_on_timestep": mid_ti,
            "cosine_similarity_core": round(sanity["cosine_sim_core_mean"], 6) if sanity else "N/A (straight duct)",
            "wall_speed_mean": round(sanity["wall_speed_mean"], 6) if sanity else "N/A",
            "all_pass": sanity["all_pass"] if sanity else True,
        } if sanity is not None else {"note": "straight duct - no tangent alignment test needed"},
        "seed": seed,
    }

    with open(os.path.join(out_dir, "params.yaml"), 'w') as f:
        yaml.dump(params, f, default_flow_style=False, sort_keys=False)
    print(f"  Params saved: {os.path.join(out_dir, 'params.yaml')}")

    print(f"  Noise RMSE: {noise_rmse:.6f}")
    print(f"  Open in ParaView: clean.pvd or noisy.pvd (animate with time)")

    return times, clean_list, noisy_list, noise_rmse


def generate(geometry="both", n_timesteps=20, T_total=1.0,
             U0=1.0, A=0.3, f=2.0, nu=0.01, noise_sigma=0.1, seed=42,
             nx=15, ny=12, nz=12, L=1.0, H=0.5, W=0.5,
             n_axial=40, n_radial=6, n_angular=10,
             L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2, R_tube=0.15):
    """Runs the generation for one geometry or for both"""

    print("=" * 60)
    print("Generating 4D Pulsatile Flow Data")
    print("=" * 60)
    print(f"Inlet: u(t) = {U0} + {A}*sin(2π*{f}*t)")
    print(f"Time: [0, {T_total}], {n_timesteps} steps")

    if geometry in ("straight", "both"):
        pts = straight_duct_grid(nx, ny, nz, L, H, W)
        generate_for_geometry(
            "straight", pts, None, None, None,
            n_timesteps, T_total, U0, A, f, nu,
            noise_sigma, seed,
            os.path.join(OUTPUT_DIR, "straight"))

    if geometry in ("stube", "both"):
        cl = STubeCenterline(L1=L1, L_vert=L_vert, L2=L2,
                             R_bend=R_bend, R_tube=R_tube)
        # the tangent has to match dC/ds, same check as in 05
        max_err = verify_centerline_consistency(cl)
        print(f"\nS-tube centerline tangent consistency: max error = {max_err:.2e} "
              f"({'PASS' if max_err < 1e-3 else 'FAIL'})")
        pts, s_vals, r_vals = sample_stube_grid(
            cl, n_axial=n_axial, n_radial=n_radial, n_angular=n_angular)
        generate_for_geometry(
            "stube", pts, s_vals, r_vals, cl,
            n_timesteps, T_total, U0, A, f, nu,
            noise_sigma, seed + 1,  # different seed for S-tube noise
            os.path.join(OUTPUT_DIR, "stube"))

    print("\nDone")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 4D pulsatile flow data")
    parser.add_argument("--geometry", choices=["straight", "stube", "both"], default="both")
    parser.add_argument("--n_timesteps", type=int, default=20)
    parser.add_argument("--T_total", type=float, default=1.0)
    parser.add_argument("--U0", type=float, default=1.0)
    parser.add_argument("--A", type=float, default=0.3)
    parser.add_argument("--f", type=float, default=2.0)
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--noise_sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(**vars(args))
