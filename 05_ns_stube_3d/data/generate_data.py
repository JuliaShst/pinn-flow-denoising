"""Clean and noisy 3D flow data in an S-shaped tube

The centerline is made of five segments:
  1. Straight along +x   (length L1)
  2. 90° bend upward     (radius R_bend, quarter circle in x-y plane)
  3. Straight along +y   (length L_vert)
  4. 90° bend to +x      (radius R_bend, quarter circle in x-y plane)
  5. Straight along +x   (length L2)

The cross-section is a circle of radius R_tube and the velocity is a locally
parabolic Poiseuille profile pointing along the tangent

Writes clean.csv and noisy.csv for run_experiment.py, the same thing as .vtp
for ParaView, aux_coords.csv with the curvilinear (s, r) of every point,
centerline.vtp and params.yaml

    python generate_data.py
    python generate_data.py --n_axial 60 --n_radial 8 --n_angular 12
"""

import os
import sys
import argparse
import numpy as np
import yaml

# the vtk writer is shared, see common/vtkio.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.vtkio import save_vtp

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


class STubeCenterline:
    """S-shaped tube centerline, the whole curve lies in the x-y plane"""

    def __init__(self, L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2, R_tube=0.15):
        self.L1 = L1
        self.L_vert = L_vert
        self.L2 = L2
        self.R_bend = R_bend
        self.R_tube = R_tube

        # arc length where each segment ends
        self.arc_bend = np.pi * R_bend / 2.0  # quarter circle
        self.segment_lengths = [
            L1,               # segment 1
            self.arc_bend,    # bend 1
            L_vert,           # segment 3
            self.arc_bend,    # bend 2
            L2,               # segment 5
        ]
        self.S_total = sum(self.segment_lengths)
        self.segment_ends = np.cumsum(self.segment_lengths)

    def evaluate(self, s):
        """Position C(s), tangent T(s), normal N(s) and binormal B(s)

        s is the arc length, all four come back with shape (3,). The curve
        lies in the x-y plane, so B is (0, 0, 1) everywhere
        """
        s = np.clip(s, 0, self.S_total)
        L1 = self.L1
        R = self.R_bend

        s0, s1, s2, s3, s4 = self.segment_ends

        if s <= s0:
            # segment 1, straight along +x
            C = np.array([s, 0.0, 0.0])
            T = np.array([1.0, 0.0, 0.0])
        elif s <= s1:
            # bend 1, quarter circle from +x to +y
            theta = (s - s0) / R  # 0 → π/2
            C = np.array([L1 + R * np.sin(theta),
                          R * (1.0 - np.cos(theta)),
                          0.0])
            T = np.array([np.cos(theta), np.sin(theta), 0.0])
        elif s <= s2:
            # segment 3, straight along +y
            ds = s - s1
            C = np.array([L1 + R, R + ds, 0.0])
            T = np.array([0.0, 1.0, 0.0])
        elif s <= s3:
            # bend 2, quarter circle from +y to +x
            # centre of curvature sits at (L1 + 2R, R + L_vert, 0)
            # C(theta) = centre + R*(-cos theta, sin theta, 0)
            # dC/dθ = R*(sin θ, cos θ, 0)  →  T = (sin θ, cos θ, 0)
            theta = (s - s2) / R  # 0 → π/2
            C = np.array([L1 + R * (2.0 - np.cos(theta)),
                          R + self.L_vert + R * np.sin(theta),
                          0.0])
            T = np.array([np.sin(theta), np.cos(theta), 0.0])
            # at theta = 0 this gives C = (L1+R, R+L_vert, 0) and T = (0,1,0)
            #         θ=π/2 → C=(L1+2R, R+L_vert+R, 0), T=(1,0,0) ✓
        else:
            # segment 5, straight along +x but higher up
            ds = s - s3
            y_top = R + self.L_vert + R  # = 2*R + L_vert
            C = np.array([L1 + 2 * R + ds, y_top, 0.0])
            T = np.array([1.0, 0.0, 0.0])

        # the curve is flat, so the binormal is always straight up
        B = np.array([0.0, 0.0, 1.0])
        # normal is B x T, right handed
        N = np.cross(B, T)

        return C, T, N, B

    def evaluate_batch(self, s_arr):
        """Same as evaluate but for a whole array of s at once"""
        s_arr = np.asarray(s_arr).ravel()
        C = np.zeros((len(s_arr), 3))
        T = np.zeros((len(s_arr), 3))
        N = np.zeros((len(s_arr), 3))
        B = np.zeros((len(s_arr), 3))
        for i, s in enumerate(s_arr):
            C[i], T[i], N[i], B[i] = self.evaluate(s)
        return C, T, N, B


def sample_stube_grid(centerline, n_axial=60, n_radial=8, n_angular=12):
    """Structured grid inside the tube

    n_axial stations along the tube, n_radial layers from the centre out to
    R_tube and n_angular divisions around. Gives back the xyz points and for
    each of them the arc length s and the distance r from the centerline
    """
    R = centerline.R_tube
    s_stations = np.linspace(0, centerline.S_total, n_axial)
    # includes r = 0 and r = R
    r_stations = np.linspace(0, R, n_radial + 1)  # includes r=0 and r=R
    alpha_stations = np.linspace(0, 2 * np.pi, n_angular, endpoint=False)

    points_list = []
    s_list = []
    r_list = []

    for s in s_stations:
        C, T, N, B = centerline.evaluate(s)
        for r in r_stations:
            if r < 1e-12:
                # on the axis there is only one point, not a whole ring
                points_list.append(C)
                s_list.append(s)
                r_list.append(0.0)
            else:
                for alpha in alpha_stations:
                    pt = C + r * np.cos(alpha) * N + r * np.sin(alpha) * B
                    points_list.append(pt)
                    s_list.append(s)
                    r_list.append(r)

    return (np.array(points_list, dtype=np.float32),
            np.array(s_list, dtype=np.float32),
            np.array(r_list, dtype=np.float32))


def sample_stube_random(centerline, n_points=5000):
    """Random points inside the tube, used for the collocation points"""
    R = centerline.R_tube
    points = []
    s_vals = []
    r_vals = []
    n_collected = 0
    while n_collected < n_points:
        batch = max(n_points - n_collected, 1000)
        s = np.random.uniform(0, centerline.S_total, batch)
        r = R * np.sqrt(np.random.uniform(0, 1, batch))  # uniform in disk
        alpha = np.random.uniform(0, 2 * np.pi, batch)

        C, T, N, B = centerline.evaluate_batch(s)
        pts = C + (r[:, None] * np.cos(alpha[:, None])) * N + \
              (r[:, None] * np.sin(alpha[:, None])) * B
        points.append(pts)
        s_vals.append(s)
        r_vals.append(r)
        n_collected += pts.shape[0]

    points = np.vstack(points)[:n_points].astype(np.float32)
    s_vals = np.concatenate(s_vals)[:n_points]
    r_vals = np.concatenate(r_vals)[:n_points]
    return points, s_vals, r_vals


def poiseuille_stube(points, s_vals, r_vals, centerline, U_max=1.0):
    """Approximate Poiseuille flow in the tube, gives back (N, 4) as u,v,w,p"""
    R = centerline.R_tube
    S = centerline.S_total
    N = points.shape[0]

    _, T, _, _ = centerline.evaluate_batch(s_vals)

    speed = U_max * (1.0 - (r_vals / R) ** 2)
    u = speed * T[:, 0]
    v = speed * T[:, 1]
    w = speed * T[:, 2]
    p = -s_vals / S

    return np.column_stack([u, v, w, p]).astype(np.float32)


def save_csv(path, points, uvwp):
    """Coordinates plus velocity and pressure as csv"""
    header = "x,y,z,u,v,w,p"
    data = np.hstack([points, uvwp])
    np.savetxt(path, data, delimiter=',', header=header, comments='', fmt='%.8e')
    print(f"  CSV saved: {path}  ({points.shape[0]} rows)")


def verify_centerline_consistency(cl, n_test=500, eps=1e-5):
    """Checks that the tangent from evaluate() matches dC/ds"""
    s_test = np.linspace(eps, cl.S_total - eps, n_test)
    max_err = 0.0
    for s in s_test:
        C0, T_analytic, _, _ = cl.evaluate(s)
        C_fwd, _, _, _ = cl.evaluate(s + eps)
        C_bwd, _, _, _ = cl.evaluate(s - eps)
        T_numerical = (C_fwd - C_bwd) / (2 * eps)
        T_numerical /= np.linalg.norm(T_numerical) + 1e-30
        err = float(np.linalg.norm(T_analytic - T_numerical))
        max_err = max(max_err, err)
    return float(max_err)


def run_sanity_checks(points, s_vals, r_vals, uvwp, centerline, label="clean"):
    """Physics checks on the generated data, returns the results as a dict

    Three things get checked. The cosine between the velocity and the
    tangent should be close to 1 in the core, r < 0.5*R, and positive
    everywhere except at the wall where the speed is almost zero. The speed
    at r close to R should be near zero because of no-slip. And the
    divergence should be about zero, which is only a soft check because the
    points do not sit on a regular grid
    """
    from scipy.spatial import cKDTree

    R = centerline.R_tube
    velocity = uvwp[:, :3]
    speed = np.linalg.norm(velocity, axis=1)

    _, T_all, _, _ = centerline.evaluate_batch(s_vals)

    # 1) cosine between the velocity and the tangent
    dot_vT = np.sum(velocity * T_all, axis=1)
    cos_sim = dot_vT / (speed + 1e-30)  # avoid /0 at wall

    # in the core the flow should follow the tangent closely
    core_mask = r_vals < 0.5 * R
    if np.sum(core_mask) > 0:
        mean_cos_core = float(np.mean(cos_sim[core_mask]))
    else:
        mean_cos_core = float('nan')

    # everything except the wall, where the speed is ~0 and the cosine is junk
    active_mask = speed > 0.01 * speed.max()
    mean_cos_active = float(np.mean(cos_sim[active_mask])) if np.sum(active_mask) > 0 else float('nan')

    # 2) no-slip, the speed at the wall has to be about zero
    wall_mask = r_vals > 0.9 * R
    if np.sum(wall_mask) > 0:
        mean_wall_speed = float(np.mean(speed[wall_mask]))
        max_wall_speed = float(np.max(speed[wall_mask]))
    else:
        mean_wall_speed = float('nan')
        max_wall_speed = float('nan')

    # 3) divergence, only approximate
    # the derivatives come from the 6 nearest neighbours of each point
    tree = cKDTree(points)
    n_sample = min(2000, len(points))
    idx_sample = np.random.choice(len(points), n_sample, replace=False)
    div_estimates = []
    for i in idx_sample:
        dists, nbrs = tree.query(points[i], k=7)  # self + 6 neighbours
        if dists[1] < 1e-12:
            continue
        # least squares fit of the gradient
        dp = points[nbrs[1:]] - points[i]  # (6, 3)
        dv = velocity[nbrs[1:]] - velocity[i]  # (6, 3)
        try:
            # solve dp @ grad = dv for each velocity component
            grad_u, _, _, _ = np.linalg.lstsq(dp, dv[:, 0], rcond=None)
            grad_v, _, _, _ = np.linalg.lstsq(dp, dv[:, 1], rcond=None)
            grad_w, _, _, _ = np.linalg.lstsq(dp, dv[:, 2], rcond=None)
            div_val = grad_u[0] + grad_v[1] + grad_w[2]
            div_estimates.append(div_val)
        except np.linalg.LinAlgError:
            continue

    div_estimates = np.array(div_estimates) if div_estimates else np.array([0.0])
    mean_abs_div = float(np.mean(np.abs(div_estimates)))
    rms_div = float(np.sqrt(np.mean(div_estimates ** 2)))

    results = {
        "cosine_sim_core_mean": mean_cos_core,
        "cosine_sim_active_mean": mean_cos_active,
        "wall_speed_mean": mean_wall_speed,
        "wall_speed_max": max_wall_speed,
        "divergence_rms": rms_div,
        "divergence_mean_abs": mean_abs_div,
    }

    print(f"\n  === Sanity checks ({label}) ===")
    pass_cos = mean_cos_core > 0.99
    print(f"  [{'PASS' if pass_cos else 'FAIL'}] Tangent alignment (core):  "
          f"mean cos(v, T) = {mean_cos_core:.6f}  (threshold > 0.99)")
    print(f"        Active-region cos(v, T) = {mean_cos_active:.6f}")

    pass_wall = max_wall_speed < 0.15  # should be very small
    print(f"  [{'PASS' if pass_wall else 'FAIL'}] Wall no-slip:  "
          f"mean |v| at wall = {mean_wall_speed:.6f},  max = {max_wall_speed:.6f}")

    pass_div = rms_div < 5.0  # soft check - finite difference on unstructured grid is noisy
    print(f"  [{'PASS' if pass_div else 'WARN'}] Divergence:  "
          f"RMS(∇·v) ≈ {rms_div:.4f},  mean|∇·v| ≈ {mean_abs_div:.4f}")

    all_pass = pass_cos and pass_wall
    results["all_pass"] = all_pass
    if not all_pass:
        print("  *** WARNING: sanity checks FAILED - data may be physically inconsistent ***")
    else:
        print("  All critical checks passed.")

    return results


def generate(n_axial=60, n_radial=8, n_angular=12,
             L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2, R_tube=0.15,
             U_max=1.0, nu=0.01, noise_sigma=0.1, seed=42):
    """Makes the clean and the noisy data and writes all the files"""

    print("=" * 60)
    print("Generating 3D S-tube flow data")
    print("=" * 60)

    np.random.seed(seed)

    cl = STubeCenterline(L1=L1, L_vert=L_vert, L2=L2,
                         R_bend=R_bend, R_tube=R_tube)
    print(f"S-tube total arc length: {cl.S_total:.4f}")
    print(f"Segments: L1={L1}, bend={cl.arc_bend:.4f}, L_vert={L_vert}, "
          f"bend={cl.arc_bend:.4f}, L2={L2}")
    print(f"Tube radius: {R_tube}")

    # the tangent has to match dC/ds, otherwise the whole reference is wrong
    max_tangent_err = verify_centerline_consistency(cl)
    print(f"Centerline tangent consistency: max error = {max_tangent_err:.2e} "
          f"({'PASS' if max_tangent_err < 1e-3 else 'FAIL'})")

    points, s_vals, r_vals = sample_stube_grid(
        cl, n_axial=n_axial, n_radial=n_radial, n_angular=n_angular)
    N = points.shape[0]
    print(f"Grid: {n_axial} axial × {n_radial+1} radial × {n_angular} angular")
    print(f"Total points: {N}")

    bbmin = points.min(axis=0)
    bbmax = points.max(axis=0)
    print(f"Bounding box: [{bbmin[0]:.3f},{bbmax[0]:.3f}] × "
          f"[{bbmin[1]:.3f},{bbmax[1]:.3f}] × [{bbmin[2]:.3f},{bbmax[2]:.3f}]")

    U_clean = poiseuille_stube(points, s_vals, r_vals, cl, U_max=U_max)

    sanity = run_sanity_checks(points, s_vals, r_vals, U_clean, cl, label="clean")

    # tangents go into the vtp as well, they are handy in paraview
    _, T_all, _, _ = cl.evaluate_batch(s_vals)

    # only the velocity gets noise, pressure stays clean
    noise_uvw = noise_sigma * np.random.randn(N, 3).astype(np.float32)
    U_noisy = U_clean.copy()
    U_noisy[:, :3] += noise_uvw

    noise_rmse = float(np.sqrt(np.mean(noise_uvw ** 2)))
    print(f"\nNoise sigma: {noise_sigma}, actual RMSE: {noise_rmse:.6f}")

    print("\nSaving CSV files...")
    save_csv(os.path.join(OUTPUT_DIR, "clean.csv"), points, U_clean)
    save_csv(os.path.join(OUTPUT_DIR, "noisy.csv"), points, U_noisy)

    # the curvilinear (s, r) of every point, replot_09 needs it
    aux = np.column_stack([s_vals, r_vals])
    np.savetxt(os.path.join(OUTPUT_DIR, "aux_coords.csv"), aux,
               delimiter=',', header="s,r", comments='', fmt='%.8e')
    print(f"  Aux saved: aux_coords.csv ({N} rows)")

    print("\nSaving VTP files for ParaView...")
    speed_clean = np.sqrt(np.sum(U_clean[:, :3] ** 2, axis=1))
    speed_noisy = np.sqrt(np.sum(U_noisy[:, :3] ** 2, axis=1))
    # cosine with the tangent, so it can be checked by eye in paraview
    cos_sim = np.sum(U_clean[:, :3] * T_all, axis=1) / (speed_clean + 1e-30)

    save_vtp(os.path.join(OUTPUT_DIR, "clean.vtp"), points, {
        "velocity": U_clean[:, :3],
        "u": U_clean[:, 0],
        "v": U_clean[:, 1],
        "w": U_clean[:, 2],
        "pressure": U_clean[:, 3],
        "velocity_magnitude": speed_clean,
        "tangent": T_all.astype(np.float32),
        "cos_similarity": cos_sim.astype(np.float32),
        "arc_length": s_vals,
        "radial_distance": r_vals,
    })
    save_vtp(os.path.join(OUTPUT_DIR, "noisy.vtp"), points, {
        "velocity": U_noisy[:, :3],
        "u": U_noisy[:, 0],
        "v": U_noisy[:, 1],
        "w": U_noisy[:, 2],
        "pressure": U_noisy[:, 3],
        "velocity_magnitude": speed_noisy,
        "tangent": T_all.astype(np.float32),
        "arc_length": s_vals,
        "radial_distance": r_vals,
    })

    n_cl = 200
    s_cl = np.linspace(0, cl.S_total, n_cl)
    C_cl, _, _, _ = cl.evaluate_batch(s_cl)
    save_vtp(os.path.join(OUTPUT_DIR, "centerline.vtp"), C_cl.astype(np.float32), {
        "arc_length": s_cl.astype(np.float32),
    })

    params = {
        "experiment": "05_ns_stube_3d",
        "ground_truth": "Local Poiseuille (approximate, ignores Dean vortices)",
        "formula": "v(s,r) = U_max*(1-(r/R)^2)*T(s), p = -s/S_total",
        "geometry": {
            "type": "S-tube",
            "L1": L1,
            "L_vert": L_vert,
            "L2": L2,
            "R_bend": R_bend,
            "R_tube": R_tube,
            "S_total": round(cl.S_total, 6),
        },
        "grid": {
            "n_axial": n_axial,
            "n_radial": n_radial,
            "n_angular": n_angular,
            "n_total": N,
        },
        "bounding_box": {
            "x": [round(float(bbmin[0]), 4), round(float(bbmax[0]), 4)],
            "y": [round(float(bbmin[1]), 4), round(float(bbmax[1]), 4)],
            "z": [round(float(bbmin[2]), 4), round(float(bbmax[2]), 4)],
        },
        "physics": {"U_max": U_max, "nu": nu, "rho": 1.0},
        "noise": {
            "sigma": noise_sigma,
            "applied_to": "u, v, w (NOT pressure)",
            "actual_rmse": round(noise_rmse, 6),
        },
        "sanity_checks": {
            "centerline_tangent_error": round(max_tangent_err, 8),
            "cosine_similarity_core": round(sanity["cosine_sim_core_mean"], 6),
            "cosine_similarity_active": round(sanity["cosine_sim_active_mean"], 6),
            "wall_speed_mean": round(sanity["wall_speed_mean"], 6),
            "wall_speed_max": round(sanity["wall_speed_max"], 6),
            "divergence_rms": round(sanity["divergence_rms"], 6),
            "all_pass": sanity["all_pass"],
        },
        "seed": seed,
        "files": {
            "clean_csv": "clean.csv",
            "noisy_csv": "noisy.csv",
            "clean_vtp": "clean.vtp (includes tangent & cos_similarity fields)",
            "noisy_vtp": "noisy.vtp",
            "centerline_vtp": "centerline.vtp",
            "aux_coords": "aux_coords.csv",
        },
    }
    params_path = os.path.join(OUTPUT_DIR, "params.yaml")
    with open(params_path, 'w') as f:
        yaml.dump(params, f, default_flow_style=False, sort_keys=False)
    print(f"\n  Params saved: {params_path}")

    print(f"\n  Open in ParaView:")
    print(f"    clean.vtp - color by 'velocity_magnitude' or 'cos_similarity'")
    print(f"    noisy.vtp - same fields, with noise")
    print(f"    centerline.vtp - tube centerline")
    print(f"    Use Glyph filter → Arrow on 'velocity' to see flow direction")
    print(f"    Use Glyph filter → Arrow on 'tangent' to see tube tangent")
    print(f"    Streamlines: Filters → Stream Tracer → select 'velocity'")
    print(f"    Verify: streamlines must follow the tube path")
    print("\nDone")

    return points, U_clean, U_noisy, s_vals, r_vals, cl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 3D S-tube flow data")
    parser.add_argument("--n_axial", type=int, default=60)
    parser.add_argument("--n_radial", type=int, default=8)
    parser.add_argument("--n_angular", type=int, default=12)
    parser.add_argument("--L1", type=float, default=0.4)
    parser.add_argument("--L_vert", type=float, default=0.3)
    parser.add_argument("--L2", type=float, default=0.4)
    parser.add_argument("--R_bend", type=float, default=0.2)
    parser.add_argument("--R_tube", type=float, default=0.15)
    parser.add_argument("--U_max", type=float, default=1.0)
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--noise_sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(**vars(args))
