"""How well the network resolves the time axis, experiment 06

Checks whether the trained network really follows the pulse
u(t) = U0 + A*sin(2*pi*f*t). It takes one point on the axis, evaluates the
network there on a dense set of times and compares against the exact
waveform

This is where the damped amplitude shows up. Without an input encoding the
network gets the phase right but flattens the pulse, which is the whole
reason the RFF sweep in the thesis exists

Writes a waveform figure and an FFT comparison, and prints the amplitude
ratio, the dominant frequency and the RMSE in time

    python diagnose_temporal.py \
        --geometry stube \
        --checkpoint results/stube/checkpoint

    python diagnose_temporal.py \
        --geometry straight \
        --checkpoint results/straight/checkpoint \
        --n-times 200
"""

import sys
import os
import argparse
import importlib.util

import numpy as np
import matplotlib.pyplot as plt

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(EXPERIMENT_DIR))
sys.path.insert(0, os.path.join(EXPERIMENT_DIR, "data"))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from pinn import PINN
from pinn.core.config import PINNConfig, TrainingConfig, SamplingConfig, ModelConfig, LossConfig

FIGURES_DIR = os.path.join(EXPERIMENT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# the problem classes come from run_experiment.py, no point in having the
# physics written down twice
def _import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_run = _import_module("run_experiment", os.path.join(EXPERIMENT_DIR, "run_experiment.py"))
StraightDuctUnsteady = _run.StraightDuctUnsteady
StubeUnsteady        = _run.StubeUnsteady
pulsatile_amplitude  = _run.pulsatile_amplitude

_stube_data_dir = os.path.join(
    os.path.dirname(EXPERIMENT_DIR), "05_ns_stube_3d", "data")
_gen = _import_module("generate_data_09",
                      os.path.join(_stube_data_dir, "generate_data.py"))
STubeCenterline = _gen.STubeCenterline

try:
    plt.style.use('seaborn-v0_8-paper')
except OSError:
    try:
        plt.style.use('seaborn-paper')
    except OSError:
        pass

# these have to match what the training used
STRAIGHT_DEFAULTS = dict(L=1.0, H=0.5, W=0.5, T_total=1.0,
                         U0=1.0, A=0.3, f=2.0, nu=0.01,
                         noise_sigma=0.1, seed=42)
STUBE_CL_PARAMS   = dict(L1=0.4, L_vert=0.3, L2=0.4, R_bend=0.2, R_tube=0.15)
STUBE_DEFAULTS    = dict(T_total=1.0, U0=1.0, A=0.3, f=2.0, nu=0.01,
                         noise_sigma=0.1, seed=42)
ARCH              = dict(hidden_layers=(80, 80, 80, 80, 80), activation='tanh',
                         fourier_feature_sigmas=(1.0,),
                         fourier_feature_dim=64)


def save_figure(fig, stem, dpi=300):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.png"), dpi=dpi, bbox_inches='tight')
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.pdf"), bbox_inches='tight')
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Temporal fidelity diagnostic for experiment 06")
    parser.add_argument("--geometry", required=True, choices=["straight", "stube"])
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the checkpoint, without the .weights.h5 suffix")
    parser.add_argument("--n-times", type=int, default=200,
                        help="Number of dense time samples (default: 200)")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    return parser.parse_args()


def build_probe_points_straight(n_times, T_total, L, H, W):
    """One probe in the middle of the duct, over a dense set of times"""
    times = np.linspace(0, T_total, n_times, dtype=np.float32)
    cx, cy, cz = L / 2.0, H / 2.0, W / 2.0
    pts = np.column_stack([
        times,
        np.full(n_times, cx, dtype=np.float32),
        np.full(n_times, cy, dtype=np.float32),
        np.full(n_times, cz, dtype=np.float32),
    ])
    return pts, times


def build_probe_points_stube(n_times, T_total, cl):
    """The same for the S-tube, halfway along the arc"""
    times = np.linspace(0, T_total, n_times, dtype=np.float32)
    s_mid = cl.S_total / 2.0
    C, _, _, _ = cl.evaluate(s_mid)
    pts = np.column_stack([
        times,
        np.full(n_times, C[0], dtype=np.float32),
        np.full(n_times, C[1], dtype=np.float32),
        np.full(n_times, C[2], dtype=np.float32),
    ])
    return pts, times


def analytical_u_centerline(times, geom, params):
    """The exact velocity on the axis, this is what we compare against"""
    amp = pulsatile_amplitude(times, U0=params['U0'], A=params['A'], f=params['f'])
    if geom == "straight":
        # in the middle of the duct the poiseuille factor comes out as 1
        u_center = amp * 1.0
    else:
        # on the axis of the tube r = 0, so the factor is 1 again
        u_center = amp * 1.0
    return u_center


def build_pinn(problem):
    config = PINNConfig(
        model=ModelConfig(**ARCH),
        training=TrainingConfig(adam_epochs=1, use_lbfgs=False),
        sampling=SamplingConfig(n_interior=50, n_boundary=10,
                                n_initial=10, n_test=10),
        loss=LossConfig(w_pde=1.0, w_bc=1.0, w_data=0.0),
    )
    pinn = PINN(problem, config)
    import tensorflow as tf
    dummy = tf.zeros((1, 4), dtype=tf.float32)
    _ = pinn.model(dummy)
    return pinn


def plot_waveform(times, u_analytical, u_predicted, geom):
    """Predicted u(t) on the axis against the exact one"""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, u_analytical, 'b-', linewidth=2, label='Analytical')
    ax.plot(times, u_predicted, 'r--', linewidth=2, label='PINN Prediction')
    ax.set_xlabel('Time $t$', fontsize=13)
    ax.set_ylabel('Axial velocity $u$ at centerline', fontsize=13)
    ax.set_title(f'Temporal Waveform - {geom}', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    save_figure(fig, f"temporal_waveform_{geom}")
    print(f"Saved: figures/temporal_waveform_{geom}.png/pdf")


def plot_fft(times, u_analytical, u_predicted, geom):
    """The same two signals in frequency, so the damping is visible"""
    dt = times[1] - times[0]
    n = len(times)
    freqs = np.fft.rfftfreq(n, d=dt)

    fft_analytical = np.abs(np.fft.rfft(u_analytical - np.mean(u_analytical)))
    fft_predicted  = np.abs(np.fft.rfft(u_predicted  - np.mean(u_predicted)))

    fft_analytical /= (n / 2)
    fft_predicted  /= (n / 2)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stem(freqs, fft_analytical, linefmt='b-', markerfmt='bo', basefmt='b-',
            label='Analytical')
    ax.stem(freqs, fft_predicted, linefmt='r--', markerfmt='rs', basefmt='r-',
            label='PINN Prediction')
    ax.set_xlabel('Frequency (Hz)', fontsize=13)
    ax.set_ylabel('Amplitude', fontsize=13)
    ax.set_title(f'FFT Comparison - {geom}', fontsize=14)
    ax.legend(fontsize=12)
    ax.set_xlim(-0.5, 10)
    ax.grid(True, alpha=0.3)
    save_figure(fig, f"temporal_fft_{geom}")
    print(f"Saved: figures/temporal_fft_{geom}.png/pdf")

    return freqs, fft_analytical, fft_predicted


def compute_metrics(times, u_analytical, u_predicted, f_true=2.0):
    """Amplitude ratio, dominant frequency and RMSE in time"""
    rmse = np.sqrt(np.mean((u_predicted - u_analytical) ** 2))

    # amplitude is half of peak to peak
    amp_analytical = (np.max(u_analytical) - np.min(u_analytical)) / 2.0
    amp_predicted  = (np.max(u_predicted) - np.min(u_predicted)) / 2.0
    amp_ratio = amp_predicted / amp_analytical if amp_analytical > 1e-8 else 0.0

    dt = times[1] - times[0]
    n = len(times)
    freqs = np.fft.rfftfreq(n, d=dt)
    fft_pred = np.abs(np.fft.rfft(u_predicted - np.mean(u_predicted)))
    # index 0 is the mean, skip it
    peak_idx = np.argmax(fft_pred[1:]) + 1
    f_dominant = freqs[peak_idx]

    rel_l2 = np.sqrt(np.sum((u_predicted - u_analytical) ** 2) /
                     np.sum(u_analytical ** 2))

    return {
        'temporal_rmse': rmse,
        'amplitude_analytical': amp_analytical,
        'amplitude_predicted': amp_predicted,
        'amplitude_ratio': amp_ratio,
        'f_dominant_predicted': f_dominant,
        'f_true': f_true,
        'frequency_match': abs(f_dominant - f_true) < 0.5,
        'relative_l2': rel_l2,
    }


def main():
    args = parse_args()
    geom = args.geometry
    n_times = args.n_times

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    # keras 3 saves the weights as <path>.weights.h5
    ckpt_file = args.checkpoint
    if not ckpt_file.endswith(".weights.h5"):
        ckpt_file += ".weights.h5"
    if not os.path.exists(ckpt_file):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    if geom == "straight":
        problem = StraightDuctUnsteady(**STRAIGHT_DEFAULTS, data_dir=None)
        probe_pts, times = build_probe_points_straight(
            n_times, STRAIGHT_DEFAULTS['T_total'],
            STRAIGHT_DEFAULTS['L'], STRAIGHT_DEFAULTS['H'], STRAIGHT_DEFAULTS['W'])
        params = STRAIGHT_DEFAULTS
    else:
        cl = STubeCenterline(**STUBE_CL_PARAMS)
        problem = StubeUnsteady(centerline=cl, **STUBE_DEFAULTS, data_dir=None)
        probe_pts, times = build_probe_points_stube(
            n_times, STUBE_DEFAULTS['T_total'], cl)
        params = STUBE_DEFAULTS

    u_analytical = analytical_u_centerline(times, geom, params)

    print(f"Building PINN ({geom}) ...")
    pinn = build_pinn(problem)
    print(f"Loading checkpoint: {args.checkpoint}")
    pinn.load_model(args.checkpoint)
    print("Checkpoint loaded.\n")

    print(f"Predicting at {n_times} time points (centerline probe) ...")
    predictions = pinn.predict(probe_pts, normalize=True)
    u_predicted = predictions[:, 0]  # axial velocity

    metrics = compute_metrics(times, u_analytical, u_predicted, f_true=params['f'])

    print("\n" + "=" * 60)
    print("TEMPORAL FIDELITY DIAGNOSTICS")
    print("=" * 60)
    print(f"  Geometry:              {geom}")
    print(f"  Probe points:          {n_times}")
    print(f"  Temporal RMSE:         {metrics['temporal_rmse']:.4f}")
    print(f"  Relative L2 error:     {metrics['relative_l2']:.4f}")
    print(f"  Amplitude (analytical):{metrics['amplitude_analytical']:.4f}")
    print(f"  Amplitude (predicted): {metrics['amplitude_predicted']:.4f}")
    print(f"  Amplitude ratio:       {metrics['amplitude_ratio']:.2%}")
    print(f"  Dominant freq (pred):  {metrics['f_dominant_predicted']:.2f} Hz")
    print(f"  True frequency:        {metrics['f_true']:.2f} Hz")
    print(f"  Frequency match:       {'YES' if metrics['frequency_match'] else 'NO'}")
    print("=" * 60)

    if metrics['amplitude_ratio'] < 0.5:
        print("\nWARNING: Predicted amplitude is less than 50% of analytical.")
        print("The model is likely suffering from spectral bias.")
    if not metrics['frequency_match']:
        print("\nWARNING: Dominant predicted frequency does not match true frequency.")
        print("The model failed to capture the oscillatory dynamics.")

    plot_waveform(times, u_analytical, u_predicted, geom)
    plot_fft(times, u_analytical, u_predicted, geom)

    print(f"\nDone. Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
