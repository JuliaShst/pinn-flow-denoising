import json
import os

import numpy as np


def residual_norms(residuals):
    """L2 and max norm for each residual"""
    out = {}
    for name, values in residuals.items():
        v = np.asarray(values)
        out[f"residual_{name}_l2"] = float(np.sqrt(np.mean(v ** 2)))
        out[f"residual_{name}_max"] = float(np.max(np.abs(v)))
    return out


def denoising_metrics(U_pred, U_clean, U_noisy, residuals=None,
                      component_names=None):
    """Errors of the reconstruction against the clean reference

    If component_names is given (e.g. ["u", "v", "p"]) it also adds the
    per-component numbers
    """
    error = U_pred - U_clean
    mse = float(np.mean(error ** 2))
    rmse = float(np.sqrt(mse))
    rel_l2 = float(np.sqrt(np.sum(error ** 2)) / np.sqrt(np.sum(U_clean ** 2)))
    max_err = float(np.max(np.abs(error)))

    noisy_rmse = float(np.sqrt(np.mean((U_noisy - U_clean) ** 2)))
    improvement = noisy_rmse / rmse if rmse > 1e-12 else float("inf")
    reduction_pct = (1.0 - rmse / noisy_rmse) * 100.0 if noisy_rmse > 1e-12 else 0.0

    metrics = {
        "mse": mse,
        "rmse": rmse,
        "relative_l2": rel_l2,
        "max_error": max_err,
        "noisy_rmse": noisy_rmse,
        "improvement_factor": improvement,
        "noise_reduction_pct": reduction_pct,
    }

    if component_names:
        for i, comp in enumerate(component_names):
            err_i = U_pred[:, i] - U_clean[:, i]
            denom = np.sqrt(np.sum(U_clean[:, i] ** 2))
            metrics[f"rmse_{comp}"] = float(np.sqrt(np.mean(err_i ** 2)))
            if denom > 1e-12:
                metrics[f"rel_l2_{comp}"] = float(np.sqrt(np.sum(err_i ** 2)) / denom)

    if residuals is not None:
        metrics.update(residual_norms(residuals))

    return metrics


def save_metrics_json(path, payload):
    """Save metrics as json"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved: {path}")
