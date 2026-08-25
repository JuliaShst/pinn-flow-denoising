import json
import os
import platform
import sys
from datetime import datetime


def save_config_snapshot(path, problem_info, pinn_config, elapsed_sec=None,
                         extra=None):
    """Problem parameters + whole PINN config + versions into one json"""
    snapshot = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "problem": problem_info,
        "pinn_config": pinn_config.to_dict(),
    }
    if elapsed_sec is not None:
        snapshot["elapsed_sec"] = round(elapsed_sec, 1)
    if extra:
        snapshot.update(extra)

    # tf is not needed for anything else here, so only try
    try:
        import tensorflow as tf
        snapshot["tensorflow"] = tf.__version__
    except ImportError:
        pass

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    print(f"Saved: {path}")
