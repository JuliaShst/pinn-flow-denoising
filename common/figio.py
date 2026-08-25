import os

import matplotlib.pyplot as plt


def save_figure(fig, stem, outdir, dpi=300):
    """Saves as <outdir>/<stem>.png, closes the figure and returns the path"""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{stem}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path
