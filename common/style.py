import matplotlib.pyplot as plt


def apply_style():
    """Seaborn paper style, the name changed between matplotlib versions"""
    for name in ("seaborn-v0_8-paper", "seaborn-paper"):
        try:
            plt.style.use(name)
            break
        except OSError:
            continue

    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.framealpha": 0.9,
        "image.cmap": "viridis",
    })
