import os

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    _WANDB_AVAILABLE = False


def setup_wandb(project, config, run_name=None):
    if not _WANDB_AVAILABLE:
        return
    mode = os.environ.get("WANDB_MODE", "online")
    try:
        wandb.init(project=project, config=config, mode=mode, name=run_name)
    except Exception as exc:
        print(f"wandb disabled ({type(exc).__name__}: {exc})")


def make_wandb_callback(mode_label):
    """Callback for every epoch, logs the loss parts"""
    def callback(epoch, parts):
        if _WANDB_AVAILABLE and wandb.run is not None:
            wandb.log({f"{mode_label}/{k}": float(v.numpy()) for k, v in parts.items()})
    return callback


def wandb_summary(values):
    if _WANDB_AVAILABLE and wandb.run is not None:
        for k, v in values.items():
            wandb.summary[k] = v


def wandb_finish():
    if _WANDB_AVAILABLE and wandb.run is not None:
        wandb.finish()
