"""Run the trained transformer on a sample sequence and plot the result.

Loads checkpoints/best.pt, predicts the next pred_horizon steps for a
held-out sample, and plots ground truth vs prediction for all 4 joints.

Usage:
    python inference.py --sample_idx 0
"""

import argparse
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data.dataset import load_or_generate, make_pairs  # noqa: E402
from model.transformer import KinematicTransformer  # noqa: E402

CKPT_PATH = "checkpoints/best.pt"
PLOTS_DIR = "plots"
JOINT_NAMES = ["joint 0", "joint 1", "joint 2", "joint 3"]


def main():
    parser = argparse.ArgumentParser(description="Transformer inference demo.")
    parser.add_argument("--ckpt", type=str, default=CKPT_PATH)
    parser.add_argument("--sample_idx", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    pred_horizon = cfg["pred_horizon"]

    model = KinematicTransformer(
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        pred_horizon=pred_horizon,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded {args.ckpt} (epoch {ckpt['epoch']}, val MSE {ckpt['val_mse']:.6f})")

    # Use the same data pipeline; pick one sample.
    data = load_or_generate(
        samples=cfg["samples"], seq_len=cfg["seq_len"], noise_std=cfg["noise_std"], seed=cfg["seed"]
    )
    inputs, targets = make_pairs(data, pred_horizon)
    idx = args.sample_idx
    x = inputs[idx : idx + 1].to(device)         # (1, T-H, 4)
    y_true = targets[idx].cpu().numpy()          # (H, 4)

    with torch.no_grad():
        y_pred = model(x)[0].cpu().numpy()       # (H, 4)

    context = inputs[idx].cpu().numpy()          # (T-H, 4)
    ctx_len = context.shape[0]
    future_t = np.arange(ctx_len, ctx_len + pred_horizon)
    ctx_t = np.arange(ctx_len)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(ctx_t, context[:, j], color="tab:gray", label="context")
        ax.plot(future_t, y_true[:, j], color="tab:blue", marker="o", ms=3, label="ground truth")
        ax.plot(future_t, y_pred[:, j], color="tab:red", marker="x", ms=4, label="predicted")
        ax.axvline(ctx_len - 0.5, color="black", ls=":", alpha=0.5)
        ax.set_title(JOINT_NAMES[j])
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(fontsize=8)
    fig.suptitle(f"Next-{pred_horizon}-step prediction (sample {idx})")
    fig.supxlabel("time step")
    fig.supylabel("angle (norm.)")
    fig.tight_layout()

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out = os.path.join(PLOTS_DIR, "inference_demo.png")
    fig.savefig(out, dpi=120)

    mse = float(np.mean((y_true - y_pred) ** 2))
    print(f"Sample {idx} prediction MSE: {mse:.6f}")
    print(f"Saved inference demo -> {out}")


if __name__ == "__main__":
    main()
