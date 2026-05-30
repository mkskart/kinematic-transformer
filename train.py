"""Train the kinematic transformer on synthetic telemetry.

Usage:
    python train.py --epochs 40 --batch_size 64
"""

import argparse
import os

import matplotlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

matplotlib.use("Agg")  # headless backend for saving figures
import matplotlib.pyplot as plt  # noqa: E402

from data.dataset import load_or_generate, make_pairs, train_val_split  # noqa: E402
from model.transformer import KinematicTransformer  # noqa: E402

CKPT_DIR = "checkpoints"
PLOTS_DIR = "plots"


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            total += loss_fn(pred, yb).item() * xb.size(0)
            count += xb.size(0)
    return total / max(count, 1)


def main():
    parser = argparse.ArgumentParser(description="Train the kinematic transformer.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--pred_horizon", type=int, default=8)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--noise_std", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Data
    data = load_or_generate(
        samples=args.samples, seq_len=args.seq_len, noise_std=args.noise_std, seed=args.seed
    )
    inputs, targets = make_pairs(data, args.pred_horizon)
    xtr, ytr, xval, yval = train_val_split(inputs, targets, val_frac=0.2, seed=args.seed)
    train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(xval, yval), batch_size=args.batch_size)
    print(f"Train samples: {xtr.shape[0]} | Val samples: {xval.shape[0]} | Device: {device}")

    # Model
    model = KinematicTransformer(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        pred_horizon=args.pred_horizon,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Transformer parameters: {n_params:,}")

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_hist, val_hist = [], []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, count = 0.0, 0
        for xb, yb in tqdm(train_loader, desc=f"epoch {epoch:02d}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
            count += xb.size(0)

        train_loss = running / max(count, 1)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        train_hist.append(train_loss)
        val_hist.append(val_loss)
        print(f"epoch {epoch:02d} | train MSE {train_loss:.6f} | val MSE {val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "val_mse": val_loss,
                    "epoch": epoch,
                },
                os.path.join(CKPT_DIR, "best.pt"),
            )

    print(f"Best val MSE: {best_val:.6f} (checkpoint saved to {CKPT_DIR}/best.pt)")

    # Loss curve
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, args.epochs + 1), train_hist, label="train MSE")
    plt.plot(range(1, args.epochs + 1), val_hist, label="val MSE")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.title("Kinematic Transformer — training loss")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "loss_curve.png")
    plt.savefig(out, dpi=120)
    print(f"Saved loss curve -> {out}")


if __name__ == "__main__":
    main()
