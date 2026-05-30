"""Benchmark the transformer against an LSTM baseline of equal width.

Trains both models on the same synthetic data and reports:
  - validation MSE
  - mean inference latency (ms) over 100 single-sequence forward passes

Results are printed as a table and saved to plots/benchmark.png.

Usage:
    python benchmark.py --epochs 30
"""

import argparse
import os
import time

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data.dataset import load_or_generate, make_pairs, train_val_split  # noqa: E402
from model.transformer import KinematicTransformer, LSTMBaseline  # noqa: E402

PLOTS_DIR = "plots"


def train_model(model, train_loader, val_loader, epochs, lr, device):
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    # final val MSE
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            total += loss_fn(model(xb), yb).item() * xb.size(0)
            count += xb.size(0)
    return total / max(count, 1)


def measure_latency(model, sample, device, runs=100, warmup=10):
    model.eval()
    sample = sample.to(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)  # ms
    return float(np.mean(times)), float(np.std(times))


def main():
    parser = argparse.ArgumentParser(description="Transformer vs LSTM benchmark.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--pred_horizon", type=int, default=8)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--noise_std", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_or_generate(
        samples=args.samples, seq_len=args.seq_len, noise_std=args.noise_std, seed=args.seed
    )
    inputs, targets = make_pairs(data, args.pred_horizon)
    xtr, ytr, xval, yval = train_val_split(inputs, targets, val_frac=0.2, seed=args.seed)
    train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(xval, yval), batch_size=args.batch_size)
    sample = xval[:1]  # single sequence for latency

    results = {}
    for name, ctor in [
        ("Transformer", lambda: KinematicTransformer(d_model=args.d_model, nhead=4,
                                                      num_layers=2, pred_horizon=args.pred_horizon)),
        ("LSTM", lambda: LSTMBaseline(d_model=args.d_model, num_layers=2,
                                      pred_horizon=args.pred_horizon)),
    ]:
        torch.manual_seed(args.seed)
        model = ctor().to(device)
        n_params = sum(p.numel() for p in model.parameters())
        val_mse = train_model(model, train_loader, val_loader, args.epochs, args.lr, device)
        lat_mean, lat_std = measure_latency(model, sample, device, runs=args.runs)
        results[name] = {
            "params": n_params,
            "val_mse": val_mse,
            "lat_mean": lat_mean,
            "lat_std": lat_std,
        }

    # Pretty table
    print(f"\nBenchmark ({args.runs} latency runs, device={device})")
    print("-" * 62)
    print(f"{'Model':<14}{'Params':>10}{'Val MSE':>14}{'Latency (ms)':>20}")
    print("-" * 62)
    for name, r in results.items():
        print(f"{name:<14}{r['params']:>10,}{r['val_mse']:>14.6f}"
              f"{r['lat_mean']:>14.3f} ± {r['lat_std']:.3f}")
    print("-" * 62)

    # Bar chart: val MSE and latency side by side
    names = list(results.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.bar(names, [results[n]["val_mse"] for n in names], color=["tab:red", "tab:blue"])
    ax1.set_title("Validation MSE (lower is better)")
    ax1.set_ylabel("MSE")
    ax1.grid(True, axis="y", alpha=0.3)
    ax2.bar(
        names,
        [results[n]["lat_mean"] for n in names],
        yerr=[results[n]["lat_std"] for n in names],
        capsize=5,
        color=["tab:red", "tab:blue"],
    )
    ax2.set_title(f"Inference latency (mean of {args.runs} runs)")
    ax2.set_ylabel("ms")
    ax2.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Transformer vs LSTM baseline")
    fig.tight_layout()

    os.makedirs(PLOTS_DIR, exist_ok=True)
    out = os.path.join(PLOTS_DIR, "benchmark.png")
    fig.savefig(out, dpi=120)
    print(f"Saved benchmark plot -> {out}")


if __name__ == "__main__":
    main()
