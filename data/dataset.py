"""Dataset utilities shared by train / inference / benchmark.

Each raw sequence of shape (seq_len, 4) is split into an input window
(the first seq_len - pred_horizon steps) and a target (the final
pred_horizon steps). This frames the task as next-N-step forecasting.
"""

import os

import numpy as np
import torch

from .generator import generate

DEFAULT_NPY = os.path.join(os.path.dirname(__file__), "telemetry.npy")


def load_or_generate(path=DEFAULT_NPY, samples=2000, seq_len=64, noise_std=0.05, seed=0):
    """Load cached telemetry if present, otherwise generate and cache it."""
    if path and os.path.exists(path):
        data = np.load(path)
    else:
        data = generate(samples, seq_len, noise_std, seed)
        if path:
            np.save(path, data)
    return data.astype(np.float32)


def make_pairs(data, pred_horizon):
    """Split (N, T, 4) into input (N, T-H, 4) and target (N, H, 4) tensors."""
    data = torch.from_numpy(np.asarray(data, dtype=np.float32))
    inputs = data[:, :-pred_horizon, :]
    targets = data[:, -pred_horizon:, :]
    return inputs, targets


def train_val_split(inputs, targets, val_frac=0.2, seed=0):
    """Deterministic 80/20 split."""
    n = inputs.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = int(round(n * val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return (
        inputs[train_idx],
        targets[train_idx],
        inputs[val_idx],
        targets[val_idx],
    )
