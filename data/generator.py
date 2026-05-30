"""Synthetic multi-joint kinematic data generator.

Mimics glove telemetry: four independent "joints", each modelled as a
sine wave at a distinct frequency with additive Gaussian noise. The output
is a tensor-friendly array of shape (num_samples, sequence_length, 4).

This is a public analog of proprietary lab telemetry; no real data is used.
"""

import argparse

import numpy as np

# Per-joint base frequencies (Hz, in normalized time units) and phase offsets.
# Chosen to be mutually incommensurate so the joints do not trivially align.
JOINT_FREQS = np.array([0.50, 0.85, 1.30, 2.10])
JOINT_PHASES = np.array([0.0, 0.7, 1.6, 2.4])
JOINT_AMPS = np.array([1.0, 0.8, 0.6, 0.5])


def generate(num_samples, seq_len, noise_std=0.05, seed=0):
    """Generate synthetic kinematic telemetry.

    Args:
        num_samples: number of independent sequences.
        seq_len: time steps per sequence.
        noise_std: standard deviation of additive Gaussian noise.
        seed: RNG seed for reproducibility.

    Returns:
        np.ndarray of shape (num_samples, seq_len, 4), dtype float32.
    """
    rng = np.random.default_rng(seed)

    # A continuous time axis per sample, with a random start offset so each
    # sequence observes a different window of the underlying signal.
    t = np.linspace(0.0, 4.0 * np.pi, seq_len)  # (seq_len,)
    starts = rng.uniform(0.0, 2.0 * np.pi, size=(num_samples, 1))  # (N, 1)
    time = starts + t[None, :]  # (N, seq_len)

    # Broadcast joints over the last axis: (N, seq_len, 4)
    signal = (
        JOINT_AMPS[None, None, :]
        * np.sin(JOINT_FREQS[None, None, :] * time[..., None] + JOINT_PHASES[None, None, :])
    )
    noise = rng.normal(0.0, noise_std, size=signal.shape)
    data = (signal + noise).astype(np.float32)
    return data


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic kinematic telemetry.")
    parser.add_argument("--samples", type=int, default=2000, help="number of sequences")
    parser.add_argument("--seq_len", type=int, default=64, help="time steps per sequence")
    parser.add_argument("--noise_std", type=float, default=0.05, help="Gaussian noise std")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument("--out", type=str, default="data/telemetry.npy", help="output .npy path")
    args = parser.parse_args()

    data = generate(args.samples, args.seq_len, args.noise_std, args.seed)
    np.save(args.out, data)
    print(f"Saved {data.shape} -> {args.out} (noise_std={args.noise_std}, seed={args.seed})")


if __name__ == "__main__":
    main()
