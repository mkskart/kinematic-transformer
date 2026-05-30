# kinematic-transformer

A compact PyTorch **transformer encoder** for forecasting multi-joint
kinematic telemetry. Given a short window of joint angles, it predicts the
next *N* time steps for all joints at once.

## Motivation

This is a **public analog** of sequence-modeling work on bionic-hand
kinematics at UT Austin's Human-Centered Robotics Lab (HCRL). The same
modeling approach — treating multi-joint motion as a sequence and learning
to predict its short-term future — is applied here to **synthetic** joint
telemetry that imitates the structure of glove sensor streams (multiple
periodic degrees of freedom plus noise).

> **No proprietary lab data is used.** Everything in this repo runs on
> synthetic signals produced by `data/generator.py`. It exists to
> demonstrate the architecture and training pipeline in the open.

## Architecture

```
        input window:  (B, T, 4)   four joints over T time steps
              │
              ▼
     ┌──────────────────────┐
     │ Linear input proj    │   4 ─► d_model (=64)
     └──────────────────────┘
              │
              ▼
     ┌──────────────────────┐
     │ Sinusoidal positional│   PE(pos, 2k)   = sin(pos / 10000^(2k/d))
     │ encoding (added)     │   PE(pos, 2k+1) = cos(pos / 10000^(2k/d))
     └──────────────────────┘
              │
              ▼
     ┌──────────────────────┐
     │ TransformerEncoder   │   2 layers ×
     │  • 4-head self-attn  │   (multi-head self-attention
     │  • feed-forward      │    + position-wise FFN, dropout 0.1)
     └──────────────────────┘
              │
              ▼   take last time-step representation  (B, d_model)
     ┌──────────────────────┐
     │ Linear output proj   │   d_model ─► pred_horizon × 4
     └──────────────────────┘
              │
              ▼
      prediction:  (B, pred_horizon, 4)
```

Defaults: `d_model=64`, `nhead=4`, `num_layers=2`, `pred_horizon=8`
(≈ **69,344** trainable parameters).

## Repository layout

```
kinematic-transformer/
├── data/
│   ├── generator.py          # synthetic 4-joint telemetry (sines + noise)
│   └── dataset.py            # windowing + train/val split helpers
├── model/
│   ├── transformer.py        # KinematicTransformer + LSTM baseline
│   └── positional_encoding.py
├── train.py                  # MSE training, saves best checkpoint + loss curve
├── inference.py              # ground-truth vs prediction plot
├── benchmark.py              # transformer vs LSTM (val MSE + latency)
├── requirements.txt
└── plots/                    # generated figures
```

## Install

```bash
pip install -r requirements.txt
```

(`torch`, `numpy`, `matplotlib`, `tqdm`. CPU is fine — everything below was
run on CPU.)

## Run

```bash
# 1. Generate synthetic telemetry  ->  data/telemetry.npy
python data/generator.py --samples 2000 --seq_len 64 --noise_std 0.05

# 2. Train  ->  checkpoints/best.pt + plots/loss_curve.png
python train.py --epochs 40

# 3. Inference demo  ->  plots/inference_demo.png
python inference.py --sample_idx 0

# 4. Benchmark vs LSTM  ->  plots/benchmark.png
python benchmark.py --epochs 30
```

## Results

Training (40 epochs, 1600 train / 400 val sequences, CPU) reached a best
validation MSE of **0.003108** (epoch 33). A single held-out sample
predicted with MSE **0.004502**.

### Transformer vs LSTM baseline

Both models share `d_model=64`, 2 layers, and `pred_horizon=8`, and were
trained for 30 epochs on identical data. Latency is the mean wall-clock time
of a single-sequence forward pass over 100 runs (CPU).

| Model       | Params | Val MSE   | Inference latency (ms) |
|-------------|-------:|----------:|------------------------|
| Transformer | 69,344 | 0.003397  | 0.571 ± 0.102          |
| LSTM        | 53,280 | 0.002858  | 0.656 ± 0.223          |

On this synthetic task the LSTM is marginally more accurate while the
transformer has lower (and more stable) inference latency — a reasonable
trade-off given the transformer parallelizes over the sequence rather than
stepping through it recurrently.

### Plots

Training loss curve:

![loss curve](plots/loss_curve.png)

Next-8-step prediction vs ground truth, all four joints:

![inference demo](plots/inference_demo.png)

Transformer vs LSTM (validation MSE and inference latency):

![benchmark](plots/benchmark.png)

## Notes

- The actuation/training is fully deterministic given the seeds; rerunning
  reproduces the figures above.
- `data/telemetry.npy` and `checkpoints/` are git-ignored — regenerate them
  with the commands above.
