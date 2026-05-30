"""Transformer encoder for multi-joint kinematic sequence prediction.

Given a window of joint telemetry, the model predicts the next
`pred_horizon` time steps for all four joints. Architecture:

    input (B, T, 4)
      -> Linear input projection (4 -> d_model)
      -> Sinusoidal positional encoding
      -> N TransformerEncoder layers (multi-head self-attention)
      -> take the final time step's representation
      -> Linear output projection (d_model -> pred_horizon * 4)
      -> reshape to (B, pred_horizon, 4)
"""

import torch
import torch.nn as nn

from .positional_encoding import PositionalEncoding

NUM_JOINTS = 4


class KinematicTransformer(nn.Module):
    def __init__(
        self,
        num_joints=NUM_JOINTS,
        d_model=64,
        nhead=4,
        num_layers=2,
        pred_horizon=8,
        dim_feedforward=128,
        dropout=0.1,
        max_len=512,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.d_model = d_model
        self.pred_horizon = pred_horizon

        # Project raw joint vector (4) up to the model width.
        self.input_proj = nn.Linear(num_joints, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # (batch, seq, feature)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Project the summary representation to the flattened prediction.
        self.output_proj = nn.Linear(d_model, pred_horizon * num_joints)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, num_joints) input window.
        Returns:
            (batch, pred_horizon, num_joints) predicted future steps.
        """
        h = self.input_proj(x)            # (B, T, d_model)
        h = self.pos_encoder(h)           # (B, T, d_model)
        h = self.encoder(h)               # (B, T, d_model)
        summary = h[:, -1, :]             # last-step representation (B, d_model)
        out = self.output_proj(summary)   # (B, pred_horizon * num_joints)
        return out.view(-1, self.pred_horizon, self.num_joints)


class LSTMBaseline(nn.Module):
    """Simple LSTM baseline with comparable width, used in benchmark.py."""

    def __init__(
        self,
        num_joints=NUM_JOINTS,
        d_model=64,
        num_layers=2,
        pred_horizon=8,
        dropout=0.1,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.pred_horizon = pred_horizon

        self.lstm = nn.LSTM(
            input_size=num_joints,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_proj = nn.Linear(d_model, pred_horizon * num_joints)

    def forward(self, x):
        out, (h_n, _c_n) = self.lstm(x)   # out: (B, T, d_model)
        summary = out[:, -1, :]           # last-step hidden state
        pred = self.output_proj(summary)
        return pred.view(-1, self.pred_horizon, self.num_joints)
