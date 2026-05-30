"""Sinusoidal positional encoding (Vaswani et al., 2017).

The transformer has no inherent notion of sequence order, so we inject
position information by adding a fixed, deterministic encoding to the
input embeddings.

For position `pos` and embedding dimension index `i` (with model width
`d_model`), the encoding is:

    PE(pos, 2k)   = sin( pos / 10000^(2k / d_model) )
    PE(pos, 2k+1) = cos( pos / 10000^(2k / d_model) )

i.e. even dimensions get a sine, odd dimensions get a cosine, and the
wavelength of each dimension grows geometrically from 2*pi up to
10000 * 2*pi. This lets the model attend to relative positions because,
for any fixed offset `k`, PE(pos+k) is a linear function of PE(pos).
"""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # pe has shape (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # position: (max_len, 1) column vector of positions 0..max_len-1
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term = 1 / 10000^(2k / d_model), computed in log-space for
        # numerical stability:  exp(-(2k/d_model) * ln(10000))
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)  # even dims -> sin
        pe[:, 1::2] = torch.cos(position * div_term)  # odd dims  -> cos

        # Register as buffer: part of state but not a learnable parameter.
        # Shape (1, max_len, d_model) for easy broadcasting over batch.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        """Add positional encoding to the input.

        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len]
        return self.dropout(x)
