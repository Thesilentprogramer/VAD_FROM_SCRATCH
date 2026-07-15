"""CNN + Transformer Voice Activity Detection model."""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNTransformerVAD(nn.Module):
    """Mel frames → Conv1d stack → Transformer encoder → per-frame speech probs.

    Input:  (B, T, 40)
    Output: (B, T/2) probabilities in [0, 1] (sigmoid applied)
    """

    def __init__(
        self,
        n_mels: int = 40,
        cnn_channels=(64, 128, 128),
        cnn_kernel: int = 3,
        d_model: int = 128,
        nhead: int = 4,
        transformer_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        fc_hidden: int = 64,
    ):
        super().__init__()
        c0, c1, c2 = cnn_channels
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, c0, kernel_size=cnn_kernel, padding=cnn_kernel // 2),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv1d(c0, c1, kernel_size=cnn_kernel, stride=2, padding=cnn_kernel // 2),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.Conv1d(c1, c2, kernel_size=cnn_kernel, padding=cnn_kernel // 2),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.proj = nn.Linear(c2, d_model) if c2 != d_model else nn.Identity()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, 1),
        )

    def forward(self, x: torch.Tensor, return_logits: bool = False) -> torch.Tensor:
        # x: (B, T, n_mels)
        h = x.transpose(1, 2)  # (B, C, T)
        h = self.conv(h)  # (B, C, T/2)
        h = h.transpose(1, 2)  # (B, T/2, C)
        h = self.proj(h)
        h = self.transformer(h)
        logits = self.head(h).squeeze(-1)  # (B, T/2)
        if return_logits:
            return logits
        return torch.sigmoid(logits)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(**kwargs) -> CNNTransformerVAD:
    return CNNTransformerVAD(**kwargs)
