"""SignaNet: lightweight multi-scale temporal Conv1D + SE + BiGRU + Attention model."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class _SqueezeExcite1d(nn.Module):
    """Channel Squeeze-and-Excitation block using ONNX-clean mean pooling."""

    def __init__(self, channels: int, bottleneck: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, bottleneck)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(bottleneck, channels)
        self.gate = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, C, T)
        s = x.mean(dim=-1)
        w = self.gate(self.fc2(self.act(self.fc1(s)))).unsqueeze(-1)
        return x * w


class SignaNet(nn.Module):
    """Lightweight temporal classifier for [B, 19, 50] Signa HandSense feature windows."""

    def __init__(self, num_classes: int, in_channels: int = 19) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        # 1. Multi-scale temporal stem (k = 3, 5, 9 -> 32 ch each -> 96 ch)
        self.stem_k3 = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_k5 = nn.Conv1d(in_channels, 32, kernel_size=5, padding=2)
        self.stem_k9 = nn.Conv1d(in_channels, 32, kernel_size=9, padding=4)
        self.stem_bn = nn.BatchNorm1d(96)
        self.stem_act = nn.GELU()
        self.stem_drop = nn.Dropout1d(0.15)

        # 2. Depthwise-separable residual Conv1D block (96 -> 128, k=5, stride=2, padding=2)
        self.dw_conv = nn.Conv1d(96, 96, kernel_size=5, stride=2, padding=2, groups=96)
        self.pw_conv = nn.Conv1d(96, 128, kernel_size=1)
        self.se = _SqueezeExcite1d(128, bottleneck=32)
        self.res_skip = nn.Conv1d(96, 128, kernel_size=1, stride=2)
        self.block_bn = nn.BatchNorm1d(128)
        self.block_act = nn.GELU()
        self.block_drop = nn.Dropout1d(0.20)

        # 3. Bidirectional GRU encoder: (B, 25, 128) -> (B, 25, 128)
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # 4. Temporal Attention Pooling + Temporal Max Pooling -> 256
        self.attn_proj = nn.Linear(128, 64)
        self.attn_score = nn.Linear(64, 1)

        # 5. Classification head
        self.head_norm = nn.LayerNorm(256)
        self.head_drop = nn.Dropout(0.30)
        self.head_fc = nn.Linear(256, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        # Stem: (B, 19, 50) -> (B, 96, 50)
        s = torch.cat(
            (self.stem_k3(x), self.stem_k5(x), self.stem_k9(x)),
            dim=1,
        )
        s = self.stem_drop(self.stem_act(self.stem_bn(s)))

        # Depthwise-separable residual block with SE: (B, 96, 50) -> (B, 128, 25)
        y = self.se(self.pw_conv(self.dw_conv(s))) + self.res_skip(s)
        y = self.block_drop(self.block_act(self.block_bn(y)))

        # BiGRU: (B, 25, 128)
        h, _ = self.gru(y.transpose(1, 2))

        # Temporal Attention + Max pooling: (B, 256)
        attn_weights = torch.softmax(self.attn_score(torch.tanh(self.attn_proj(h))), dim=1)
        ctx = torch.sum(h * attn_weights, dim=1)
        peak = h.max(dim=1).values
        feat = torch.cat((ctx, peak), dim=1)

        # Classification head: (B, num_classes)
        return self.head_fc(self.head_drop(self.head_norm(feat)))
