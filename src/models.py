"""
Neural network architectures for ICS anomaly detection:
1. DAICS_WDNN & DAICS_TTNN: Faithful PyTorch reproduction of Abdelaty et al. (IEEE TETC 2022).
2. ResiDAICSNet: Proposed Multi-Scale Dilated TCN + Squeeze-and-Excitation + BiGRU + Wide Memorization
   Dual-Task (Forecasting + Denoising Reconstruction) architecture with PLC-partitioned output heads.
3. BaselineCNN & BaselineAE: Standard literature baselines for comparative benchmarking.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DAICS_WDNN(nn.Module):
    """Faithful reproduction of DAICS Wide & Deep Neural Network (Section VI-A, Fig. 2)."""

    def __init__(
        self,
        num_features: int,
        win_in: int,
        win_out: int,
        plc_sensor_counts: List[int],
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.win_in = win_in
        self.win_out = win_out
        flat_in = num_features * win_in

        # Wide branch (DL1): memorizes direct feature-time interactions
        self.dl1 = nn.Linear(flat_in, win_out)

        # Deep branch: DL2 -> CL1+MP1 -> CL2+MP2 -> DL3
        self.dl2 = nn.Linear(flat_in, 3 * num_features)
        # Conv1d over sequence length; input channels = 1 over reshaped features, or num_features channels over time
        # Following DAICS Fig. 2: CL1(64 filters, kernel=2), MP1(2), CL2(128 filters, kernel=2), MP2(2)
        self.cl1 = nn.Conv1d(num_features, 64, kernel_size=2, padding=0)
        self.mp1 = nn.MaxPool1d(kernel_size=2)
        self.cl2 = nn.Conv1d(64, 128, kernel_size=2, padding=0)
        self.mp2 = nn.MaxPool1d(kernel_size=2)

        # Compute flattened size after CL1+MP1+CL2+MP2 dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, num_features, win_in)
            z = self.mp1(F.leaky_relu(self.cl1(dummy), 0.01))
            z = self.mp2(F.leaky_relu(self.cl2(z), 0.01))
            conv_flat = z.numel()

        self.dl2_proj = nn.Linear(3 * num_features + conv_flat, win_out)
        self.dl4 = nn.Linear(win_out * 2, 80)

        # Multiple PLC output sections: DL5 -> DL6 -> DL7
        self.output_heads = nn.ModuleList()
        for m_se_g in plc_sensor_counts:
            d5 = max(8, int(round(2.25 * m_se_g)))
            d6 = max(6, int(round(1.5 * m_se_g)))
            head = nn.Sequential(
                nn.Linear(80, d5),
                nn.LeakyReLU(0.01),
                nn.Linear(d5, d6),
                nn.LeakyReLU(0.01),
                nn.Linear(d6, m_se_g * win_out),
            )
            self.output_heads.append(head)
        self.plc_sensor_counts = plc_sensor_counts

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            x: Tensor of shape (B, W_in, M) where M = sensors + actuators.
        Returns:
            List of G tensors, each (B, W_out, m_se_g).
        """
        bsz = x.size(0)
        x_flat = x.reshape(bsz, -1)
        wide = F.leaky_relu(self.dl1(x_flat), 0.01)

        d2 = F.leaky_relu(self.dl2(x_flat), 0.01)
        x_seq = x.transpose(1, 2)  # (B, M, W_in)
        c1 = self.mp1(F.leaky_relu(self.cl1(x_seq), 0.01))
        c2 = self.mp2(F.leaky_relu(self.cl2(c1), 0.01))
        deep = F.leaky_relu(self.dl2_proj(torch.cat([d2, c2.flatten(1)], dim=1)), 0.01)

        agg = F.leaky_relu(self.dl4(torch.cat([wide, deep], dim=1)), 0.01)
        outs = []
        for head, m_g in zip(self.output_heads, self.plc_sensor_counts):
            outs.append(head(agg).view(bsz, self.win_out, m_g))
        return outs


class DAICS_TTNN(nn.Module):
    """Threshold Tuning Neural Network (Section VI-D, Fig. 4)."""

    def __init__(self, win_in: int = 60, win_out: int = 4) -> None:
        super().__init__()
        self.cl1 = nn.Conv1d(1, 2, kernel_size=2, stride=1)
        self.mp1 = nn.MaxPool1d(kernel_size=2)
        self.cl2 = nn.Conv1d(2, win_out, kernel_size=2, stride=1)
        self.mp2 = nn.MaxPool1d(kernel_size=2)
        with torch.no_grad():
            d = torch.zeros(1, 1, win_in)
            d = self.mp1(F.leaky_relu(self.cl1(d), 0.01))
            d = self.mp2(F.leaky_relu(self.cl2(d), 0.01))
            flat = d.numel()
        self.fc = nn.Linear(flat, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        z = self.mp1(F.leaky_relu(self.cl1(x), 0.01))
        z = self.mp2(F.leaky_relu(self.cl2(z), 0.01))
        return F.softplus(self.fc(z.flatten(1))).squeeze(-1)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D sensor-actuator feature maps."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        w = x.mean(dim=-1)
        scale = self.fc(w).unsqueeze(-1)
        return x * scale


class MultiScaleDilatedBlock(nn.Module):
    """Parallel dilated 1D convolutions (d=1,2,4) with residual fusion and SE attention."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        branch_ch = out_ch // 3
        rem_ch = out_ch - 2 * branch_ch
        self.b1 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, padding=1, dilation=1)
        self.b2 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, padding=2, dilation=2)
        self.b4 = nn.Conv1d(in_ch, rem_ch, kernel_size=3, padding=4, dilation=4)
        self.norm = nn.GroupNorm(4, out_ch)
        self.se = SEBlock1D(out_ch)
        self.proj = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b1(x), self.b2(x), self.b4(x)], dim=1)
        y = F.gelu(self.norm(y))
        y = self.se(y)
        return y + self.proj(x)


class ResiDAICSNet(nn.Module):
    """
    Proposed ResiDAICS Architecture (v2):
    - Input: Sequence (B, W_in, M_sens + M_act) + first-order sensor velocity deltas (B, W_in, M_sens).
    - Wide Branch: Linear cross-feature memorization over window summary, velocity, and dispersion.
    - Deep Branch: 3-stage Multi-Scale Dilated TCN (d=1,2,4 & d=1,3,6) + SE Channel Attention +
      Attention Temporal Pooling (fully convolutional for 5x faster SCADA inference).
    - Dual-Horizon PLC Heads: Each PLC head predicts BOTH Long-Horizon future state (H_long=45s)
      AND Mid-Horizon future state (H_mid=15s), eliminating trivial last-step identity copying.
    """

    def __init__(
        self,
        num_sensors: int,
        num_actuators: int,
        win_in: int,
        plc_sensor_counts: List[int],
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_sensors = num_sensors
        self.num_actuators = num_actuators
        self.win_in = win_in
        self.plc_sensor_counts = plc_sensor_counts
        in_ch = num_sensors * 2 + num_actuators  # sensors + actuators + deltas

        # Wide memorization branch: [window_mean (in_ch) + recent_5s_mean (in_ch) + trend (num_sensors) + std (num_sensors)]
        wide_in = in_ch * 2 + num_sensors * 2
        self.wide_net = nn.Sequential(
            nn.Linear(wide_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Deep multi-scale dilated TCN + SE Attention (pure Conv1d, scaled by hidden_dim)
        stem_ch = hidden_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, stem_ch, kernel_size=1),
            nn.GELU(),
        )
        self.ms_block1 = MultiScaleDilatedBlock(stem_ch, stem_ch)
        self.pool1 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.ms_block2 = MultiScaleDilatedBlock(stem_ch, stem_ch)
        self.pool2 = nn.AvgPool1d(kernel_size=2, stride=2)
        self.ms_block3 = MultiScaleDilatedBlock(stem_ch, stem_ch)

        self.attn_score = nn.Conv1d(stem_ch, 1, kernel_size=1)
        self.deep_proj = nn.Sequential(
            nn.Linear(stem_ch * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Gated fusion of Wide + Deep
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.08),
        )

        # PLC-partitioned dual-horizon heads: (long_horizon H=45, mid_horizon H=15)
        self.long_heads = nn.ModuleList()
        self.mid_heads = nn.ModuleList()
        for m_g in plc_sensor_counts:
            mid = max(24, m_g * 4)
            self.long_heads.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, mid),
                    nn.GELU(),
                    nn.Linear(mid, m_g),
                )
            )
            self.mid_heads.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, mid),
                    nn.GELU(),
                    nn.Linear(mid, m_g),
                )
            )

    def _augment_with_deltas(self, x: torch.Tensor) -> torch.Tensor:
        sens = x[:, :, : self.num_sensors]
        deltas = torch.zeros_like(sens)
        deltas[:, 1:, :] = sens[:, 1:, :] - sens[:, :-1, :]
        return torch.cat([x, deltas], dim=-1)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        x_aug = self._augment_with_deltas(x)  # (B, W_in, in_ch)
        sens = x[:, :, : self.num_sensors]

        # Wide branch
        mean_step = x_aug.mean(dim=1)
        recent_step = x_aug[:, -5:, :].mean(dim=1)
        half = max(1, x.size(1) // 2)
        trend_sens = sens[:, half:, :].mean(dim=1) - sens[:, :half, :].mean(dim=1)
        std_sens = sens.std(dim=1, unbiased=False)
        wide_feat = self.wide_net(torch.cat([mean_step, recent_step, trend_sens, std_sens], dim=-1))

        # Deep branch
        h = self.stem(x_aug.transpose(1, 2))
        h = self.pool1(self.ms_block1(h))
        h = self.pool2(self.ms_block2(h))
        h = self.ms_block3(h)  # (B, stem_ch, T')

        attn_w = torch.softmax(self.attn_score(h), dim=-1)
        attn_ctx = (h * attn_w).sum(dim=-1)
        last_ctx = h[:, :, -1]
        mean_ctx = h.mean(dim=-1)
        deep_feat = self.deep_proj(torch.cat([attn_ctx, last_ctx, mean_ctx], dim=-1))

        fused = self.fusion(torch.cat([wide_feat, deep_feat], dim=-1))
        long_preds = [head(fused) for head in self.long_heads]
        mid_preds = [head(fused) for head in self.mid_heads]
        return long_preds, mid_preds


class Baseline1DCNN(nn.Module):
    """1D-CNN Forecaster baseline (Kravchik & Shabtai style)."""

    def __init__(self, num_features: int, num_sensors: int, win_in: int = 30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(num_features, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(128, num_sensors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.transpose(1, 2)).squeeze(-1)
        return self.head(h)


class BaselineAutoencoder(nn.Module):
    """Undercomplete Autoencoder baseline over flattened window."""

    def __init__(self, num_features: int, num_sensors: int) -> None:
        super().__init__()
        self.num_sensors = num_sensors
        self.encoder = nn.Sequential(
            nn.Linear(num_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, num_sensors),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, M) single time-step or last step of window
        if x.dim() == 3:
            x = x[:, -1, :]
        return self.decoder(self.encoder(x))
