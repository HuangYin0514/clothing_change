import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyBandExpert(nn.Module):
    """单个频带专家：投影到 Q/K -> 2D FFT -> 仅对 K 施加频带掩码 -> 频域逐元素交互 -> IFFT + BN"""

    def __init__(self, in_channels: int, proj_channels: int, band_mask: torch.Tensor):
        super().__init__()
        self.q_proj = nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(proj_channels)
        self.register_buffer("band_mask", band_mask)  # [1, 1, H, W]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        q = self.q_proj(x)
        k = self.k_proj(x)

        q_f = torch.fft.fftshift(torch.fft.fft2(q, dim=(-2, -1)), dim=(-2, -1))
        k_f = torch.fft.fftshift(torch.fft.fft2(k, dim=(-2, -1)), dim=(-2, -1))

        # 若输入分辨率与预设掩码不同，则动态插值对齐
        mask = self.band_mask
        if mask.shape[-2:] != x.shape[-2:]:
            mask = F.interpolate(mask, size=x.shape[-2:], mode="nearest")

        # 仅对 K_F 掩码，Q_F 保留全频谱内容作为锚点
        k_fb = k_f * mask
        inter_f = q_f * k_fb
        inter_spatial = torch.fft.ifft2(torch.fft.ifftshift(inter_f, dim=(-2, -1)), dim=(-2, -1)).real
        return self.bn(inter_spatial)


class MultiFrequencyExpertNetwork(nn.Module):
    """
    多频专家网络：使用八度频带划分构造 n=4 个专家，通过无归一化/无 Top-K 的 Sigmoid 门控融合，
    再调制空域特征。
    """

    def __init__(self, in_channels: int, ref_hw=(48, 24), num_experts: int = 4, proj_channels: int = 64):
        super().__init__()
        self.num_experts = num_experts
        self.proj_channels = proj_channels

        # 八度阈值: {0, 1/2^(n-1), ..., 1/4, 1/2, 1}，当 n=4 时为 [0, 1/8, 1/4, 1/2, 1]
        thresholds = [0.0] + [1.0 / (2**i) for i in range(num_experts - 1, -1, -1)]
        masks = self._build_octave_masks(ref_hw[0], ref_hw[1], thresholds)

        self.experts = nn.ModuleList([FrequencyBandExpert(in_channels, proj_channels, masks[i]) for i in range(num_experts)])

        # 门控网络：输出维度 [B, num_experts, 1, 1]，使用 sigmoid 保留多频带互补性
        self.gate_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, num_experts, kernel_size=1, bias=True),
        )

        self.v_proj = nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(proj_channels, in_channels, kernel_size=1, bias=False)

    @staticmethod
    def _build_octave_masks(h: int, w: int, thresholds: list) -> list:
        # 中心坐标偏移归一化到 [0, 1]（最大半径方向分量）
        u = torch.arange(h, dtype=torch.float32)
        v = torch.arange(w, dtype=torch.float32)
        norm_u = torch.abs(u - h / 2.0) / max(h / 2.0, 1e-6)  # [H]
        norm_v = torch.abs(v - w / 2.0) / max(w / 2.0, 1e-6)  # [W]
        grid_u, grid_v = torch.meshgrid(norm_u, norm_v, indexing="ij")
        freq_coord = torch.maximum(grid_u, grid_v)  # [H, W], 范围约 [0, 1]

        masks = []
        num_bands = len(thresholds) - 1
        for b in range(num_bands):
            low_t, high_t = thresholds[b], thresholds[b + 1]
            if b == 0:
                m = (freq_coord <= high_t).float()
            else:
                m = ((freq_coord > low_t) & (freq_coord <= high_t)).float()
            # 兜底防止极端小尺寸下掩码全 0
            if m.sum() == 0:
                m = torch.ones_like(freq_coord)
            masks.append(m.unsqueeze(0).unsqueeze(0))  # [1, 1, H, W]
        return masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        # x: [B, C, H, W]
        expert_outs = [expert(x) for expert in self.experts]  # list of [B, C', H, W]
        stacked_experts = torch.stack(expert_outs, dim=1)  # [B, n, C', H, W]

        gate_weights = torch.sigmoid(self.gate_conv(x))  # [B, n, 1, 1]
        gate_weights_expanded = gate_weights.unsqueeze(2)  # [B, n, 1, 1, 1]

        fused_freq = (stacked_experts * gate_weights_expanded).sum(dim=1)  # [B, C', H, W]
        v = self.v_proj(x)
        out = self.out_proj(fused_freq * v)
        return identity + out


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiFrequencyExpertNetwork(1024, ref_hw=(24, 12), num_experts=4, proj_channels=64)
    dummy_feat_map = torch.randn(4, 1024, 24, 12, device=device)
    emb = model(dummy_feat_map)

    print("Embedding shape:", emb.shape)
