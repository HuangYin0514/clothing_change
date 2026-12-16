import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiBandFFTBlock(nn.Module):
    """
    面向换衣行人重识别（CC-ReID）的多频带 2D FFT 特征分解与融合模块。
    输入: x -> (B, C, H, W)
    输出: out -> (B, C, H, W)
    """

    def __init__(
        self,
        channels: int,
        band_ratios: List[Tuple[float, float]] = None,
        init_band_weights: List[float] = None,
        use_learnable_weights: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        if band_ratios is None:
            # 默认划分 3 个频带：(低频结构, 中频过渡, 高频纹理/边缘)
            band_ratios = [(0.0, 0.25), (0.25, 0.6), (0.6, 1.0)]

        if init_band_weights is None:
            # 换衣场景下适当偏向低/中频结构信息，抑制部分高频衣物纹理
            init_band_weights = [1.2, 1.0, 0.6]
            if len(init_band_weights) != len(band_ratios):
                init_band_weights = [1.0] * len(band_ratios)

        self.channels = channels
        self.band_ratios = band_ratios
        self.use_learnable_weights = use_learnable_weights
        self.residual = residual

        num_bands = len(band_ratios)
        if use_learnable_weights:
            # 每个频带、每个通道可学习缩放权重
            w_init = torch.tensor(init_band_weights, dtype=torch.float32).view(num_bands, 1, 1)
            self.band_weights = nn.Parameter(w_init.repeat(1, channels, 1))
        else:
            self.register_buffer(
                "band_weights",
                torch.tensor(init_band_weights, dtype=torch.float32).view(num_bands, 1, 1).repeat(1, channels, 1),
            )

        # 频带融合后的通道校准与平滑卷积
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _build_band_masks(h: int, w: int, band_ratios: List[Tuple[float, float]], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        构造归一化的中心径向频带掩码，形状为 (num_bands, 1, H, W)。
        """
        y = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")

        # 归一化半径，角落最大距离为 sqrt(2)
        radius = torch.sqrt(xx**2 + yy**2) / math.sqrt(2.0)

        masks = []
        for r_low, r_high in band_ratios:
            if r_low <= 0.0:
                mask = (radius <= r_high).to(torch.float32)
            elif r_high >= 1.0:
                mask = (radius > r_low).to(torch.float32)
            else:
                mask = ((radius > r_low) & (radius <= r_high)).to(torch.float32)
            masks.append(mask.to(dtype).unsqueeze(0))

        return torch.stack(masks, dim=0)  # (num_bands, 1, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)
        """
        b, c, h, w = x.shape
        orig_dtype = x.dtype

        # FFT 在 float32 下计算更稳定
        x_fp32 = x.to(torch.float32)

        # 1. 2D FFT 并移频至中心: (B, C, H, W) complex64
        freq = torch.fft.fft2(x_fp32, dim=(-2, -1), norm="ortho")
        freq_shifted = torch.fft.fftshift(freq, dim=(-2, -1))

        # 2. 生成多频带掩码: (num_bands, 1, H, W)
        masks = self._build_band_masks(h, w, self.band_ratios, x.device, torch.float32)

        # 3. 逐频带提取并逆变换回空间域
        fused_spatial = torch.zeros_like(x_fp32)
        for idx in range(len(self.band_ratios)):
            band_freq = freq_shifted * masks[idx]
            band_freq_unshift = torch.fft.ifftshift(band_freq, dim=(-2, -1))
            band_spatial = torch.fft.ifft2(band_freq_unshift, dim=(-2, -1), norm="ortho").real

            weight = self.band_weights[idx].view(1, c, 1, 1)
            fused_spatial = fused_spatial + band_spatial * weight

        # 4. 空间特征校准与残差注入
        enhanced = self.proj(fused_spatial.to(orig_dtype))
        if self.residual:
            return x + self.gamma.to(orig_dtype) * enhanced
        return enhanced


# class CCReIDFrequencyHead(nn.Module):
#     """
#     结合多频带 FFT 与全局池化/嵌入层的 CC-ReID 特征头示例。
#     可接在 ResNet50 / OSNet / ViT 空间特征输出之后。
#     """

#     def __init__(self, in_channels: int = 2048, feat_dim: int = 512, num_classes: int = 150):
#         super().__init__()
#         self.fft_block = MultiBandFFTBlock(
#             channels=in_channels,
#             band_ratios=[(0.0, 0.25), (0.25, 0.6), (0.6, 1.0)],
#             init_band_weights=[1.2, 1.0, 0.6],
#             use_learnable_weights=True,
#             residual=True,
#         )
#         self.gap = nn.AdaptiveAvgPool2d(1)
#         self.bottleneck = nn.Sequential(
#             nn.Linear(in_channels, feat_dim, bias=False),
#             nn.BatchNorm1d(feat_dim),
#         )
#         self.classifier = nn.Linear(feat_dim, num_classes, bias=False)

#     def forward(self, feat_map: torch.Tensor):
#         """
#         feat_map: (B, C, H, W)
#         返回:
#             emb: 用于检索余弦相似度匹配的归一化特征 (B, feat_dim)
#             logits: 用于交叉熵训练的分类预测 (B, num_classes)
#         """
#         freq_feat = self.fft_block(feat_map)
#         pooled = self.gap(freq_feat).flatten(1)  # (B, C)
#         emb = self.bottleneck(pooled)
#         emb_norm = F.normalize(emb, p=2, dim=1)
#         logits = self.classifier(emb)
#         return emb_norm, logits


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiBandFFTBlock(
        channels=1024,
        band_ratios=[(0.0, 0.25), (0.25, 0.6), (0.6, 1.0)],
        init_band_weights=[1.2, 1.0, 0.6],
        use_learnable_weights=True,
        residual=True,
    )

    # 模拟 Backbone 输出的特征图 (batch=4, channels=1024, height=24, width=12)
    dummy_feat_map = torch.randn(4, 1024, 24, 12, device=device)
    emb = model(dummy_feat_map)

    print("Embedding shape:", emb.shape)
