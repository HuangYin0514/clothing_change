"""
DCT 频率变换
1. 原始图像
2. DCT LL
3. DCT LH
4. DCT HL
5. DCT HH
6. 重建图像
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

# 服务端无 GUI 后端
matplotlib.use("Agg")
device = "cuda" if torch.cuda.is_available() else "cpu"


class DWT2D(nn.Module):
    """原生 PyTorch 实现的 2D Haar 离散小波变换"""

    def __init__(self):
        super(DWT2D, self).__init__()

    def forward(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        LL = (x00 + x01 + x10 + x11) / 2.0  # 低频近似 (结构)
        LH = (x00 - x01 + x10 - x11) / 2.0  # 水平高频 (边缘)
        HL = (x00 + x01 - x10 - x11) / 2.0  # 垂直高频 (边缘)
        HH = (x00 - x01 - x10 + x11) / 2.0  # 对角高频 (细节)
        return LL, LH, HL, HH


class IDWT2D(nn.Module):
    """原生 PyTorch 实现的 2D Haar 离散小波逆变换"""

    def __init__(self):
        super(IDWT2D, self).__init__()

    def forward(self, LL, LH, HL, HH):
        x = LL.new_empty(LL.shape[0], LL.shape[1], LL.shape[2] * 2, LL.shape[3] * 2)

        x[:, :, 0::2, 0::2] = (LL + LH + HL + HH) / 2.0
        x[:, :, 0::2, 1::2] = (LL - LH + HL - HH) / 2.0
        x[:, :, 1::2, 0::2] = (LL + LH - HL - HH) / 2.0
        x[:, :, 1::2, 1::2] = (LL - LH - HL + HH) / 2.0

        return x


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    print(f"Script directory: {script_dir}")

    image_path = script_dir / "img" / "008_2_c6_013719.png"
    output_dir = script_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读入图像 -> [C, H, W]，归一化到 [0,1]
    img = Image.open(image_path).convert("RGB")
    img_tensor = T.ToTensor()(img).to(device)


if __name__ == "__main__":
    main()
