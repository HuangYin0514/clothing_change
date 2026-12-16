"""
FFT 频率变换（中心对齐版本）
1. 原始图像
2. FFT 振幅（中心对齐）
3. FFT 相位（中心对齐）
4. 重建图像
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
from PIL import Image

# 服务端无 GUI 后端
matplotlib.use("Agg")
device = "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    print(f"Script directory: {script_dir}")

    image_path = script_dir / "img" / "008_2_c6_013719.png"
    output_dir = script_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读入图像 -> [C, H, W]，归一化到 [0, 1]
    img = Image.open(image_path).convert("RGB")
    transform = T.ToTensor()
    img_tensor = transform(img).to(device)

    # 完整二维 FFT + 双维度中心移位
    fft_fn = lambda x: torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1), norm="ortho"), dim=(-2, -1))
    ifft_fn = lambda x: torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1), norm="ortho")

    # FFT 正变换与逆变换重建
    fft_complex = fft_fn(img_tensor)
    amplitude = fft_complex.abs()
    phase = torch.angle(fft_complex)

    img_recon = ifft_fn(torch.polar(amplitude, phase)).real

    # 对数压缩 + 分位数拉伸 + 伽马提亮，突出中高频纹理
    amp_log = torch.log1p(amplitude)
    scale = torch.quantile(amp_log.flatten(), 0.99).clamp_min(1e-12)
    amp_vis = ((amp_log / scale).clamp(0.0, 1.0)) ** 0.6
    phase_vis = ((phase + torch.pi) / (2 * torch.pi)).clamp(0.0, 1.0)

    print(f"img_tensor: min={img_tensor.min().item():.4f}, max={img_tensor.max().item():.4f}")
    print(f"amplitude : min={amplitude.min().item():.4f}, max={amplitude.max().item():.4f}")
    print(f"amp_vis   : min={amp_vis.min().item():.4f}, max={amp_vis.max().item():.4f}")

    # 原图、振幅、相位和重建图绘制在同一画布
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    axes[0].imshow(img_tensor.clamp(0.0, 1.0).permute(1, 2, 0).cpu())
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(amp_vis.mean(dim=0).cpu())
    axes[1].set_title("Amplitude (Centered, log)")
    axes[1].axis("off")

    axes[2].imshow(phase_vis.mean(dim=0).cpu())
    axes[2].set_title("Phase (Centered)")
    axes[2].axis("off")

    axes[3].imshow(img_recon.permute(1, 2, 0).cpu())
    axes[3].set_title("IFFT Reconstruction")
    axes[3].axis("off")

    plt.tight_layout()

    output_path = output_dir / f"{image_path.stem}_fft_vis.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"可视化结果已保存至 {output_path}")


if __name__ == "__main__":
    main()
