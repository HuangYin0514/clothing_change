import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps

        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)

        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1.0 / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(dim=0), None


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter("weight", nn.Parameter(torch.ones(channels)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1, keepdim=True)[0], torch.mean(x, 1, keepdim=True)), dim=1)


class FrequencyDecoupleModule(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.in_channels = in_channels

        # 替换手写 LayerNorm2d，使用原生 GroupNorm(1, C) 保证数值精度与速度
        self.norm = nn.GroupNorm(1, in_channels)

        # =====================================================================
        # 分支 1：频域通道解耦分支 (Spectral Channel Filtering)
        # 物理意义：评估各通道在频域的能量分布，抑制编码衣着颜色/纹理的通道
        # =====================================================================
        self.channel_freq_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 聚合全频段能量 -> [B, C, 1, 1]
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid(),  # 严格保证非负 [0, 1]，不翻转相位
        )

        # =====================================================================
        # 分支 2：频域频段/空间位置滤波分支 (Spectral Band / Spatial-Freq Filtering)
        # 物理意义：在 (u, v) 频率平面上区分低频（衣着颜色）与高频（人体骨架轮廓）
        # =====================================================================
        self.spatial_pool = nn.Sequential(ChannelPool(), nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False))

        # 动态频段门控网络（使用 3x3 卷积捕获局部相邻频率带的相关性）
        self.spatial_freq_attn = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False), nn.GELU(), nn.Conv2d(8, 1, kernel_size=3, padding=1, bias=False), nn.Sigmoid()  # 严格保证非负 [0, 1]
        )

        # 可学习残差缩放因子，初始化为 0 保证微调预训练骨干网络时的稳定性
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        identity = x  # 保留原始特征分布用于恒等残差连接
        B, C, H, W = x.shape
        x_norm = self.norm(x)

        # 1. 主干频域变换
        x_fft = torch.fft.rfft2(x_norm, dim=(-2, -1), norm="ortho")
        amplitude = torch.abs(x_fft)

        # 2. 分支 1（频域通道过滤）：生成 [B, C, 1, 1] 通道频率掩码
        mask_channel = self.channel_freq_attn(amplitude)

        # 3. 分支 2（频域频段/位置过滤）：压缩通道后做 FFT，生成 [B, 1, H, W//2+1] 频段掩码
        x_pool = self.spatial_pool(x_norm)  # [B, 1, H, W]
        x_pool_fft = torch.fft.rfft2(x_pool, dim=(-2, -1), norm="ortho")
        x_pool_amp = torch.abs(x_pool_fft)

        # 结合静态频率坐标权重与动态频段注意力
        mask_band = self.spatial_freq_attn(x_pool_amp)

        # 4. 双频域分支协同滤波（直接在复数域联合调制，避免 torch.angle 梯度爆炸且无损保留相位）
        joint_freq_mask = mask_channel * mask_band  # 广播机制 -> [B, C, H, W//2+1]
        x_fft_filtered = x_fft * joint_freq_mask

        # 5. 逆变换回空间域
        out = torch.fft.irfft2(x_fft_filtered, s=(H, W), dim=(-2, -1), norm="ortho")

        return identity + self.gamma * out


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


class SpatialFrequencyFusionModule(nn.Module):
    """
    基于正交投影去冗余与频率引导仿射调制的空频融合模块 (SG-ODM)
    复杂度为线性 O(HW)，适合嵌入 ResNet/ViT 的所有深浅层级
    输入:
        f_spa: 空间域特征 [B, C, H, W]
        f_freq: 频域过滤后重构的特征 [B, C, H, W]
    输出:
        f_out: 融合后的衣着无关身份特征 [B, C, H, W]
    """

    def __init__(self, in_channels, heads=8, dim_head=32):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)

        # 双分支各自的层归一化
        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(in_channels)

        # 分别为x1、x2生成 Q、K、V 三组投影
        self.to_qkv1 = nn.Linear(in_channels, inner_dim * 3, bias=False)
        self.to_qkv2 = nn.Linear(in_channels, inner_dim * 3, bias=False)

        # 拼接两路注意力结果后，投影回原始通道维度
        self.to_out = nn.Linear(inner_dim * 2, in_channels, bias=False)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        # 展平空间维度，转换为 Transformer 标准的 (B, N, C) 格式
        x1_flat = x1.view(B, C, H * W).permute(0, 2, 1)
        x2_flat = x2.view(B, C, H * W).permute(0, 2, 1)

        # 层归一化
        x1_norm = self.norm1(x1_flat)
        x2_norm = self.norm2(x2_flat)

        # 分别生成两路的 Q、K、V，并拆分多头
        qkv1 = self.to_qkv1(x1_norm).chunk(3, dim=-1)
        q1, k1, v1 = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv1)

        qkv2 = self.to_qkv2(x2_norm).chunk(3, dim=-1)
        q2, k2, v2 = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv2)

        # 方向1：q1(x1的查询) 与 k2、v2(x2的键值) 计算交叉注意力
        dots1 = torch.matmul(q1, k2.transpose(-1, -2)) * self.scale
        attn1 = self.attend(dots1)
        out1 = torch.matmul(attn1, v2)

        # 方向2：q2(x2的查询) 与 k1、v1(x1的键值) 计算交叉注意力
        dots2 = torch.matmul(q2, k1.transpose(-1, -2)) * self.scale
        attn2 = self.attend(dots2)
        out2 = torch.matmul(attn2, v1)

        # 合并多头，恢复为 (B, N, inner_dim)
        out1 = rearrange(out1, "b h n d -> b n (h d)")
        out2 = rearrange(out2, "b h n d -> b n (h d)")

        # 拼接双路特征并投影回原始维度
        out = torch.cat([out1, out2], dim=-1)
        out = self.to_out(out)

        # 恢复为原始特征图格式 (B, C, H, W)
        out = out.permute(0, 2, 1).view(B, C, H, W)
        return out


def _get_masks(h, w, N=None, linspaces=None, mode="square"):
    assert mode in ["square", "rhombus", "circle"], f"mode should be'square', 'rhombus', or 'circle', but got {mode}"
    assert not (N is None and linspaces is None), "either N or linspaces should be provided"

    h_freqs = torch.fft.fftfreq(h)
    h_freqs = torch.fft.fftshift(h_freqs)
    w_freqs = torch.fft.rfftfreq(w)
    hw_freqs = torch.meshgrid(h_freqs, w_freqs, indexing="ij")

    if linspaces is None:
        rs = torch.linspace(0, 1, N + 1)[1:-1].tolist()
    else:
        if isinstance(linspaces, (int, float)):
            rs = [linspaces]
        else:
            rs = linspaces

    if mode == "square":
        masks = []
        for i in range(len(rs)):
            vi = 0.5 * rs[i]

            mask = torch.zeros_like(hw_freqs[0])
            flag = (hw_freqs[0].abs() <= vi) & (hw_freqs[1].abs() <= vi)

            mask[flag] = 1.0
            if i:
                for j in range(i):
                    mask = mask - masks[j]
            masks.append(mask)

        mask = torch.ones_like(hw_freqs[0]) - torch.stack(masks, dim=0).sum(0)
        masks.append(mask)
    elif mode == "rhombus":
        masks = []
        for i in range(len(rs)):
            vi = 0.5 * rs[i]

            mask = torch.zeros_like(hw_freqs[0])
            flag = (
                ((hw_freqs[0].abs() + hw_freqs[1].abs()) <= vi) & ((hw_freqs[0].abs() + hw_freqs[1].abs()) > vi_1)
                if i
                else ((hw_freqs[0].abs() + hw_freqs[1].abs()) <= vi)
            )
            mask[flag] = 1.0

            masks.append(mask)

            vi_1 = vi

        mask = torch.ones_like(hw_freqs[0]) - torch.stack(masks, dim=0).sum(0)
        masks.append(mask)

    else:
        masks = []
        for i in range(len(rs)):
            vi = 0.5 * rs[i]

            mask = torch.zeros_like(hw_freqs[0])
            flag = (
                ((hw_freqs[0] ** 2 + hw_freqs[1] ** 2) <= vi**2) & ((hw_freqs[0] ** 2 + hw_freqs[1] ** 2) > vi_1**2)
                if i
                else ((hw_freqs[0] ** 2 + hw_freqs[1] ** 2) <= vi**2)
            )
            mask[flag] = 1.0

            masks.append(mask)

            vi_1 = vi

        mask = torch.ones_like(hw_freqs[0]) - torch.stack(masks, dim=0).sum(0)
        masks.append(mask)

    return torch.stack(masks, dim=0)  # [N, H, W]


class OSBlock(nn.Module):
    def __init__(self, shape, num_scales=4):
        super().__init__()
        in_channels = shape[0]

        self.num_scales = num_scales
        mid_channels = in_channels // num_scales

        lightconv3x3 = lambda channels: nn.Sequential(
            nn.Conv2d(channels, channels, 1, 1, 0, bias=False),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True))

        self.conv2 = nn.ModuleList([nn.Sequential(*[lightconv3x3(mid_channels) for _ in range(i + 1)]) for i in range(num_scales)])

        self.conv3 = nn.Conv2d(mid_channels, in_channels, 1, 1, 0, bias=False)

        self.share_attn = nn.Sequential(nn.Conv1d(2, 1, 5, 1, 2), nn.Sigmoid())
        nn.init.zeros_(self.share_attn[-2].bias)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = 0.0
        for i in range(self.num_scales):
            x2_ = self.conv2[i](x1)
            w = self.share_attn(torch.cat([x2_.mean((2, 3)).view(x.size(0), 1, -1), x2_.amax((2, 3)).view(x.size(0), 1, -1)], dim=1)).view(x.size(0), -1, 1, 1)
            x2 = x2 + x2_ * w

        x3 = self.conv3(x2)
        return x3


class HiLo_FM(nn.Module):
    def __init__(self, shape, ratio=0.2):
        super(HiLo_FM, self).__init__()
        self.shape = shape
        self.ratio = ratio

        in_dims, h, w = shape

        self.bn = nn.BatchNorm2d(in_dims)
        nn.init.zeros_(self.bn.weight)
        nn.init.zeros_(self.bn.bias)

        self.hig_os = OSBlock(shape, 4)

        self.conv2 = nn.Sequential(nn.Conv2d(in_dims, 2, 3, 1, 1), nn.Sigmoid())
        nn.init.zeros_(self.conv2[-2].bias)

        self.fft = lambda x: torch.fft.fftshift(torch.fft.rfft2(x, norm="ortho"), dim=(-2))
        self.ifft = lambda x: torch.fft.irfft2(torch.fft.ifftshift(x, dim=(-2)), s=(h, w), norm="ortho")

        mask = _get_masks(h, w, linspaces=ratio, mode="square")[0]
        self.h_start = int(torch.argmax(mask, dim=0)[0].item())
        self.h_crop = int(mask.sum(0)[0].item())
        self.w_crop = int(mask.sum(1).max().item())
        self.register_buffer("low_mask", mask)

        self.low_weights = nn.Parameter(torch.randn(in_dims, self.h_crop, self.w_crop, 2) * 0.02)

    def forward(self, x):
        x = x.to(torch.float32)
        x_fft = self.fft(x)
        x_low = (x_fft * self.low_mask).clone()
        x_low[..., self.h_start : self.h_start + self.h_crop, : self.w_crop] = x_fft[
            ..., self.h_start : self.h_start + self.h_crop, : self.w_crop
        ] * torch.view_as_complex(self.low_weights)

        x_hig = x_fft * (1.0 - self.low_mask)
        x_ = torch.cat([x_low, x_hig], dim=0)
        x_ = self.ifft(x_)

        x_low, x_hig = x_.chunk(2, dim=0)

        x_hig = self.hig_os(x_hig)

        sp_attn = self.conv2(x)
        x_ = x_low * sp_attn[:, :1] + x_hig * sp_attn[:, 1:]

        return x + self.bn(x_)


if __name__ == "__main__":
    # inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    # model = FrequencyDecoupleModule(in_channels=2048)
    # outputs = model(inputs)
    # print(outputs.shape)  # 输出特征图形状

    # inputs_1 = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    # inputs_2 = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    # model = SpatialFrequencyFusionModule(in_channels=2048)
    # outputs = model(inputs_1, inputs_2)
    # print(outputs.shape)  # 输出特征图形状

    inputs_1 = torch.randn(4, 1024, 24, 12)
    hiLo_FM = HiLo_FM([*(1024, 24, 12)], ratio=0.2)  # 假设输入特征图的形状为 (B, C, H, W)
    out = hiLo_FM(inputs_1)
    print(f"shape of out: {out.shape}")  # 输出特征图形状
