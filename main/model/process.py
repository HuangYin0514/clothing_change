import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def __init__(self, channels, reduction=4, eps=1e-6):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.norm_s = nn.GroupNorm(1, channels)
        self.norm_f = nn.GroupNorm(1, channels)

        # 1. 频率结构引导的空间仿射调制生成器 (生成 gamma 和 beta)
        # 物理意义：用纯净的频域轮廓先验动态校准空间特征响应
        self.film_generator = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels * 2, kernel_size=1, bias=False),
        )

        # 2. 多尺度局部-全局几何协同精炼 (捕获局部五官与全局体型比例)
        mid_channels = channels // 2
        self.branch_local = nn.Sequential(
            nn.Conv2d(channels * 2, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=mid_channels, bias=False),
        )
        self.branch_global = nn.Sequential(
            nn.Conv2d(channels * 2, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=3, dilation=3, groups=mid_channels, bias=False),
        )

        # 3. 通道重标定与残差输出
        self.fusion_proj = nn.Sequential(nn.Conv2d(channels, channels, kernel_size=1, bias=False), nn.BatchNorm2d(channels))
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, f_spa, f_freq):
        B, C, H, W = f_spa.shape
        s_norm = self.norm_s(f_spa)
        f_norm = self.norm_f(f_freq)

        # -----------------------------------------------------------------
        # Step 1: 通道级正交投影去冗余 (Orthogonal Projection)
        # 剥离空间特征中与频域重叠的成分，仅保留空间域独有的互补语义
        # -----------------------------------------------------------------
        # 沿通道维度计算内积与范数平方 -> [B, 1, H, W]
        dot_product = torch.sum(s_norm * f_norm, dim=1, keepdim=True)
        freq_norm_sq = torch.sum(f_norm * f_norm, dim=1, keepdim=True) + self.eps
        proj = (dot_product / freq_norm_sq) * f_norm
        s_orth = s_norm - proj  # 严格正交于 f_norm 的空间互补特征

        # -----------------------------------------------------------------
        # Step 2: 频域结构引导的仿射调制 (Spectral-Guided FiLM)
        # -----------------------------------------------------------------
        film_params = self.film_generator(f_norm)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        # 使用 tanh 约束调制幅度在 (-1, 1) 之间，防止训练初期数值爆炸
        s_modulated = (1.0 + torch.tanh(gamma)) * s_orth + beta

        # -----------------------------------------------------------------
        # Step 3: 多尺度局部-全局几何协同融合
        # -----------------------------------------------------------------
        joint_feat = torch.cat([s_modulated, f_norm], dim=1)  # [B, 2C, H, W]
        feat_local = self.branch_local(joint_feat)
        feat_global = self.branch_global(joint_feat)

        out = self.fusion_proj(torch.cat([feat_local, feat_global], dim=1))

        # 保留原始空间与频域基础信号，叠加自适应调制增量
        return f_spa + f_freq + self.alpha * out


if __name__ == "__main__":
    inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    model = FrequencyDecoupleModule(in_channels=2048)
    outputs = model(inputs)
    print(outputs.shape)  # 输出特征图形状

    inputs_1 = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    inputs_2 = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    model = SpatialFrequencyFusionModule(channels=2048)
    outputs = model(inputs_1, inputs_2)
    print(outputs.shape)  # 输出特征图形状

    # inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    # pids = torch.tensor([0, 1])  # 模拟行人ID
    # outputs = SpectraltLoss()(inputs, pids)
    # print(outputs)  # 输出特征图形状
