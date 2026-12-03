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


import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialFrequencyFusionModule(nn.Module):
    """
    双向空频交叉注意力与像素级自适应门控融合模块 (BCDGA)
    输入:
        f_spa: 空间域分支特征 [B, C, H, W]
        f_freq: 频域过滤后重构的特征 [B, C, H, W]
    输出:
        f_fused: 融合后的衣着无关身份特征 [B, C, H, W]
    """

    def __init__(self, channels, reduction=4, num_heads=4, sr_ratio=2):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = (channels // reduction) // num_heads
        self.inner_dim = self.head_dim * num_heads
        self.scale = self.head_dim**-0.5

        self.norm_s = nn.GroupNorm(1, channels)
        self.norm_f = nn.GroupNorm(1, channels)

        # 空间域 -> 频域 交叉注意力投影
        # self.q_s = nn.Conv2d(channels, self.inner_dim, kernel_size=1, bias=False)
        # self.kv_f = nn.Conv2d(channels, self.inner_dim * 2, kernel_size=1, bias=False)
        # self.proj_s = nn.Conv2d(self.inner_dim, channels, kernel_size=1, bias=False)

        # 频域 -> 空间域 交叉注意力投影
        self.q_f = nn.Conv2d(channels, self.inner_dim, kernel_size=1, bias=False)
        self.kv_s = nn.Conv2d(channels, self.inner_dim * 2, kernel_size=1, bias=False)
        self.proj_f = nn.Conv2d(self.inner_dim, channels, kernel_size=1, bias=False)

        # 空间降采样层（降低 K, V 序列长度，大幅节省显存并提取区域级上下文）
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr_s = nn.Conv2d(channels, channels, kernel_size=sr_ratio, stride=sr_ratio, groups=channels, bias=False)
            # self.sr_f = nn.Conv2d(channels, channels, kernel_size=sr_ratio, stride=sr_ratio, groups=channels, bias=False)

        # 像素级自适应门控网络（生成 [0, 1] 置信度权重，动态平衡空频贡献）
        # self.pixel_gate = nn.Sequential(
        #     nn.Conv2d(channels * 2, channels // reduction, kernel_size=3, padding=1, bias=False),
        #     nn.GELU(),
        #     nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False),
        #     nn.Sigmoid(),
        # )

        # 输出平滑精炼层
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )

    def _cross_attention(self, q_feat, kv_feat, q_proj, kv_proj, out_proj, sr_layer=None):
        B, C, H, W = q_feat.shape
        N_q = H * W

        # 生成 Query: [B, heads, N_q, head_dim]
        q = q_proj(q_feat).reshape(B, self.num_heads, self.head_dim, N_q).transpose(-2, -1)

        # 对 KV 进行空间降采样以提取区域上下文并降低复杂度
        if sr_layer is not None and H >= self.sr_ratio and W >= self.sr_ratio:
            kv_feat = sr_layer(kv_feat)
        _, _, H_kv, W_kv = kv_feat.shape
        N_kv = H_kv * W_kv

        # 生成 Key, Value: [B, heads, N_kv, head_dim]
        kv = kv_proj(kv_feat).reshape(B, 2, self.num_heads, self.head_dim, N_kv)
        k = kv[:, 0].transpose(-2, -1)
        v = kv[:, 1].transpose(-2, -1)

        # Scaled Dot-Product Cross-Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        # 聚合特征并还原为 2D 特征图 [B, C, H, W]
        out = (attn @ v).transpose(-2, -1).reshape(B, self.inner_dim, H, W)
        return out_proj(out)

    def forward(self, f_spa, f_freq):
        s_norm = self.norm_s(f_spa)
        f_norm = self.norm_f(f_freq)

        # 1. 双向跨域交互
        # 频域结构作为 K, V，修正空间域中的衣着偏置
        # delta_s = self._cross_attention(s_norm, f_norm, self.q_s, self.kv_f, self.proj_s, sr_layer=self.sr_f if self.sr_ratio > 1 else None)
        # f_s_refined = f_spa + delta_s

        # 空间语义作为 K, V，锚定频域高频边缘的身体部位归属
        delta_f = self._cross_attention(f_norm, s_norm, self.q_f, self.kv_s, self.proj_f, sr_layer=self.sr_s if self.sr_ratio > 1 else None)
        f_f_refined = f_freq + delta_f

        # 2. 像素级自适应门控融合（在衣服区域倾向 f_f_refined，在头部/关节倾向 f_s_refined）
        # gate = self.pixel_gate(torch.cat([f_s_refined, f_f_refined], dim=1))
        # f_fused = gate * f_s_refined + (1.0 - gate) * f_f_refined

        # f_fused + self.out_conv(f_fused)

        return f_f_refined + self.out_conv(f_f_refined)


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
