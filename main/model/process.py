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


class FrequencyDecoupleModule(nn.Module):

    def __init__(self, in_channels, reduction=4):
        super().__init__()
        self.in_channels = in_channels

        self.norm = LayerNorm2d(in_channels)

        # 处理频域中通道特征信息
        self.process_channel = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 1, 1, 0),
        )

        # 处理频域中空间特征信息
        self.spatial_pool = nn.Sequential(
            *[
                ChannelPool(),
                nn.Conv2d(2, 1, 3, 1, 1),
            ]
        )
        self.process_spatial = nn.Sequential(
            nn.Conv2d(1, 1, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(1, 1, 1, 1, 0),
        )

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.norm(x)

        # 分支1：处理频域中通道特征信息
        x_fft = torch.fft.rfft2(x, dim=(-2, -1), norm="ortho")
        amplitude = torch.abs(x_fft)
        phase = torch.angle(x_fft)
        amplitude_channel = self.process_channel(amplitude)
        x_fft_new = torch.polar(amplitude_channel, phase)
        out_1 = torch.fft.irfft2(x_fft_new, s=(H, W), dim=(-2, -1), norm="ortho")

        # 分支2：处理频域中空间特征信息
        x_pool = self.spatial_pool(x)  # [b,1,h,w]
        x_pool_fft = torch.fft.rfft2(x_pool, dim=(-2, -1), norm="ortho")
        x_pool_fft_amp = torch.abs(x_pool_fft)
        x_pool_fft_pha = torch.angle(x_pool_fft)
        x_pool_fft_amp_spa = self.process_spatial(x_pool_fft_amp)
        x_pool_fft_new = torch.polar(x_pool_fft_amp_spa, x_pool_fft_pha)
        out_2 = torch.fft.irfft2(x_pool_fft_new, s=(H, W), dim=(-2, -1), norm="ortho")

        return x + self.gamma * (out_1 * out_2)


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


class SpatialFrequencyLocalAlignment(nn.Module):
    """
    Spatial-Frequency Local Alignment via 2D-DWT (SFLA)
    对应痛点二：解决传统全局频域变换丢失空间位置信息的问题
    """

    def __init__(self, in_channels):
        super(SpatialFrequencyLocalAlignment, self).__init__()
        self.dwt = DWT2D()

        # 融合小波 4 个子带的卷积映射 (LL, LH, HL, HH 拼接后维度为 4*C)
        self.subband_conv = nn.Conv2d(in_channels * 4, in_channels, kernel_size=1)

        # 空-频交叉注意力组件
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x_spatial):
        B, C, H, W = x_spatial.shape

        # 1. 2D 小波分解，获得兼具空-频局域性的子带
        LL, LH, HL, HH = self.dwt(x_spatial)
        wavelet_subbands = torch.cat([LL, LH, HL, HH], dim=1)  # [B, 4C, H/2, W/2]
        freq_feat = self.subband_conv(wavelet_subbands)  # [B, C, H/2, W/2]

        # 2. 将空间特征下采样对齐尺寸
        spatial_down = F.interpolate(x_spatial, size=(H // 2, W // 2), mode="nearest")

        # 3. 空间-频域交叉注意力计算
        proj_query = self.query_conv(spatial_down).view(B, -1, (H // 2) * (W // 2)).permute(0, 2, 1)  # [B, N, C']
        proj_key = self.key_conv(freq_feat).view(B, -1, (H // 2) * (W // 2))  # [B, C', N]
        energy = torch.bmm(proj_query, proj_key)  # [B, N, N]
        attention = F.softmax(energy, dim=-1)

        proj_value = self.value_conv(freq_feat).view(B, -1, (H // 2) * (W // 2))  # [B, C, N]
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(B, C, H // 2, W // 2)

        # 4. 残差连接与尺寸还原
        aligned_feat = x_spatial + self.gamma * F.interpolate(out, size=(H, W), mode="nearest")
        return aligned_feat


class SpectraltLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, feat, pids):
        """
        feat: [B, C, H, W]
        pids: [B] (行人ID)
        """
        fft_x = torch.fft.rfft2(feat, dim=(-2, -1), norm="ortho")
        phase = torch.angle(fft_x)

        B = phase.shape[0]
        p_flat = phase.view(B, -1)

        # 构建 Pairwise 行人标签矩阵
        pid_eq = pids.unsqueeze(1) == pids.unsqueeze(0)

        # 1. 跨衣物相位相干性损失 (Phase Consistency Loss)
        phase_sim = F.cosine_similarity(p_flat.unsqueeze(1), p_flat.unsqueeze(0), dim=2)
        loss_phase = (1.0 - phase_sim)[pid_eq].mean()

        total_spectral_loss = loss_phase
        return total_spectral_loss


if __name__ == "__main__":
    inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    model = FrequencyDecoupleModule(in_channels=2048)
    outputs = model(inputs)
    print(outputs.shape)  # 输出特征图形状

    # inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    # model = SpatialFrequencyLocalAlignment(in_channels=2048)
    # outputs = model(inputs)
    # print(outputs.shape)  # 输出特征图形状

    # inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    # pids = torch.tensor([0, 1])  # 模拟行人ID
    # outputs = SpectraltLoss()(inputs, pids)
    # print(outputs)  # 输出特征图形状
