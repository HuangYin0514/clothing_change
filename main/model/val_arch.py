import torch
import torch.nn as nn
from einops import rearrange


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head**-0.5
        self.attend = nn.Softmax(dim=-1)

        # 双分支各自的层归一化
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # 分别为x1、x2生成 Q、K、V 三组投影
        self.to_qkv1 = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_qkv2 = nn.Linear(dim, inner_dim * 3, bias=False)

        # 拼接两路注意力结果后，投影回原始通道维度
        self.to_out = nn.Linear(inner_dim * 2, dim, bias=False)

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


if __name__ == "__main__":
    # 测试：双输入特征图，形状均为 (B, C, H, W)
    x1 = torch.randn(4, 64, 14, 14)
    x2 = torch.randn(4, 64, 14, 14)

    fusion_module = CrossAttentionFusion(dim=64, heads=12, dim_head=64)
    fused_out = fusion_module(x1, x2)

    print(f"融合后特征形状: {fused_out.shape}")
    # 输出: 融合后特征形状: torch.Size([4, 64, 14, 14])
