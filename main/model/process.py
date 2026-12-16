import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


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


class FADE(nn.Module):
    def __init__(self, shape, N, P=2):
        super().__init__()

        in_dims, h, w = shape
        self.N = N
        self.P = P

        self.fft = lambda x: torch.fft.fftshift(torch.fft.rfft2(x, norm="ortho"), dim=(-2))
        self.ifft = lambda x: torch.fft.irfft2(torch.fft.ifftshift(x, dim=(-2)), s=(h, w), norm="ortho")

        self.register_buffer("masks", _get_masks(h, w, N, mode="square"))

        self.ws = nn.Sequential(nn.Conv2d(in_dims, P, 1, 1, 0), nn.Sigmoid())

        self.bns = nn.ModuleList([nn.BatchNorm2d(in_dims) for _ in range(P)])

    def forward(self, x):
        x = x.to(torch.float32)
        x_fft = self.fft(x)
        x_amp, x_pha = x_fft.abs(), torch.angle(x_fft + 1e-6)
        b, c, h, w = x_amp.shape

        ws = []
        x_amps = []
        for i in range(self.masks.shape[0]):
            x_amps.append(x_amp * self.masks[i])
            n = self.masks[i].sum()
            ws.append(torch.sum(x_amps[-1], dim=(2, 3)) / n)
        x_amps = torch.stack(x_amps, dim=2).unsqueeze(0)  # 1,B,C,N,H,W
        ws = torch.stack(ws, dim=2).unsqueeze(3)  # B,C,N,1
        ws = self.ws(ws).unsqueeze(4).unsqueeze(2).transpose(0, 1)  # P,B,1,N,1,1
        x_amp = (x_amps * ws).sum(3)  # P,B,C,H,W
        x_ = self.ifft(torch.polar(x_amp.view(self.P * b, c, h, w), x_pha.repeat(self.P, 1, 1, 1)))

        return [self.bns[i](xi) for i, xi in enumerate(x_.chunk(self.P, dim=0))]


if __name__ == "__main__":
    inputs = torch.randn(2, 2048, 16, 8)  # 模拟输入特征图
    model = FrequencyDecoupleModule(in_channels=2048)
    outputs = model(inputs)
    print(outputs.shape)  # 输出特征图形状
