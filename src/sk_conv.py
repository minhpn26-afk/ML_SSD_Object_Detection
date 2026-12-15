from typing import Optional
import torch
import torch.nn as nn


class SKConv(nn.Module):
    """Selective Kernel Convolution (Split -> Fuse -> Select) - arXiv:1903.06586."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        M: int = 2,
        G: int = 32,
        r: int = 16,
        L: int = 32,
    ) -> None:
        super().__init__()
        d = max(in_channels // r, L)
        self.M = M
        self.out_channels = out_channels

        groups = min(G, in_channels, out_channels)
        while in_channels % groups != 0 or out_channels % groups != 0:
            groups -= 1

        self.convs = nn.ModuleList()
        for i in range(M):
            dilation = 1 + i
            padding = dilation
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        groups=groups,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(out_channels, d, kernel_size=1, bias=False),
            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True),
        )
        self.fcs = nn.ModuleList(
            [nn.Conv2d(d, out_channels, kernel_size=1, bias=True) for _ in range(M)]
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        feats = [conv(x) for conv in self.convs]
        feats_stack = torch.stack(feats, dim=1)

        U = torch.sum(feats_stack, dim=1)
        s = self.gap(U)
        z = self.fc(s)

        attention_vectors = torch.cat([fc(z) for fc in self.fcs], dim=1)
        attention_vectors = attention_vectors.view(batch_size, self.M, self.out_channels, 1, 1)
        attention_vectors = self.softmax(attention_vectors)

        return torch.sum(feats_stack * attention_vectors, dim=1)


class SKResidualBlock(nn.Module):
    """Residual block tích hợp SKConv (1x1 -> SKConv -> 1x1)."""

    def __init__(self, channels: int, mid_channels: Optional[int] = None) -> None:
        super().__init__()
        mid = mid_channels or channels // 2
        self.block = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            SKConv(mid, mid, stride=1, M=2, G=32, r=16, L=32),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))
