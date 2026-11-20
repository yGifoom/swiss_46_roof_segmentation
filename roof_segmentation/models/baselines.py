import torch
from torch import nn
from torch.nn import functional as F

from .base import SegmentationModel


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class TinyFCN(SegmentationModel):
    """Fast baseline for checking data and experiments."""

    def __init__(self, in_channels: int = 1, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(block(in_channels, width), nn.Conv2d(width, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


class UNet(SegmentationModel):
    """Compact two-level U-Net; interpolation also handles odd input sizes."""

    def __init__(self, in_channels: int = 1, width: int = 16):
        super().__init__()
        self.enc1 = block(in_channels, width)
        self.enc2 = block(width, width * 2)
        self.bridge = block(width * 2, width * 4)
        self.dec2 = block(width * 6, width * 2)
        self.dec1 = block(width * 3, width)
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(images)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        x = self.bridge(F.max_pool2d(e2, 2))
        x = self.dec2(torch.cat((F.interpolate(x, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), 1))
        x = self.dec1(torch.cat((F.interpolate(x, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), 1))
        return self.head(x)
