"""Colorization generator and PatchGAN discriminator architectures."""
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F


def _norm2d(kind: str, channels: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "group":
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"Unknown normalization {kind!r}; choose batch, instance, group or none")


class ColorizationGenerator(nn.Module, ABC):
    """Consume normalized grayscale [B, C_in, H, W] and output [-1, 1] [B, C_out, H, W]."""

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm: str = "batch", dropout: float = 0.0):
        super().__init__()
        use_bias = norm in {"instance", "none"}
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=use_bias),
            _norm2d(norm, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=use_bias),
            _norm2d(norm, out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetColorizer(ColorizationGenerator):
    """Configurable U-Net colorization generator with bilinear upsampling (no checkerboards)."""

    def __init__(self, in_channels: int = 1, out_channels: int = 2, width: int = 64,
                 depth: int = 4, norm: str = "batch", dropout: float = 0.0):
        super().__init__()
        if depth < 2 or depth > 6:
            raise ValueError("depth must be between 2 and 6")
        if width < 4:
            raise ValueError("width must be at least 4")
        self.in_channels = in_channels
        self.out_channels = out_channels
        channels = [min(width * (2 ** i), width * 8) for i in range(depth)]
        self.encoders = nn.ModuleList()
        prev = in_channels
        for ch in channels:
            self.encoders.append(_ConvBlock(prev, ch, norm=norm))
            prev = ch
        bottleneck_ch = min(channels[-1] * 2, width * 8)
        self.bottleneck = _ConvBlock(channels[-1], bottleneck_ch, norm=norm, dropout=dropout)

        self.decoders = nn.ModuleList()
        prev = bottleneck_ch
        for idx, skip_ch in enumerate(reversed(channels)):
            drop = dropout if idx < 2 else 0.0
            self.decoders.append(_ConvBlock(prev + skip_ch, skip_ch, norm=norm, dropout=drop))
            prev = skip_ch
        self.head = nn.Conv2d(channels[0], out_channels, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        skips = []
        x = images
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, kernel_size=2, ceil_mode=True)
        x = self.bottleneck(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat((x, skip), dim=1))
        return torch.tanh(self.head(x))


class ResNetUNetColorizer(ColorizationGenerator):
    """Pretrained torchvision ResNet encoder with U-Net decoder for semantic colorization.

    Lazily imports torchvision so core CPU workflows run without torchvision installed.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 2, backbone: str = "resnet34",
                 pretrained: bool = True, norm: str = "batch", dropout: float = 0.0):
        super().__init__()
        try:
            from torchvision import models as tv_models
        except ImportError as error:
            raise ImportError(
                "ResNetUNetColorizer requires torchvision. Install it in your cluster environment "
                "or use model name 'unet_color'."
            ) from error
        builders = {
            "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT, (64, 64, 128, 256, 512)),
            "resnet34": (tv_models.resnet34, tv_models.ResNet34_Weights.DEFAULT, (64, 64, 128, 256, 512)),
            "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT, (64, 256, 512, 1024, 2048)),
        }
        if backbone not in builders:
            raise ValueError(f"Unknown ResNet backbone {backbone!r}; choose from {sorted(builders)}")
        builder, default_weights, dims = builders[backbone]
        encoder = builder(weights=default_weights if pretrained else None)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.backbone_name = backbone

        # Adapt conv1 cleanly for 1-channel grayscale while preserving pretrained luminance filters.
        if in_channels == 1:
            old_conv = encoder.conv1
            new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                                 stride=old_conv.stride, padding=old_conv.padding, bias=False)
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            encoder.conv1 = new_conv
        elif in_channels != 3:
            raise ValueError("ResNetUNetColorizer supports 1 or 3 input channels")

        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        c0, c1, c2, c3, c4 = dims
        self.dec4 = _ConvBlock(c4 + c3, 256, norm=norm, dropout=dropout)
        self.dec3 = _ConvBlock(256 + c2, 128, norm=norm, dropout=dropout)
        self.dec2 = _ConvBlock(128 + c1, 64, norm=norm)
        self.dec1 = _ConvBlock(64 + c0, 64, norm=norm)
        self.dec0 = _ConvBlock(64 + in_channels, 32, norm=norm)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

        # Register ImageNet mean/std for internal feature normalization on [-1, 1] inputs.
        if in_channels == 1:
            mean = torch.tensor([0.449]).view(1, 1, 1, 1)
            std = torch.tensor([0.226]).view(1, 1, 1, 1)
        else:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("_imagenet_mean", mean, persistent=False)
        self.register_buffer("_imagenet_std", std, persistent=False)

    def encoder_parameters(self):
        for module in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from module.parameters()

    def set_encoder_trainable(self, trainable: bool):
        for param in self.encoder_parameters():
            param.requires_grad = trainable

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        unit = (images + 1.0) * 0.5
        normalized = (unit - self._imagenet_mean) / self._imagenet_std
        e0 = self.stem(normalized)
        e1 = self.layer1(self.pool(e0))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        x = self.dec4(torch.cat((F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3), dim=1))
        x = self.dec3(torch.cat((F.interpolate(x, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), dim=1))
        x = self.dec2(torch.cat((F.interpolate(x, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), dim=1))
        x = self.dec1(torch.cat((F.interpolate(x, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0), dim=1))
        x = self.dec0(torch.cat((F.interpolate(x, size=images.shape[-2:], mode="bilinear", align_corners=False), images), dim=1))
        return torch.tanh(self.head(x))


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN conditional discriminator (Isola et al., 2017)."""

    def __init__(self, in_channels: int = 4, width: int = 64, layers: int = 3,
                 norm: str = "batch", spectral_norm: bool = False):
        super().__init__()
        if layers < 1 or layers > 5:
            raise ValueError("PatchGAN layers must be between 1 and 5")

        def maybe_sn(conv):
            return nn.utils.spectral_norm(conv) if spectral_norm else conv

        use_bias = norm in {"instance", "none"} or spectral_norm
        blocks = [
            maybe_sn(nn.Conv2d(in_channels, width, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        prev = width
        for i in range(1, layers):
            curr = min(width * (2 ** i), width * 8)
            blocks.append(maybe_sn(nn.Conv2d(prev, curr, kernel_size=4, stride=2, padding=1, bias=use_bias)))
            if not spectral_norm:
                blocks.append(_norm2d(norm, curr))
            blocks.append(nn.LeakyReLU(0.2, inplace=True))
            prev = curr
        curr = min(prev * 2, width * 8)
        blocks.append(maybe_sn(nn.Conv2d(prev, curr, kernel_size=4, stride=1, padding=1, bias=use_bias)))
        if not spectral_norm:
            blocks.append(_norm2d(norm, curr))
        blocks.append(nn.LeakyReLU(0.2, inplace=True))
        blocks.append(maybe_sn(nn.Conv2d(curr, 1, kernel_size=4, stride=1, padding=1)))
        self.net = nn.Sequential(*blocks)

    def forward(self, condition: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        x = condition if image is None else torch.cat((condition, image), dim=1)
        return self.net(x)


COLORIZERS = {
    "unet_color": UNetColorizer,
    "resnet_unet": ResNetUNetColorizer,
}
DISCRIMINATORS = {
    "patchgan": PatchGANDiscriminator,
}


def build_colorizer(name: str, **kwargs) -> ColorizationGenerator:
    if name not in COLORIZERS:
        raise ValueError(f"Unknown colorizer {name!r}; choose from {sorted(COLORIZERS)}")
    return COLORIZERS[name](**kwargs)


def build_discriminator(name: str = "patchgan", **kwargs) -> nn.Module:
    if name not in DISCRIMINATORS:
        raise ValueError(f"Unknown discriminator {name!r}; choose from {sorted(DISCRIMINATORS)}")
    return DISCRIMINATORS[name](**kwargs)
