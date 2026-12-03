"""Composable paired geometry and independent image transformations.

Randomness comes from the caller's torch.Generator, not global worker state.
Register new transforms in SHARED_TRANSFORMS or IMAGE_TRANSFORMS.
"""
from abc import ABC, abstractmethod
import io

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def size_pair(size):
    size = (size, size) if isinstance(size, int) else tuple(size)
    if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("size must be a positive integer or [height, width]")
    return size


def resize(values, size, mode="bilinear"):
    size = size_pair(size)
    if tuple(values.shape[-2:]) == size:
        return values
    kwargs = {"align_corners": False, "antialias": True} if mode == "bilinear" else {}
    out = F.interpolate(values[None].float(), size=size, mode=mode, **kwargs)[0].to(values.dtype)
    # Antialiased bilinear weights can overshoot [0, 1] by ~1e-7 in float32 on pure white/black pixels.
    if out.is_floating_point() and values.numel() and values.min() >= 0 and values.max() <= 1:
        out = out.clamp(0.0, 1.0)
    return out


def resize_valid(valid, size, mode="bilinear"):
    # Bilinear/area weights are nonnegative: require all contributing pixels to
    # be valid, rather than supervising a mixture with nodata-filled image data.
    size = size_pair(size)
    if tuple(valid.shape[-2:]) == size:
        return valid.bool()
    if valid.all():
        return torch.ones((*valid.shape[:-2], *size), dtype=torch.bool, device=valid.device)
    if not valid.any():
        return torch.zeros((*valid.shape[:-2], *size), dtype=torch.bool, device=valid.device)
    return resize(valid.float(), size, mode) >= 1 - 1e-6


def uniform(generator, low, high):
    return low + (high - low) * torch.rand((), generator=generator).item()


class SharedTransform(ABC):
    stochastic = False

    @abstractmethod
    def __call__(self, sample, generator):
        """Transform input, target and validity coherently."""


class ImageTransform(ABC):
    stochastic = False

    @abstractmethod
    def __call__(self, image, valid, generator):
        """Return transformed CHW image and 1HW validity."""

    def validity(self, valid):
        """Spatial transforms override this to allow filtering without imagery."""
        return valid


class Flip(SharedTransform):
    stochastic = True

    def __init__(self, horizontal=0.5, vertical=0.5):
        if not 0 <= horizontal <= 1 or not 0 <= vertical <= 1:
            raise ValueError("Flip probabilities must lie in [0,1]")
        self.horizontal, self.vertical = horizontal, vertical

    def __call__(self, sample, generator):
        for probability, axis in ((self.horizontal, -1), (self.vertical, -2)):
            if uniform(generator, 0, 1) < probability:
                for key in ("input", "target", "valid", "input_valid"):
                    sample[key] = sample[key].flip(axis)
                for key, values in sample.get("spatial_masks", {}).items():
                    sample["spatial_masks"][key] = values.flip(axis)
        return sample


class Rotate90(SharedTransform):
    stochastic = True

    def __call__(self, sample, generator):
        if sample["input"].shape[-2] != sample["input"].shape[-1]:
            raise ValueError("rotate90 requires square samples to preserve batch shapes")
        turns = int(torch.randint(4, (), generator=generator))
        for key in ("input", "target", "valid", "input_valid"):
            sample[key] = torch.rot90(sample[key], turns, (-2, -1))
        for key, values in sample.get("spatial_masks", {}).items():
            sample["spatial_masks"][key] = torch.rot90(values, turns, (-2, -1))
        return sample


class SharedResize(SharedTransform):
    def __init__(self, size):
        self.size = size_pair(size)

    def __call__(self, sample, generator):
        sample["input"] = resize(sample["input"], self.size)
        sample["input_valid"] = resize_valid(sample["input_valid"], self.size)
        target_mode = "nearest" if sample["_segmentation"] else "bilinear"
        sample["target"] = resize(sample["target"], self.size, target_mode)
        sample["valid"] = resize_valid(sample["valid"], self.size, target_mode)
        for key, values in sample.get("spatial_masks", {}).items():
            sample["spatial_masks"][key] = resize(values, self.size, "nearest")
        return sample


class RandomCrop(SharedTransform):
    """Sample a crop containing supervision; use independent crops if unpaired."""
    stochastic = True

    def __init__(self, size):
        self.size = size_pair(size)

    def _origin(self, valid, generator):
        height, width = valid.shape[-2:]
        h, w = self.size
        if h > height or w > width:
            raise ValueError("random_crop is larger than the sample")
        points = valid[0].nonzero()
        if not len(points):
            raise ValueError("Cannot sample a valid crop from an empty validity mask")
        y, x = points[int(torch.randint(len(points), (), generator=generator))].tolist()
        top = int(torch.randint(max(0, y - h + 1), min(y, height - h) + 1, (), generator=generator))
        left = int(torch.randint(max(0, x - w + 1), min(x, width - w) + 1, (), generator=generator))
        return top, left

    def __call__(self, sample, generator):
        target_origin = self._origin(sample["valid"], generator)
        input_origin = target_origin if sample["_paired"] else self._origin(sample["input_valid"], generator)
        h, w = self.size
        for keys, (top, left) in ((("input", "input_valid"), input_origin),
                                  (("target", "valid"), target_origin)):
            for key in keys:
                sample[key] = sample[key][..., top:top + h, left:left + w]
        top, left = target_origin
        for key, values in sample.get("spatial_masks", {}).items():
            sample["spatial_masks"][key] = values[..., top:top + h, left:left + w]
        return sample


class Grayscale(ImageTransform):
    def __init__(self, channels=1):
        if channels not in {1, 3}:
            raise ValueError("Grayscale channels must be 1 or 3")
        self.channels = channels

    def __call__(self, image, valid, generator):
        if image.shape[0] == 3:
            unit = image.numel() > 0 and image.min() >= 0 and image.max() <= 1
            weights = image.new_tensor([0.299, 0.587, 0.114])[:, None, None]
            image = (image * weights).sum(0, keepdim=True)
            if unit:
                image = image.clamp(0.0, 1.0)
        elif image.shape[0] != 1:
            raise ValueError("grayscale requires one or three input bands")
        return image.expand(self.channels, -1, -1).clone(), valid


class FilmGrayscale(ImageTransform):
    """Channel-weighted grayscale simulating historical B&W film spectral sensitivity."""

    def __init__(self, weights=(0.299, 0.587, 0.114), channels=1):
        if channels not in {1, 3}:
            raise ValueError("FilmGrayscale channels must be 1 or 3")
        weights = tuple(float(w) for w in weights)
        if len(weights) != 3 or any(not (0.0 <= w < float("inf")) for w in weights) or sum(weights) <= 0:
            raise ValueError("FilmGrayscale weights must be three finite nonnegative numbers with positive sum")
        total = sum(weights)
        self.weights = tuple(w / total for w in weights)
        self.channels = channels

    def __call__(self, image, valid, generator):
        if image.shape[0] == 3:
            unit = image.numel() > 0 and image.min() >= 0 and image.max() <= 1
            w = image.new_tensor(self.weights)[:, None, None]
            image = (image * w).sum(0, keepdim=True)
            if unit:
                image = image.clamp(0.0, 1.0)
        elif image.shape[0] != 1:
            raise ValueError("film_grayscale requires one or three input bands")
        return image.expand(self.channels, -1, -1).clone(), valid


class ChannelJitter(ImageTransform):
    """Randomly vary per-channel RGB weights before grayscale to model film-stock variation."""
    stochastic = True

    def __init__(self, amount=0.15):
        if not 0.0 <= amount < 1.0:
            raise ValueError("ChannelJitter amount must lie in [0, 1)")
        self.amount = float(amount)

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "channel_jitter")
        if image.shape[0] != 3 or self.amount == 0.0:
            return image, valid
        scales = image.new_tensor([
            uniform(generator, 1.0 - self.amount, 1.0 + self.amount) for _ in range(3)
        ])
        scales = scales / scales.mean().clamp(min=1e-6)
        return (image * scales[:, None, None]).clamp(0.0, 1.0), valid


def _apply_gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return image
    unit = image.numel() > 0 and image.min() >= 0 and image.max() <= 1
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=image.device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / sigma).pow(2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    channels = image.shape[0]
    kx = kernel_1d.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    ky = kernel_1d.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    x = F.pad(image[None].float(), (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kx, groups=channels)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, ky, groups=channels)[0].to(image.dtype)
    return x.clamp(0.0, 1.0) if unit else x


def _apply_jpeg(image: torch.Tensor, quality: int) -> torch.Tensor:
    image = _require_unit_image(image, "jpeg_compression")
    channels = image.shape[0]
    if channels == 1:
        arr = (image[0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        pil = Image.fromarray(arr, mode="L")
    elif channels == 3:
        arr = (image.detach().cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        pil = Image.fromarray(arr, mode="RGB")
    else:
        raise ValueError("JPEG compression requires 1 or 3 channels")
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        out_arr = np.array(decoded, dtype=np.float32) / 255.0
    out = torch.from_numpy(out_arr[None] if out_arr.ndim == 2 else out_arr.transpose(2, 0, 1))
    return out.to(device=image.device, dtype=image.dtype).clamp(0.0, 1.0)


class GaussianBlur(ImageTransform):
    """Deterministic separable Gaussian blur modelling historical lens/film PSF."""

    def __init__(self, sigma=0.8):
        if not 0.0 <= sigma <= 16.0:
            raise ValueError("GaussianBlur sigma must be finite and in [0, 16]")
        self.sigma = float(sigma)

    def __call__(self, image, valid, generator):
        return _apply_gaussian_blur(image, self.sigma), valid


class RandomBlur(ImageTransform):
    """Stochastic Gaussian PSF blur for flight/lens-invariant domain randomization."""
    stochastic = True

    def __init__(self, min_sigma=0.2, max_sigma=1.4):
        if not (0.0 <= min_sigma <= max_sigma <= 16.0):
            raise ValueError("RandomBlur requires 0 <= min_sigma <= max_sigma <= 16")
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)

    def __call__(self, image, valid, generator):
        sigma = uniform(generator, self.min_sigma, self.max_sigma)
        return _apply_gaussian_blur(image, sigma), valid


class JpegCompression(ImageTransform):
    """Deterministic JPEG compression modelling 8x8 DCT blocking artifacts."""

    def __init__(self, quality=65):
        if type(quality) is not int or not 5 <= quality <= 95:
            raise ValueError("JpegCompression quality must be an integer in [5, 95]")
        self.quality = quality

    def __call__(self, image, valid, generator):
        return _apply_jpeg(image, self.quality), valid


class RandomJpeg(ImageTransform):
    """Stochastic JPEG compression quality for robust WMTS/scanned-tile adaptation."""
    stochastic = True

    def __init__(self, min_quality=40, max_quality=90):
        if type(min_quality) is not int or type(max_quality) is not int or not (5 <= min_quality <= max_quality <= 95):
            raise ValueError("RandomJpeg requires integer qualities 5 <= min_quality <= max_quality <= 95")
        self.min_quality = min_quality
        self.max_quality = max_quality

    def __call__(self, image, valid, generator):
        quality = int(torch.randint(self.min_quality, self.max_quality + 1, (), generator=generator).item())
        return _apply_jpeg(image, quality), valid


class RandomTone(ImageTransform):
    """Randomized film characteristic curve: clip(gain * x^gamma + offset, 0, 1).

    Covers both hazy rural 1946 flights (low gain, high offset) and high-contrast
    urban flights (high gain, low offset) without locking to one fixed inverse.
    """
    stochastic = True

    def __init__(self, gamma_range=(0.65, 1.15), gain_range=(0.65, 1.15), offset_range=(0.0, 0.28)):
        def _pair(r, lo, hi, name):
            vals = tuple(float(v) for v in r)
            if len(vals) != 2 or not (lo <= vals[0] <= vals[1] <= hi):
                raise ValueError(f"{name} must be [low, high] within [{lo}, {hi}]")
            return vals

        self.gamma_range = _pair(gamma_range, 0.1, 8.0, "gamma_range")
        self.gain_range = _pair(gain_range, 0.1, 4.0, "gain_range")
        self.offset_range = _pair(offset_range, -0.5, 0.5, "offset_range")

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "random_tone")
        gamma = uniform(generator, *self.gamma_range)
        gain = uniform(generator, *self.gain_range)
        offset = uniform(generator, *self.offset_range)
        return (image.pow(gamma) * gain + offset).clamp(0.0, 1.0), valid


class RandomNoise(ImageTransform):
    """Stochastic Gaussian film-grain noise with per-sample standard deviation."""
    stochastic = True

    def __init__(self, min_std=0.01, max_std=0.05):
        if not (0.0 <= min_std <= max_std < float("inf")):
            raise ValueError("RandomNoise requires finite 0 <= min_std <= max_std")
        self.min_std = float(min_std)
        self.max_std = float(max_std)

    def __call__(self, image, valid, generator):
        std = uniform(generator, self.min_std, self.max_std)
        return (image + torch.randn(image.shape, generator=generator, device=image.device, dtype=image.dtype) * std).clamp(0.0, 1.0), valid


class Downscale(ImageTransform):
    def __init__(self, factor=4, restore_size=False, mode="area"):
        if type(factor) is not int or factor < 2:
            raise ValueError("Downscale factor must be an integer >= 2")
        if mode not in {"area", "bilinear", "nearest"}:
            raise ValueError("Downscale mode must be area, bilinear or nearest")
        self.factor, self.restore_size, self.mode = factor, restore_size, mode

    def __call__(self, image, valid, generator):
        original = image.shape[-2:]
        if any(v % self.factor for v in original):
            raise ValueError("Image dimensions must be divisible by downscale factor")
        small = tuple(v // self.factor for v in original)
        image, valid = resize(image, small, self.mode), resize_valid(valid, small, self.mode)
        if self.restore_size:
            image, valid = resize(image, original), resize_valid(valid, original)
        return image, valid

    def validity(self, valid):
        original = valid.shape[-2:]
        if any(v % self.factor for v in original):
            raise ValueError("Image dimensions must be divisible by downscale factor")
        valid = resize_valid(valid, tuple(v // self.factor for v in original), self.mode)
        return resize_valid(valid, original) if self.restore_size else valid


class ImageResize(ImageTransform):
    def __init__(self, size):
        self.size = size_pair(size)

    def __call__(self, image, valid, generator):
        return resize(image, self.size), resize_valid(valid, self.size)

    def validity(self, valid):
        return resize_valid(valid, self.size)


class ColorJitter(ImageTransform):
    stochastic = True

    def __init__(self, brightness=0, contrast=0, saturation=0):
        self.magnitudes = (brightness, contrast, saturation)
        if any(not 0 <= m < float("inf") for m in self.magnitudes):
            raise ValueError("Jitter magnitudes must be finite and nonnegative")

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "color_jitter")
        for operation in torch.randperm(3, generator=generator).tolist():
            amount = self.magnitudes[operation]
            factor = uniform(generator, max(0, 1 - amount), 1 + amount)
            if operation == 0:
                image = image * factor
            elif operation == 1:
                image = (image - image.mean()) * factor + image.mean()
            elif image.shape[0] == 3:
                gray, _ = Grayscale()(image, valid, generator)
                image = (image - gray) * factor + gray
            image = image.clamp(0, 1)
        return image, valid


def _require_unit_image(image, name):
    eps = 1e-5
    if not torch.isfinite(image).all() or image.min() < -eps or image.max() > 1 + eps:
        raise ValueError(f"Apply {name} before normalize, to finite values in [0,1]")
    return image.clamp(0.0, 1.0)


class Brightness(ImageTransform):
    """Deterministic brightness multiplier; zero is black, one is unchanged."""
    def __init__(self, factor=1):
        if not 0 <= factor <= 64:
            raise ValueError("Brightness factor must be finite and in [0,64]")
        self.factor = factor

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "brightness")
        return (image * self.factor).clamp(0, 1), valid


class Contrast(ImageTransform):
    """Adjust contrast around the mean luminance of valid image pixels."""
    def __init__(self, factor=1):
        if not 0 <= factor <= 64:
            raise ValueError("Contrast factor must be finite and in [0,64]")
        self.factor = factor

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "contrast")
        if self.factor == 1:
            return image, valid
        luminance, _ = Grayscale()(image, valid, generator)
        mean = luminance[valid].mean() if valid.any() else image.new_zeros(())
        return ((image - mean) * self.factor + mean).clamp(0, 1), valid


class Exposure(ImageTransform):
    """Change exposure by photographic stops: one stop doubles intensity."""
    def __init__(self, stops=0):
        if not -16 <= stops <= 16:
            raise ValueError("Exposure stops must be finite and between -16 and 16")
        self.stops = stops

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "exposure")
        return (image * 2 ** self.stops).clamp(0, 1), valid


class Gain(ImageTransform):
    """Linear intensity gain and additive offset, followed by clipping."""
    def __init__(self, factor=1, offset=0):
        if not 0 <= factor <= 64 or not -1 <= offset <= 1:
            raise ValueError("Gain needs a finite factor in [0,64] and offset in [-1,1]")
        self.factor, self.offset = factor, offset

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "gain")
        return (image * self.factor + self.offset).clamp(0, 1), valid


class Gamma(ImageTransform):
    """Power-law tone curve; gamma below one brightens midtones."""
    def __init__(self, gamma=1):
        if not 0 < gamma <= 8:
            raise ValueError("Gamma must be finite and in (0,8]")
        self.gamma = gamma

    def __call__(self, image, valid, generator):
        image = _require_unit_image(image, "gamma")
        return image.pow(self.gamma), valid


class GaussianNoise(ImageTransform):
    stochastic = True

    def __init__(self, std=0.02):
        if not 0 <= std < float("inf"):
            raise ValueError("Noise std must be finite and nonnegative")
        self.std = std

    def __call__(self, image, valid, generator):
        return (image + torch.randn(image.shape, generator=generator) * self.std).clamp(0, 1), valid


class Normalize(ImageTransform):
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).reshape(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).reshape(-1, 1, 1)
        if self.mean.shape != self.std.shape or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or not (self.std > 0).all():
            raise ValueError("Normalization needs matching finite mean/std and positive std")

    def __call__(self, image, valid, generator):
        if self.mean.shape[0] not in {1, image.shape[0]}:
            raise ValueError("Normalization channels differ from image channels")
        return (image - self.mean) / self.std, valid


SHARED_TRANSFORMS = {"flip": Flip, "rotate90": Rotate90, "resize": SharedResize, "random_crop": RandomCrop}
IMAGE_TRANSFORMS = {"grayscale": Grayscale, "film_grayscale": FilmGrayscale,
                    "channel_jitter": ChannelJitter, "gaussian_blur": GaussianBlur,
                    "random_blur": RandomBlur, "jpeg_compression": JpegCompression,
                    "random_jpeg": RandomJpeg, "random_tone": RandomTone,
                    "random_noise": RandomNoise,
                    "downscale": Downscale, "resize": ImageResize,
                    "color_jitter": ColorJitter, "brightness": Brightness, "contrast": Contrast,
                    "exposure": Exposure, "gain": Gain, "gamma": Gamma,
                    "gaussian_noise": GaussianNoise, "normalize": Normalize}


def build_transforms(specifications, shared=False, training=True):
    registry = SHARED_TRANSFORMS if shared else IMAGE_TRANSFORMS
    transforms = []
    for specification in specifications:
        options = dict(specification)
        name = options.pop("name")
        if name not in registry:
            raise ValueError(f"Unknown transform {name!r}; choose from {sorted(registry)}")
        constructor = registry[name]
        train_only = options.pop("train_only", constructor.stochastic)
        if training or not train_only:
            transforms.append(constructor(**options))
    return transforms
