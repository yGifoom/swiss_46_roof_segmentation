from .base import SegmentationModel
from .baselines import TinyFCN, UNet, UNetBN

MODELS = {"tiny_fcn": TinyFCN, "unet": UNet, "unet_bn": UNetBN}


def build_model(name: str, **kwargs) -> SegmentationModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)
