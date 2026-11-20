from .base import SegmentationModel
from .baselines import TinyFCN, UNet

MODELS = {"tiny_fcn": TinyFCN, "unet": UNet}


def build_model(name: str, **kwargs) -> SegmentationModel:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)
