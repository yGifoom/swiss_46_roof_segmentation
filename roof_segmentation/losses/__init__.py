"""Selectable losses and adapters for custom criteria."""
from .base import MaskedLoss, PointwiseLoss
from .binary import BCEDiceLoss, BinaryCrossEntropyLoss, DiceLoss

LOSSES = {"bce": BinaryCrossEntropyLoss, "dice": DiceLoss, "bce_dice": BCEDiceLoss}


def build_loss(name="bce", **kwargs) -> MaskedLoss:
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; choose from {sorted(LOSSES)}")
    return LOSSES[name](**kwargs)


__all__ = ["MaskedLoss", "PointwiseLoss", "BinaryCrossEntropyLoss", "DiceLoss",
           "BCEDiceLoss", "LOSSES", "build_loss"]
