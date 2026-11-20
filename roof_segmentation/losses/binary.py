"""Binary segmentation losses operating on logits and trusted target pixels."""
import math

import torch
from torch import nn

from .base import MaskedLoss, PointwiseLoss, masked_values


class BinaryCrossEntropyLoss(PointwiseLoss):
    def __init__(self, pos_weight=None):
        if pos_weight is not None:
            pos_weight = torch.as_tensor(pos_weight, dtype=torch.float32)
            if pos_weight.numel() != 1 or not torch.isfinite(pos_weight).all() or not (pos_weight > 0).all():
                raise ValueError("Binary pos_weight must be one positive finite value")
        super().__init__(nn.BCEWithLogitsLoss(pos_weight=pos_weight))


class DiceLoss(MaskedLoss):
    """Soft Dice over all valid pixels in the batch, with internal sigmoid."""

    def __init__(self, smooth=1.0):
        super().__init__()
        if not math.isfinite(smooth) or smooth <= 0:
            raise ValueError("Dice smooth must be positive and finite")
        self.smooth = smooth

    def forward(self, predictions, targets, valid):
        predictions, targets = masked_values(predictions, targets, valid)
        probabilities = predictions.sigmoid()
        intersection = (probabilities * targets).sum()
        return 1 - (2 * intersection + self.smooth) / (probabilities.sum() + targets.sum() + self.smooth)


class BCEDiceLoss(MaskedLoss):
    """Weighted sum of mean BCE and batch soft Dice."""

    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1.0, pos_weight=None):
        super().__init__()
        if (not all(math.isfinite(w) and w >= 0 for w in (bce_weight, dice_weight))
                or bce_weight + dice_weight == 0):
            raise ValueError("Loss weights must be finite, nonnegative and not both zero")
        self.bce_weight, self.dice_weight = bce_weight, dice_weight
        self.bce = BinaryCrossEntropyLoss(pos_weight)
        self.dice = DiceLoss(smooth)

    def forward(self, predictions, targets, valid):
        return (self.bce_weight * self.bce(predictions, targets, valid)
                + self.dice_weight * self.dice(predictions, targets, valid))
