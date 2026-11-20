"""Loss contracts for spatial criteria and standard two-argument callables."""
from abc import ABC, abstractmethod

import torch
from torch import nn


class MaskedLoss(nn.Module, ABC):
    """Receive full predictions, targets and boolean validity; return a scalar.

    Implementations must exclude invalid pixels themselves. Predictions are raw
    model outputs (logits for segmentation), not automatically probabilities.
    """

    @abstractmethod
    def forward(self, predictions, targets, valid):
        raise NotImplementedError


def masked_values(predictions, targets, valid):
    """Flatten valid values, broadcasting a single validity channel if needed."""
    if predictions.shape != targets.shape:
        raise ValueError("Pointwise losses require matching prediction/target shapes")
    valid = torch.broadcast_to(valid.bool(), predictions.shape)
    if not valid.any():
        raise ValueError("Loss has no valid pixels")
    return predictions[valid], targets[valid]


class PointwiseLoss(MaskedLoss):
    """Adapt criterion(predictions, targets) to mean loss on valid values only.

    Use a scalar mean-reduced criterion. Module buffers (e.g. positive-class
    weights) remain registered so moving this adapter also moves the criterion.
    """

    def __init__(self, criterion):
        super().__init__()
        if not callable(criterion):
            raise TypeError("loss_fn must be a callable or MaskedLoss")
        self.criterion = criterion

    def forward(self, predictions, targets, valid):
        return self.criterion(*masked_values(predictions, targets, valid))
