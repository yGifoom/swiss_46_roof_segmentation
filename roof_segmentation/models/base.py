from abc import ABC, abstractmethod

import torch
from torch import nn


class SegmentationModel(nn.Module, ABC):
    """Models consume float [B,C,H,W] and return raw logits [B,1,H,W]."""

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return logits at the input spatial resolution; do not apply sigmoid."""
        raise NotImplementedError

    @torch.no_grad()
    def predict_proba(self, images: torch.Tensor) -> torch.Tensor:
        """Calculate probabilities over model output logits"""
        return self(images).sigmoid()
