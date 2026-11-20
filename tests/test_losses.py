import pytest
import torch
from torch.nn import functional as F

from roof_segmentation.losses import BCEDiceLoss, DiceLoss, PointwiseLoss, build_loss


@pytest.mark.parametrize("name", ["bce", "dice", "bce_dice"])
def test_losses_ignore_invalid_values_and_backpropagate(name):
    predictions = torch.tensor([[[[0., 1., float("nan")]]]], requires_grad=True)
    targets = torch.tensor([[[[1., 0., float("nan")]]]])
    valid = torch.tensor([[[[True, True, False]]]])
    criterion = build_loss(name)
    loss = criterion(predictions, targets, valid)
    reference = criterion(predictions[..., :2], targets[..., :2], valid[..., :2])
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert torch.equal(loss, reference)
    loss.backward()
    assert torch.isfinite(predictions.grad).all()
    assert predictions.grad[..., 2].item() == 0


def test_bce_positive_weight_and_buffers():
    predictions, targets = torch.tensor([0., 2.]), torch.tensor([1., 0.])
    criterion = build_loss("bce", pos_weight=3.)
    loss = criterion(predictions, targets, torch.ones(2, dtype=torch.bool))
    expected = F.binary_cross_entropy_with_logits(predictions, targets, pos_weight=torch.tensor(3.))
    assert torch.allclose(loss, expected)
    assert dict(criterion.named_buffers())["criterion.pos_weight"].item() == 3.


def test_dice_perfect_incorrect_and_empty_foreground():
    targets = torch.tensor([0., 1.])
    valid = torch.ones(2, dtype=torch.bool)
    criterion = DiceLoss(smooth=1e-6)
    assert criterion(torch.tensor([-30., 30.]), targets, valid).item() == pytest.approx(0., abs=1e-6)
    assert criterion(torch.tensor([30., -30.]), targets, valid).item() > 0.99
    assert torch.isfinite(criterion(torch.tensor([-30., -30.]), torch.zeros(2), valid))


def test_weighted_bce_dice_combination():
    predictions, targets = torch.tensor([0., 2.]), torch.tensor([1., 0.])
    valid = torch.ones(2, dtype=torch.bool)
    criterion = BCEDiceLoss(bce_weight=0.25, dice_weight=0.75, smooth=0.5)
    expected = (0.25 * build_loss("bce")(predictions, targets, valid)
                + 0.75 * build_loss("dice", smooth=0.5)(predictions, targets, valid))
    assert torch.equal(criterion(predictions, targets, valid), expected)


def test_pointwise_adapter_broadcasts_image_validity_across_channels():
    predictions = torch.tensor([[[[1., float("nan")]], [[3., float("nan")]], [[5., float("nan")]]]])
    targets = torch.zeros_like(predictions)
    valid = torch.tensor([[[[True, False]]]])
    assert PointwiseLoss(torch.nn.L1Loss())(predictions, targets, valid).item() == 3.


@pytest.mark.parametrize("name, kwargs", [
    ("unknown", {}), ("dice", {"smooth": 0}), ("bce", {"pos_weight": -1}),
    ("bce", {"pos_weight": float("nan")}), ("bce_dice", {"bce_weight": -1}),
    ("bce_dice", {"bce_weight": 0, "dice_weight": 0}),
])
def test_invalid_loss_configuration_is_rejected(name, kwargs):
    with pytest.raises(ValueError):
        build_loss(name, **kwargs)


def test_losses_reject_no_supervision():
    with pytest.raises(ValueError, match="no valid pixels"):
        build_loss()(torch.zeros(2), torch.zeros(2), torch.zeros(2, dtype=torch.bool))
