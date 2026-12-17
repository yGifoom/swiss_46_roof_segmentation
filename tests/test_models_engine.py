import json

import pytest
import torch

from roof_segmentation.engine import run_epoch, save_checkpoint
from roof_segmentation.models import SegmentationModel, build_model
from roof_segmentation.losses import MaskedLoss
from roof_segmentation.data import make_loader, read_manifest

torch.set_num_threads(1)


@pytest.mark.parametrize("name", ["tiny_fcn", "unet", "unet_bn"])
@pytest.mark.parametrize("channels", [1, 3])
def test_models_preserve_resolution_and_backpropagate(name, channels):
    model = build_model(name, in_channels=channels, width=4)
    images = torch.rand(2, channels, 17, 19)
    logits = model(images)
    assert logits.shape == (2, 1, 17, 19)
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_base_is_abstract():
    with pytest.raises(TypeError):
        SegmentationModel()


def test_metrics_ignore_unknown_pixels():
    class Identity(SegmentationModel):
        def forward(self, images):
            return images

    batch = {"image": torch.tensor([[[[10., -10., 10., 10.]]]]),
             "mask": torch.tensor([[[[1., 1., 0., 0.]]]]),
             "valid": torch.tensor([[[[True, True, True, False]]]])}
    metrics = run_epoch(Identity(), [batch], torch.device("cpu"))
    assert metrics["iou"] == pytest.approx(1 / 3)
    assert metrics["dice"] == pytest.approx(1 / 2)
    assert metrics["pixels"] == 3
    batch["valid"][:] = False
    with pytest.raises(ValueError, match="no valid"):
        run_epoch(Identity(), [batch], torch.device("cpu"))


@pytest.mark.parametrize("training", [False, True])
def test_wholly_invalid_samples_never_reach_model(training):
    class RecordingModel(SegmentationModel):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.seen = []

        def forward(self, images):
            self.seen.append(images.detach().clone())
            return images * self.scale

    model = RecordingModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01) if training else None
    batch = {
        "image": torch.tensor([[[[float("nan"), float("nan")]]],
                               [[[10., -10.]]], [[[-10., 10.]]]]),
        "mask": torch.tensor([[[[0., 0.]]], [[[1., 0.]]], [[[0., 1.]]]]),
        "valid": torch.tensor([[[[False, False]]], [[[True, False]]], [[[True, True]]]]),
    }
    empty_batch = {key: value[:1] for key, value in batch.items()}
    metrics = run_epoch(model, [empty_batch, batch], torch.device("cpu"), optimizer)
    assert len(model.seen) == 1
    assert torch.equal(model.seen[0], batch["image"][1:])
    assert torch.isfinite(model.seen[0]).all()
    assert metrics["pixels"] == 3
    assert metrics["iou"] == 1.0 and metrics["dice"] == 1.0


def test_training_updates_weights_and_checkpoint_roundtrips(tmp_path):
    model = build_model("tiny_fcn", width=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    dataset = [{"image": torch.ones(1, 8, 8), "mask": torch.ones(1, 8, 8),
                "valid": torch.ones(1, 8, 8, dtype=torch.bool)} for _ in range(4)]
    loader = make_loader(dataset, 2, shuffle=True)
    before = model.net[-1].weight.detach().clone()
    metrics = run_epoch(model, loader, torch.device("cpu"), optimizer)
    assert not torch.equal(before, model.net[-1].weight)
    assert metrics["pixels"] == 256
    save_checkpoint(tmp_path / "last.pt", model, optimizer, 1, metrics["iou"], {}, [loader])
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=False)
    restored = build_model("tiny_fcn", width=4)
    restored.load_state_dict(checkpoint["model"])
    assert torch.equal(model(dataset[0]["image"][None]), restored(dataset[0]["image"][None]))
    assert checkpoint["epoch"] == 1
    assert not (tmp_path / "last.tmp").exists()


def test_manifest_paths_are_relative_to_manifest(tmp_path):
    manifest = tmp_path / "tiles.json"
    manifest.write_text(json.dumps([{"image": "image.tif", "labels": "mask.tif", "valid_pixels": 0}]))
    tile = read_manifest(manifest)[0]
    assert tile.image == tmp_path / "image.tif"
    assert tile.labels == tmp_path / "mask.tif"
    assert tile.valid_pixels == 0


@pytest.mark.parametrize("training", [False, True])
def test_epoch_uses_custom_callable_loss_and_masks_invalid_pixels(training):
    class Constant(SegmentationModel):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(2.))

        def forward(self, images):
            return torch.ones_like(images) * self.value

    model = Constant()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1) if training else None
    calls = []

    def custom_loss(predictions, targets):
        calls.append((predictions.detach().clone(), targets.detach().clone()))
        return predictions.square().mean()

    batch = {"image": torch.zeros(1, 1, 1, 3),
             "mask": torch.tensor([[[[1., float("nan"), 1.]]]]),
             "valid": torch.tensor([[[[True, False, True]]]])}
    metrics = run_epoch(model, [batch], torch.device("cpu"), optimizer, loss_fn=custom_loss)
    assert metrics["loss"] == 4.
    assert len(calls) == 1 and calls[0][0].shape == (2,)
    assert torch.equal(calls[0][1], torch.ones(2))
    assert model.value.item() == pytest.approx(1.6 if training else 2.)


def test_spatial_loss_receives_full_tensors_and_validity():
    class SpatialLoss(MaskedLoss):
        def forward(self, predictions, targets, valid):
            assert predictions.shape == (1, 1, 2, 2)
            assert valid.shape == targets.shape
            return (predictions[valid] - targets[valid]).abs().mean()

    batch = {"image": torch.ones(1, 1, 2, 2), "mask": torch.zeros(1, 1, 2, 2),
             "valid": torch.ones(1, 1, 2, 2, dtype=torch.bool)}
    metrics = run_epoch(torch.nn.Identity(), [batch], torch.device("cpu"), loss_fn=SpatialLoss())
    assert metrics["loss"] == 1.


def test_custom_loss_epoch_average_uses_valid_pixel_counts():
    first = {"image": torch.ones(1, 1, 1, 3), "mask": torch.zeros(1, 1, 1, 3),
             "valid": torch.tensor([[[[True, False, False]]]])}
    second = {"image": torch.full((1, 1, 1, 3), 3.), "mask": torch.zeros(1, 1, 1, 3),
              "valid": torch.ones(1, 1, 1, 3, dtype=torch.bool)}
    metrics = run_epoch(torch.nn.Identity(), [first, second], torch.device("cpu"), loss_fn=torch.nn.MSELoss())
    assert metrics["loss"] == pytest.approx((1 + 3 * 9) / 4)


@pytest.mark.parametrize("result, message", [(torch.ones(2), "scalar Tensor"), (1., "scalar Tensor"),
                                            (torch.tensor(float("nan")), "Nonfinite loss")])
def test_bad_custom_loss_outputs_fail_clearly(result, message):
    batch = {"image": torch.zeros(1, 1, 1, 1), "mask": torch.zeros(1, 1, 1, 1),
             "valid": torch.ones(1, 1, 1, 1, dtype=torch.bool)}
    with pytest.raises((ValueError, RuntimeError), match=message):
        run_epoch(torch.nn.Identity(), [batch], torch.device("cpu"), loss_fn=lambda p, t: result)
