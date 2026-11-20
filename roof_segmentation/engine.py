"""Model-independent binary training and validation."""
import torch

from .losses import MaskedLoss, PointwiseLoss, build_loss


def run_epoch(model, loader, device, optimizer=None, threshold=0.5, loss_fn=None):
    """Run binary segmentation with an interchangeable scalar loss.

    MaskedLoss subclasses receive full (logits, targets, valid) tensors. Other
    callables receive only valid, flattened (logits, targets). Return a scalar
    mean loss; epoch reporting weights batch losses by their valid-pixel counts.
    """
    criterion = build_loss() if loss_fn is None else loss_fn
    if not isinstance(criterion, MaskedLoss):
        criterion = PointwiseLoss(criterion)
    criterion = criterion.to(device)
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    pixels = tp = fp = fn = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch["image"]
            targets = batch["mask"]
            valid = batch["valid"].bool()
            count = int(valid.sum().item())
            if not count:
                continue
            # Drop wholly unlabeled samples before device transfer and forward.
            # Partially labeled samples retain their spatial context.
            keep = valid.flatten(1).any(dim=1)
            if not keep.all().item():
                images, targets, valid = images[keep], targets[keep], valid[keep]
            images = images.to(device)
            targets = targets.to(device)
            valid = valid.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape != targets.shape:
                raise ValueError(f"Model returned {logits.shape}, expected {targets.shape}")
            loss = criterion(logits, targets, valid)
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("loss_fn must return a scalar Tensor; use mean reduction")
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss; check input scaling and model")
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * count
            pixels += count
            pred = logits.detach().sigmoid()[valid] >= threshold
            truth = targets[valid] >= 0.5
            tp += int((pred & truth).sum().item())
            fp += int((pred & ~truth).sum().item())
            fn += int((~pred & truth).sum().item())
    if pixels == 0:
        raise ValueError("Epoch has no valid labeled pixels")
    # An empty prediction matching an empty target scores 1.
    return {"loss": total_loss / pixels, "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
            "pixels": pixels}


def save_checkpoint(path, model, optimizer, epoch, best_iou, config, loaders):
    """Atomic replacement; keep only last and best files in the run directory."""
    import random
    import numpy as np
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "epoch": epoch, "best_iou": best_iou, "config": config,
               "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
               "numpy_rng": np.random.get_state(),
               "loader_rng": [loader.generator.get_state() for loader in loaders],
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
