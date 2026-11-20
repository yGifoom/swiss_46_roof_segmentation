"""Run from the repository root: python train.py --config configs/baseline.json."""
from os import environ
environ["CUDA_VISIBLE_DEVICES"] = "0,1,2" # GPU 3 is always off limits

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from roof_segmentation.data import RoofDataset, make_loader, read_manifest
from roof_segmentation.engine import run_epoch, save_checkpoint
from roof_segmentation.models import build_model
from roof_segmentation.datasets import build_dataset, load_dataset_config
from roof_segmentation.losses import LOSSES, build_loss


def main():
    parser = argparse.ArgumentParser(description="Binary roof segmentation experiments")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--manifest", type=Path, help="Override data manifest")
    parser.add_argument("--dataset-config", type=Path, help="Modular binary segmentation dataset configuration")
    parser.add_argument("--loss", choices=sorted(LOSSES), help="Override the configured segmentation loss")
    parser.add_argument("--output", type=Path, help="Override run directory")
    parser.add_argument("--resume", type=Path, help="Trusted checkpoint from this scaffold")
    parser.add_argument("--dry-run", action="store_true", help="Load one unlabeled batch and check model shape")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    loss_options = args.loss or config.get("loss", "bce")
    if isinstance(loss_options, str):
        loss_options = {"name": loss_options, "kwargs": {}}
    config["loss"] = {"name": loss_options["name"], "kwargs": loss_options.get("kwargs", {})}
    if args.manifest:
        config["manifest"] = str(args.manifest)
    if args.dataset_config:
        config["dataset"] = str(args.dataset_config)
    if args.output:
        config["output"] = str(args.output)
    if config["epochs"] < 1 or not 0 < config["threshold"] < 1:
        parser.error("epochs must be positive and threshold must lie between 0 and 1")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    requested_device = config["device"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else torch.device(requested_device)
    loss_fn = build_loss(config["loss"]["name"], **config["loss"]["kwargs"]).to(device)
    if config.get("dataset"):
        if args.manifest:
            parser.error("Use --dataset-config or --manifest for an experiment, not both")
        specification = load_dataset_config(config["dataset"])
        if specification.task != "segmentation" or specification.encoding != "binary":
            parser.error("train.py uses binary segmentation loss; use build_dataset() with task-specific trainers for other tasks/encodings")
        config["dataset"] = json.loads(json.dumps(asdict(specification)))
        train_data = build_dataset(specification, "train")
        example = train_data[0]
        if example["image"].shape[-2:] != example["mask"].shape[-2:]:
            parser.error("Baseline segmentation models need input/target at equal resolution; use restore_size=true for input downscaling")
        in_channels = example["image"].shape[0]
    else:
        tiles = read_manifest(config["manifest"])
        data_options = config["data"]
        train_data = RoofDataset(tiles, split="all" if args.dry_run else "train",
                                 augment=not args.dry_run, require_labels=not args.dry_run, **data_options)
        in_channels = len(data_options["bands"])
    model = build_model(config["model"]["name"], in_channels=in_channels,
                        **config["model"].get("kwargs", {})).to(device)
    train_loader = make_loader(train_data, config["batch_size"], config["workers"],
                               shuffle=not args.dry_run, seed=seed, pin_memory=device.type == "cuda")
    if args.dry_run:
        batch = next(iter(train_loader))
        model.eval()
        with torch.no_grad():
            logits = model(batch["image"].to(device))
        expected = batch["mask"].shape
        if logits.shape != expected or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid model output: {logits.shape}, expected {expected}")
        print(f"Dry run OK on {device}: images {tuple(batch['image'].shape)}, logits {tuple(logits.shape)}, {len(train_data)} patches")
        return
    val_data = build_dataset(specification, "val") if config.get("dataset") else RoofDataset(tiles, split="val", **data_options)
    val_loader = make_loader(val_data, config["batch_size"], config["workers"], seed=seed,
                             pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), **config["optimizer"])
    start_epoch, best_iou = 1, -1.0
    output = Path(config["output"]).expanduser()
    if args.resume:
        # Checkpoints include Python/NumPy RNG state: only load your own trusted files.
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        previous = checkpoint["config"]
        if previous.get("loss", {"name": "bce", "kwargs": {}}) != config["loss"]:
            raise ValueError("Resume config differs at loss; start a new experiment")
        keys = ["model", "optimizer", "batch_size", "workers", "seed", "threshold"]
        keys += ["dataset"] if config.get("dataset") else ["manifest", "data"]
        if bool(previous.get("dataset")) != bool(config.get("dataset")):
            raise ValueError("Resume dataset constructor differs; start a new experiment")
        for key in keys:
            if previous[key] != config[key]:
                raise ValueError(f"Resume config differs at {key}; start a new experiment")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch, best_iou = checkpoint["epoch"] + 1, checkpoint["best_iou"]
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"] is not None and device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        for loader, state in zip((train_loader, val_loader), checkpoint["loader_rng"]):
            loader.generator.set_state(state)
    if start_epoch > config["epochs"]:
        parser.error("Checkpoint already reached requested epochs; increase epochs to continue")
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(output.iterdir()):
        parser.error(f"Run directory is not empty: {output}; choose another --output")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Device: {device}; train patches: {len(train_data)}; validation patches: {len(val_data)}", flush=True)
    for epoch in range(start_epoch, config["epochs"] + 1):
        if hasattr(train_data, "set_epoch"):
            train_data.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, device, optimizer, config["threshold"], loss_fn=loss_fn)
        val_metrics = run_epoch(model, val_loader, device, threshold=config["threshold"], loss_fn=loss_fn)
        improved = val_metrics["iou"] > best_iou
        best_iou = max(best_iou, val_metrics["iou"])
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        save_checkpoint(output / "last.pt", model, optimizer, epoch, best_iou, config, (train_loader, val_loader))
        if improved:
            save_checkpoint(output / "best.pt", model, optimizer, epoch, best_iou, config, (train_loader, val_loader))
        print(f"Epoch {epoch}/{config['epochs']} train loss={train_metrics['loss']:.4f} val loss={val_metrics['loss']:.4f} IoU={val_metrics['iou']:.4f} Dice={val_metrics['dice']:.4f}", flush=True)


if __name__ == "__main__":
    main()
