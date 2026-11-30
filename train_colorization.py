"""Train a colorization model from the repository root.

Example:
  python train_colorization.py --config configs/colorization_unet.json \\
    --dataset-config configs/datasets/provided_colorization.json \\
    --output runs/colorization-unet
"""
from os import environ
environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"  # GPU 3 is always off limits

import argparse
import json
import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from roof_segmentation.colorization import (
    COLORIZERS,
    ColorizationAdapter,
    ColorizationLoss,
    GANLoss,
    build_colorizer,
    build_discriminator,
    run_colorization_epoch,
    save_colorization_checkpoint,
)
from roof_segmentation.datasets import build_dataset, load_dataset_config


def _make_loader(dataset, batch_size: int, workers: int, shuffle: bool, seed: int,
                 pin_memory: bool, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed),
    )


def _build_scheduler(optimizer, scheduler_cfg: dict | None, total_epochs: int):
    if not scheduler_cfg or scheduler_cfg.get("name", "none") == "none":
        return None
    name = scheduler_cfg["name"]
    if name == "cosine":
        eta_min = scheduler_cfg.get("eta_min", 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs), eta_min=eta_min)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.get("step_size", max(1, total_epochs // 3)),
            gamma=scheduler_cfg.get("gamma", 0.5),
        )
    raise ValueError(f"Unknown scheduler {name!r}; choose none, cosine or step")


def _selection_score(metrics: dict, metric_name: str) -> float:
    if metric_name == "psnr":
        return metrics["psnr"]
    if metric_name == "ssim":
        return metrics["ssim"]
    if metric_name == "ab_mae":
        return -metrics["ab_mae"]
    if metric_name == "l1_rgb":
        return -metrics["l1_rgb"]
    raise ValueError(f"Unknown best_metric {metric_name!r}; choose psnr, ssim, ab_mae or l1_rgb")


def main():
    parser = argparse.ArgumentParser(description="Aerial historical image colorization training")
    parser.add_argument("--config", type=Path, default=Path("configs/colorization_unet.json"))
    parser.add_argument("--dataset-config", type=Path, help="Override dataset recipe (e.g. exported from viewer)")
    parser.add_argument("--output", type=Path, help="Override run output directory")
    parser.add_argument("--model", choices=sorted(COLORIZERS), help="Override generator model name")
    parser.add_argument("--color-space", choices=("lab", "rgb"), help="Override prediction color space")
    parser.add_argument("--gan-weight", type=float, help="Override adversarial loss weight (0 disables GAN)")
    parser.add_argument("--epochs", type=int, help="Override number of training epochs")
    parser.add_argument("--device", help="Override device (auto, cpu, cuda, cuda:0, cuda:1, cuda:2)")
    parser.add_argument("--resume", type=Path, help="Resume from a trusted colorization checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Load one batch, verify shapes/losses, write nothing")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.dataset_config:
        config["dataset"] = str(args.dataset_config)
    if args.output:
        config["output"] = str(args.output)
    if args.model:
        config["model"] = {"name": args.model, "kwargs": config.get("model", {}).get("kwargs", {})}
    if args.color_space:
        config["color_space"] = args.color_space
    if args.gan_weight is not None:
        config.setdefault("gan", {})["weight"] = args.gan_weight
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.device:
        config["device"] = args.device

    if not config.get("dataset"):
        parser.error("A colorization dataset config must be supplied via config['dataset'] or --dataset-config")
    if config["epochs"] < 1:
        parser.error("epochs must be positive")

    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    requested_device = config.get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else torch.device(requested_device)

    specification = load_dataset_config(config["dataset"])
    if specification.task != "colorization":
        parser.error(f"train_colorization.py expects task='colorization', got {specification.task!r}")
    if specification.pairing == "unpaired":
        parser.error("Paired or self-paired datasets are required for supervised/Pix2Pix colorization training")
    config["dataset"] = json.loads(json.dumps(asdict(specification)))

    train_data = build_dataset(specification, "train")
    sample = train_data[0]
    if sample["input"].shape[-2:] != sample["target"].shape[-2:]:
        parser.error("Colorization requires equal input/target spatial resolution; use restore_size=true on downscale")

    color_space = config.get("color_space", "lab")
    predict_luminance = bool(config.get("predict_luminance", False))
    in_channels = int(config.get("in_channels", sample["input"].shape[0]))
    adapter = ColorizationAdapter(color_space=color_space, predict_luminance=predict_luminance, in_channels=in_channels)
    config["color_space"] = adapter.color_space
    config["predict_luminance"] = adapter.predict_luminance
    config["in_channels"] = adapter.in_channels
    config["out_channels"] = adapter.out_channels

    model_cfg = config["model"]
    generator = build_colorizer(
        model_cfg["name"],
        in_channels=adapter.in_channels,
        out_channels=adapter.out_channels,
        **model_cfg.get("kwargs", {}),
    ).to(device)

    loss_cfg = config.get("loss", {})
    criterion = ColorizationLoss(
        l1_weight=float(loss_cfg.get("l1_weight", 10.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.0)),
        perceptual_weight=float(loss_cfg.get("perceptual_weight", 0.0)),
        pixel_loss=loss_cfg.get("pixel_loss", "l1"),
    ).to(device)

    gan_cfg = config.get("gan", {})
    gan_weight = float(gan_cfg.get("weight", 0.0))
    gan_start_epoch = int(gan_cfg.get("start_epoch", 1))
    discriminator = None
    gan_loss = None
    if gan_weight > 0:
        disc_cfg = gan_cfg.get("discriminator", {"name": "patchgan", "kwargs": {}})
        discriminator = build_discriminator(
            disc_cfg.get("name", "patchgan"),
            in_channels=adapter.discriminator_in_channels,
            **disc_cfg.get("kwargs", {}),
        ).to(device)
        gan_loss = GANLoss(mode=gan_cfg.get("mode", "lsgan")).to(device)

    batch_size = int(config.get("batch_size", 8))
    workers = 0 if args.dry_run else int(config.get("workers", 0))
    # Avoid Python multiprocessing Unix-socket cleanup errors (.nfs* EBUSY) when TMPDIR is on NFS.
    if workers > 0 and os.name == "posix" and os.environ.get("TMPDIR", "").startswith("/rcp-scratch") and Path("/tmp").is_dir():
        tempfile.tempdir = "/tmp"
    drop_last = batch_size > 1 and len(train_data) >= batch_size and not args.dry_run
    train_loader = _make_loader(
        train_data, batch_size, workers, shuffle=not args.dry_run, seed=seed,
        pin_memory=device.type == "cuda", drop_last=drop_last,
    )

    if args.dry_run:
        batch = next(iter(train_loader))
        generator.eval()
        with torch.no_grad():
            model_in, L_norm, _ = adapter.prepare_input(batch["input"].to(device), train_data.input_pipeline)
            target_space, target_rgb = adapter.prepare_target(batch["target"].to(device), train_data.target_pipeline)
            pred_space = generator(model_in)
            pred_rgb = adapter.decode_to_rgb(pred_space, L_norm)
            valid = batch["valid"].to(device)
            recon_loss, _ = criterion(pred_space, target_space, pred_rgb, target_rgb, valid)
            if not torch.isfinite(pred_space).all() or not torch.isfinite(recon_loss):
                raise ValueError("Dry run produced nonfinite outputs or loss")
            disc_msg = ""
            if discriminator is not None:
                discriminator.eval()
                d_out = discriminator(model_in, pred_space)
                disc_msg = f", disc logits {tuple(d_out.shape)}"
        print(
            f"Dry run OK on {device}: input {tuple(model_in.shape)} -> pred {tuple(pred_space.shape)} "
            f"(RGB {tuple(pred_rgb.shape)}{disc_msg}), recon loss={recon_loss.item():.4f}, {len(train_data)} samples"
        )
        return

    val_data = build_dataset(specification, "val")
    val_loader = _make_loader(val_data, batch_size, workers, shuffle=False, seed=seed, pin_memory=device.type == "cuda")

    opt_g_cfg = dict(config.get("optimizer", {"lr": 2e-4, "betas": [0.5, 0.999], "weight_decay": 0.0}))
    if "betas" in opt_g_cfg:
        opt_g_cfg["betas"] = tuple(opt_g_cfg["betas"])
    opt_g = torch.optim.AdamW(generator.parameters(), **opt_g_cfg)
    sched_g = _build_scheduler(opt_g, config.get("scheduler"), config["epochs"])

    opt_d = None
    sched_d = None
    if discriminator is not None:
        opt_d_cfg = dict(gan_cfg.get("optimizer", {"lr": opt_g_cfg.get("lr", 2e-4), "betas": [0.5, 0.999], "weight_decay": 0.0}))
        if "betas" in opt_d_cfg:
            opt_d_cfg["betas"] = tuple(opt_d_cfg["betas"])
        opt_d = torch.optim.AdamW(discriminator.parameters(), **opt_d_cfg)
        sched_d = _build_scheduler(opt_d, gan_cfg.get("scheduler", config.get("scheduler")), config["epochs"])

    amp = bool(config.get("amp", False)) and device.type == "cuda"
    scaler_g = torch.amp.GradScaler("cuda", enabled=amp) if device.type == "cuda" else None
    scaler_d = torch.amp.GradScaler("cuda", enabled=amp) if (device.type == "cuda" and discriminator is not None) else None

    start_epoch = 1
    best_score = float("-inf")
    best_metric_name = config.get("best_metric", "psnr")
    output = Path(config["output"]).expanduser()

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        previous = checkpoint["config"]
        for key in ("model", "color_space", "predict_luminance", "in_channels", "out_channels", "dataset", "loss", "gan"):
            if previous.get(key) != config.get(key):
                raise ValueError(f"Resume config differs at {key}; start a new experiment")
        generator.load_state_dict(checkpoint["generator"])
        opt_g.load_state_dict(checkpoint["optimizer_g"])
        if discriminator is not None and checkpoint.get("discriminator") is not None:
            discriminator.load_state_dict(checkpoint["discriminator"])
            opt_d.load_state_dict(checkpoint["optimizer_d"])
        if sched_g is not None and checkpoint.get("scheduler_g") is not None:
            sched_g.load_state_dict(checkpoint["scheduler_g"])
        if sched_d is not None and checkpoint.get("scheduler_d") is not None:
            sched_d.load_state_dict(checkpoint["scheduler_d"])
        if scaler_g is not None and checkpoint.get("scaler_g") is not None:
            scaler_g.load_state_dict(checkpoint["scaler_g"])
        if scaler_d is not None and checkpoint.get("scaler_d") is not None:
            scaler_d.load_state_dict(checkpoint["scaler_d"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint["best_score"]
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

    freeze_encoder_epochs = int(config.get("freeze_encoder_epochs", 0))
    preview_every = int(config.get("preview_every", 1))
    preview_samples = int(config.get("preview_samples", 6))
    grad_clip = config.get("grad_clip")

    print(
        f"Device: {device} (AMP={amp}); model={model_cfg['name']} ({adapter.color_space}, "
        f"in={adapter.in_channels}, out={adapter.out_channels}); "
        f"GAN={'on (w=' + str(gan_weight) + ', start=' + str(gan_start_epoch) + ')' if gan_weight > 0 else 'off'}; "
        f"train={len(train_data)}, val={len(val_data)}",
        flush=True,
    )

    for epoch in range(start_epoch, config["epochs"] + 1):
        train_data.set_epoch(epoch)
        if hasattr(generator, "set_encoder_trainable") and freeze_encoder_epochs > 0:
            generator.set_encoder_trainable(epoch > freeze_encoder_epochs)

        active_gan_weight = gan_weight if epoch >= gan_start_epoch else 0.0
        train_metrics = run_colorization_epoch(
            generator,
            train_loader,
            device,
            adapter,
            criterion,
            opt_g=opt_g,
            discriminator=discriminator if active_gan_weight > 0 else None,
            opt_d=opt_d if active_gan_weight > 0 else None,
            gan_loss=gan_loss if active_gan_weight > 0 else None,
            gan_weight=active_gan_weight,
            amp=amp,
            scaler_g=scaler_g,
            scaler_d=scaler_d,
            grad_clip=grad_clip,
            input_transforms=train_data.input_pipeline,
            target_transforms=train_data.target_pipeline,
        )
        preview_path = (
            output / "previews" / f"val_epoch_{epoch:04d}.png"
            if preview_every > 0 and (epoch % preview_every == 0 or epoch == config["epochs"])
            else None
        )
        val_metrics = run_colorization_epoch(
            generator,
            val_loader,
            device,
            adapter,
            criterion,
            discriminator=discriminator if active_gan_weight > 0 else None,
            gan_loss=gan_loss if active_gan_weight > 0 else None,
            gan_weight=active_gan_weight,
            amp=amp,
            input_transforms=val_data.input_pipeline,
            target_transforms=val_data.target_pipeline,
            preview_path=preview_path,
            preview_samples=preview_samples,
        )
        if sched_g is not None:
            sched_g.step()
        if sched_d is not None and active_gan_weight > 0:
            sched_d.step()

        score = _selection_score(val_metrics, best_metric_name)
        improved = score > best_score
        best_score = max(best_score, score)
        record = {"epoch": epoch, "gan_active": active_gan_weight > 0, "train": train_metrics, "val": val_metrics}
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")

        save_colorization_checkpoint(
            output / "last.pt",
            generator,
            opt_g,
            epoch,
            best_score,
            config,
            (train_loader, val_loader),
            discriminator=discriminator,
            opt_d=opt_d,
            sched_g=sched_g,
            sched_d=sched_d,
            scaler_g=scaler_g,
            scaler_d=scaler_d,
        )
        if improved:
            save_colorization_checkpoint(
                output / "best.pt",
                generator,
                opt_g,
                epoch,
                best_score,
                config,
                (train_loader, val_loader),
                discriminator=discriminator,
                opt_d=opt_d,
                sched_g=sched_g,
                sched_d=sched_d,
                scaler_g=scaler_g,
                scaler_d=scaler_d,
            )

        gan_str = f" D={train_metrics['loss_d']:.3f}" if active_gan_weight > 0 else ""
        print(
            f"Epoch {epoch}/{config['epochs']} train G={train_metrics['loss_g']:.4f}{gan_str} | "
            f"val PSNR={val_metrics['psnr']:.2f}dB SSIM={val_metrics['ssim']:.4f} "
            f"abMAE={val_metrics['ab_mae']:.2f} color={val_metrics['colorfulness_pred']:.1f}/{val_metrics['colorfulness_target']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
