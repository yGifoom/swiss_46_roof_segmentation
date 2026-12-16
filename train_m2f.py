"""Train Mask2FormerRoofModel with multi-scale context randomization, outer-perimeter supervision,
Layer-1 noise robustness, and native 1-GPU / multi-GPU DDP (torchrun) support.

GPU 3 is strictly off-limits on dhlabsrv1.epfl.ch.
All outputs and caches must live under /rcp-scratch/students/giovanni_matteo_emma/.santanto/.
"""
from __future__ import annotations

import os

_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
if not _cvd:
    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
elif "3" in [g.strip() for g in _cvd.split(",")]:
    raise RuntimeError(f"GPU 3 is off limits! Refusing to run with CUDA_VISIBLE_DEVICES={_cvd}")

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from roof_segmentation.mask2former_pipeline import (
    Mask2FormerRoofModel,
    MultiScaleRoof1946Dataset,
    RoofMetricsAccumulator,
    collate_m2f,
    predict_multiscale,
)

cv2.setNumThreads(0)


def setup_distributed() -> tuple[int, int, int, torch.device]:
    """Initialize DDP when launched via torchrun; otherwise single-GPU mode."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, local_rank, world_size, device


def cleanup_distributed(world_size: int):
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def draw_contour(img_rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> np.ndarray:
    out = img_rgb.copy()
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, thickness)
    return out


@torch.no_grad()
def evaluate_dataset(
    model: Mask2FormerRoofModel,
    dataset: MultiScaleRoof1946Dataset,
    device: torch.device,
    batch_size: int = 8,
    workers: int = 4,
    preview_path: Path | None = None,
    preview_count: int = 6,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_m2f,
    )
    acc = RoofMetricsAccumulator(min_inst_area=max(16, int((dataset.img_size / 256) ** 2 * 16)))
    preview_rows = []

    for batch in loader:
        pix = batch["pixel_values"].to(device, non_blocking=True)
        raw = batch["raw_image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(pixel_values=pix, raw_image=raw)
        roof_p = torch.sigmoid(out["roof_logits"].float())[:, 0].cpu().numpy()
        perim_p = torch.sigmoid(out["perimeter_logits"].float())[:, 0].cpu().numpy()
        gt_roof = batch["roof_mask"][:, 0].numpy()
        raw_np = batch["raw_image"].numpy()

        for i in range(roof_p.shape[0]):
            pr = roof_p[i] >= 0.5
            pp = perim_p[i] >= 0.5
            gt = gt_roof[i] >= 0.5
            acc.update(pr, gt, pred_perim=pp)

            if preview_path is not None and len(preview_rows) < preview_count:
                im_u8 = (np.clip(raw_np[i].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
                col_in = im_u8
                col_gt = draw_contour(im_u8, gt, (0, 255, 0), 2)
                col_pr = draw_contour(im_u8, pr, (255, 40, 40), 2)
                heat = cv2.applyColorMap((np.clip(perim_p[i], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
                col_pm = cv2.addWeighted(im_u8, 0.45, heat_rgb, 0.55, 0)
                row = np.concatenate([col_in, col_gt, col_pr, col_pm], axis=1)
                row = cv2.resize(row, (1024, 256), interpolation=cv2.INTER_AREA)
                preview_rows.append(row)

    if preview_path is not None and preview_rows:
        Image.fromarray(np.concatenate(preview_rows, axis=0)).save(preview_path)
    return acc.compute()


@torch.no_grad()
def save_real1946_preview(
    model: Mask2FormerRoofModel,
    device: torch.device,
    out_path: Path,
    patch_size: int = 512,
):
    tile_paths = [
        Path("/rcp-scratch/students/giovanni_matteo_emma/data/lausanne_1946_sample/tiles/25/460/769.jpeg"),
        Path("/rcp-scratch/students/giovanni_matteo_emma/data/lausanne_1946_sample/tiles/25/461/769.jpeg"),
        Path("/rcp-scratch/students/giovanni_matteo_emma/data/ecublens_1946_sample/tiles/25/439/767.jpeg"),
    ]
    tile_paths = [p for p in tile_paths if p.exists()]
    if not tile_paths:
        return
    model.eval()
    rows = []
    for p in tile_paths:
        im = np.array(Image.open(p).convert("RGB"))
        pred = predict_multiscale(
            model, im, scales=(2.0, 3.333), scale_weights=(0.45, 0.55),
            base_hw=(512, 512), patch_size=patch_size, overlap=0.5,
            tta=False, device=device, batch_size=4, weighted=True,
        )
        im512 = cv2.resize(im, (512, 512), interpolation=cv2.INTER_CUBIC)
        ov_roof = draw_contour(im512, pred["roof_prob"] >= 0.5, (255, 40, 40), 2)
        heat = cv2.cvtColor(
            cv2.applyColorMap((np.clip(pred["perimeter_prob"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO),
            cv2.COLOR_BGR2RGB,
        )
        ov_perim = cv2.addWeighted(im512, 0.45, heat, 0.55, 0)
        row = np.concatenate([im512, ov_roof, ov_perim], axis=1)
        row = cv2.resize(row, (1080, 360), interpolation=cv2.INTER_AREA)
        rows.append(row)
    if rows:
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_path)


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, backbone_lr_mult: float = 0.2):
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "pixel_level_module.encoder" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * backbone_lr_mult},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Train multi-scale outer-perimeter noise-robust Mask2Former (1-GPU or DDP)")
    p.add_argument("--manifest", default="/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl")
    p.add_argument("--label-dir-override", default=None, help="Optional cleaned train label directory (auto-loads sibling ignore_masks/)")
    p.add_argument("--output", required=True, help="Output run directory on /rcp-scratch")
    p.add_argument("--pretrained", default="facebook/mask2former-swin-tiny-coco-instance")
    p.add_argument("--resume", default=None, help="Optional checkpoint .pt to resume from")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8, help="Per-GPU batch size")
    p.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps per GPU")
    p.add_argument("--workers", type=int, default=6, help="DataLoader workers per GPU")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--time-budget-min", type=float, default=360.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr-mult", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--degrade-mode", choices=["1946rand", "mixed", "clean"], default="mixed")
    p.add_argument("--clean-prob", type=float, default=0.15)
    p.add_argument("--instance-mode", choices=["merged", "separate_facets"], default="merged")
    p.add_argument("--no-multiscale", action="store_true")
    p.add_argument("--no-noise-robust", action="store_true")
    p.add_argument("--truncate-start-epoch", type=int, default=3)
    p.add_argument("--crop-scale-min", type=float, default=0.45)
    p.add_argument("--zoom-out-prob", type=float, default=0.20)
    p.add_argument("--val-samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    is_main = (rank == 0)
    seed_everything(args.seed + rank)

    out_dir = Path(args.output)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_save = {**vars(args), "world_size": world_size, "effective_batch_size": args.batch_size * args.grad_accum * world_size}
        (out_dir / "args.json").write_text(json.dumps(cfg_save, indent=2))
        print(
            f"DDP world_size={world_size} | Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}) "
            f"| CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"| eff_batch={args.batch_size * args.grad_accum * world_size} "
            f"| noise_robust={not args.no_noise_robust} | label_override={args.label_dir_override}",
            flush=True,
        )

    train_max = args.batch_size * world_size * 4 if args.smoke else None
    val_max = 16 if args.smoke else args.val_samples
    epochs = 1 if args.smoke else args.epochs

    train_ds = MultiScaleRoof1946Dataset(
        args.manifest,
        split="train",
        img_size=args.img_size,
        instance_mode=args.instance_mode,
        degrade_mode=args.degrade_mode,
        clean_prob=args.clean_prob,
        multiscale=not args.no_multiscale,
        crop_scale_min=args.crop_scale_min,
        zoom_out_prob=args.zoom_out_prob,
        noise_robust=not args.no_noise_robust,
        label_dir_override=args.label_dir_override,
        max_samples=train_max,
        seed=args.seed,
    )
    val_deg_ds = MultiScaleRoof1946Dataset(
        args.manifest,
        split="val",
        img_size=args.img_size,
        instance_mode=args.instance_mode,
        degrade_mode="1946rand",
        multiscale=False,
        noise_robust=False,
        max_samples=val_max,
        seed=args.seed,
    )
    val_clean_ds = MultiScaleRoof1946Dataset(
        args.manifest,
        split="val",
        img_size=args.img_size,
        instance_mode=args.instance_mode,
        degrade_mode="clean",
        multiscale=False,
        noise_robust=False,
        max_samples=min(val_max, 150),
        seed=args.seed,
    )

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=not args.smoke) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=not args.smoke,
        collate_fn=collate_m2f,
        persistent_workers=args.workers > 0,
    )

    base_model = Mask2FormerRoofModel(pretrained_name=args.pretrained).to(device)
    if world_size > 1:
        model: torch.nn.Module = DDP(
            base_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    else:
        model = base_model

    optimizer = build_optimizer(base_model, lr=args.lr, weight_decay=args.weight_decay, backbone_lr_mult=args.backbone_lr_mult)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(steps_per_epoch, max(20, int(0.05 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    best_score = -1.0
    global_step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        base_model.load_state_dict(ckpt["model"], strict=False)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        global_step = int(ckpt.get("global_step", 0))
        if is_main:
            print(f"Resumed from {args.resume} at epoch {start_epoch} (best_score={best_score:.4f})", flush=True)

    t_start = time.time()
    metrics_file = out_dir / "metrics.jsonl"
    primary_key = "val_clean" if args.degrade_mode == "clean" else "val_1946rand"

    try:
        for epoch in range(start_epoch, epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            ep_t0 = time.time()
            loss_sums = {"total": 0.0, "m2f": 0.0, "roof": 0.0, "perim": 0.0, "dist": 0.0}
            n_batches = 0
            trunc_active = (not args.no_noise_robust) and (epoch >= args.truncate_start_epoch or args.smoke)
            optimizer.zero_grad(set_to_none=True)

            for step_idx, batch in enumerate(train_loader, start=1):
                pix = batch["pixel_values"].to(device, non_blocking=True)
                raw = batch["raw_image"].to(device, non_blocking=True)
                ml = [m.to(device, non_blocking=True) for m in batch["mask_labels"]]
                cl = [c.to(device, non_blocking=True) for c in batch["class_labels"]]
                rm = batch["roof_mask"].to(device, non_blocking=True)
                op = batch["outer_perimeter"].to(device, non_blocking=True)
                dt = batch["interior_dist"].to(device, non_blocking=True)
                bw = batch["boundary_weight"].to(device, non_blocking=True)
                vm = batch["valid_mask"].to(device, non_blocking=True)
                pvm = batch["perim_valid_mask"].to(device, non_blocking=True)

                is_sync_step = (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader))
                ctx_sync = model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
                with ctx_sync:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                        out = model(
                            pixel_values=pix,
                            raw_image=raw,
                            mask_labels=ml,
                            class_labels=cl,
                            roof_mask=rm,
                            outer_perimeter=op,
                            interior_dist=dt,
                            boundary_weight=bw,
                            valid_mask=vm,
                            perim_valid_mask=pvm,
                            truncate_loss=trunc_active,
                        )
                        loss = out["loss"] / float(args.grad_accum)
                    scaler.scale(loss).backward()

                if is_sync_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
                    global_step += 1

                loss_sums["total"] += float(out["loss"].detach())
                loss_sums["m2f"] += float(out["loss_m2f"])
                loss_sums["roof"] += float(out["loss_roof"])
                loss_sums["perim"] += float(out["loss_perimeter"])
                loss_sums["dist"] += float(out["loss_dist"])
                n_batches += 1

                if is_main and (step_idx % 100 == 0 or args.smoke):
                    avg_t = loss_sums["total"] / n_batches
                    avg_r = loss_sums["roof"] / n_batches
                    avg_p = loss_sums["perim"] / n_batches
                    avg_m = loss_sums["m2f"] / n_batches
                    print(
                        f"[Ep {epoch}/{epochs} | {step_idx}/{len(train_loader)} | trunc={int(trunc_active)}] "
                        f"loss={avg_t:.3f} (roof={avg_r:.3f}, perim={avg_p:.3f}, m2f={avg_m:.2f}) "
                        f"lr={optimizer.param_groups[1]['lr']:.2e}",
                        flush=True,
                    )

            stop_flag = torch.tensor([0], device=device)
            if is_main:
                val_deg = evaluate_dataset(
                    base_model, val_deg_ds, device, batch_size=args.batch_size, workers=min(4, args.workers),
                    preview_path=out_dir / f"preview_ep{epoch:02d}_1946rand.png",
                )
                val_clean = evaluate_dataset(
                    base_model, val_clean_ds, device, batch_size=args.batch_size, workers=min(4, args.workers),
                    preview_path=out_dir / f"preview_ep{epoch:02d}_clean.png",
                )
                save_real1946_preview(base_model, device, out_dir / f"preview_ep{epoch:02d}_real1946.png", patch_size=args.img_size)

                elapsed_min = (time.time() - t_start) / 60.0
                ep_min = (time.time() - ep_t0) / 60.0
                rec = {
                    "epoch": epoch,
                    "minutes": round(elapsed_min, 2),
                    "epoch_minutes": round(ep_min, 2),
                    "trunc_active": trunc_active,
                    "train": {k: v / max(1, n_batches) for k, v in loss_sums.items()},
                    "val_1946rand": val_deg,
                    "val_clean": val_clean,
                }
                with open(metrics_file, "a") as f:
                    f.write(json.dumps(rec) + "\n")

                print(
                    f"=== Epoch {epoch} done ({ep_min:.1f}m | total {elapsed_min:.1f}m) ===\n"
                    f"  val_1946rand: IoU={val_deg['pixel_iou']:.4f} B-IoU={val_deg['boundary_iou']:.4f} "
                    f"Tol2-IoU={val_deg['tol2px_iou']:.4f} Perim-F1={val_deg['perimeter_f1']:.4f} Inst-F1={val_deg['inst_f1']:.4f}\n"
                    f"  val_clean   : IoU={val_clean['pixel_iou']:.4f} B-IoU={val_clean['boundary_iou']:.4f} "
                    f"Tol2-IoU={val_clean['tol2px_iou']:.4f} Perim-F1={val_clean['perimeter_f1']:.4f} Inst-F1={val_clean['inst_f1']:.4f}",
                    flush=True,
                )

                score = rec[primary_key]["pixel_iou"]
                ckpt_payload = {
                    "model": base_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_score": max(best_score, score),
                    "args": vars(args),
                }
                torch.save(ckpt_payload, out_dir / "last.pt")
                if score > best_score:
                    best_score = score
                    torch.save(ckpt_payload, out_dir / "best.pt")
                    print(f"  -> Saved new best.pt ({primary_key} IoU = {best_score:.4f})", flush=True)

                if elapsed_min >= args.time_budget_min:
                    print(f"Reached time budget ({elapsed_min:.1f} >= {args.time_budget_min} min). Stopping.", flush=True)
                    stop_flag[0] = 1

            if world_size > 1:
                dist.broadcast(stop_flag, src=0)
                dist.barrier()
            if int(stop_flag.item()) == 1:
                break
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
