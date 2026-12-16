"""Mask2Former with full-resolution outer-perimeter refinement head and Layer-1 noise-robust losses."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Mask2FormerForUniversalSegmentation


def _gn_conv(in_c: int, out_c: int, stride: int = 1) -> nn.Sequential:
    groups = 8 if out_c % 8 == 0 else 4
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, out_c),
        nn.GELU(),
        nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
        nn.GroupNorm(groups, out_c),
        nn.GELU(),
    )


class PerimeterRefineHead(nn.Module):
    """Lightweight full-resolution decoder head fused onto Mask2Former pixel_decoder features."""

    def __init__(self, mask_feat_dim: int = 256):
        super().__init__()
        self.stem1 = _gn_conv(3, 32, stride=1)
        self.stem2 = _gn_conv(32, 64, stride=2)

        self.proj_q4 = _gn_conv(mask_feat_dim + 4, 128, stride=1)
        self.fuse_2 = _gn_conv(128 + 64, 64, stride=1)
        self.fuse_1 = _gn_conv(64 + 32 + 2, 32, stride=1)

        self.roof_head = nn.Conv2d(32, 1, 1)
        self.perimeter_head = nn.Conv2d(32, 1, 1)
        self.dist_head = nn.Conv2d(32, 1, 1)

    def forward(
        self,
        raw_image: torch.Tensor,
        pixel_decoder_feat: torch.Tensor,
        m2f_sem_sum: torch.Tensor,
        m2f_sem_max: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        H, W = raw_image.shape[-2:]
        s1 = self.stem1(raw_image)
        s2 = self.stem2(s1)

        f4 = torch.cat([pixel_decoder_feat, m2f_sem_sum, m2f_sem_max], dim=1)
        x = self.proj_q4(f4)
        x = F.interpolate(x, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse_2(torch.cat([x, s2], dim=1))
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        prior_full = F.interpolate(m2f_sem_max, size=(H, W), mode="bilinear", align_corners=False)
        x = self.fuse_1(torch.cat([x, s1, prior_full], dim=1))

        roof_prior_logit = torch.logit(prior_full[:, 0:1].clamp(1e-4, 1.0 - 1e-4))
        roof_logits = self.roof_head(x) + 0.5 * roof_prior_logit
        perimeter_logits = self.perimeter_head(x)
        dist_logits = self.dist_head(x)
        return {
            "roof_logits": roof_logits,
            "perimeter_logits": perimeter_logits,
            "dist_logits": dist_logits,
        }


def masked_soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor | None = None,
    smooth: float = 1.0,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    if valid is not None:
        probs = probs * valid
        targets = targets * valid
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    return (1.0 - (2.0 * inter + smooth) / (denom + smooth)).mean()


class Mask2FormerRoofModel(nn.Module):
    """Mask2Former (num_labels=2: roof, outer_perimeter) + full-res PerimeterRefineHead + Layer-1 noise-robust loss."""

    def __init__(
        self,
        pretrained_name: str = "facebook/mask2former-swin-tiny-coco-instance",
        m2f_loss_weight: float = 0.05,
        roof_loss_weight: float = 1.0,
        perimeter_loss_weight: float = 0.6,
        dist_loss_weight: float = 0.3,
        label_smoothing: float = 0.02,
        bg_trunc_frac: float = 0.02,
        fg_trunc_frac: float = 0.01,
    ):
        super().__init__()
        self.m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
            pretrained_name,
            num_labels=2,
            id2label={0: "roof", 1: "outer_perimeter"},
            label2id={"roof": 0, "outer_perimeter": 1},
            ignore_mismatched_sizes=True,
        )
        mask_feat_dim = int(self.m2f.config.mask_feature_size)
        self.refine_head = PerimeterRefineHead(mask_feat_dim=mask_feat_dim)

        self.m2f_loss_weight = float(m2f_loss_weight)
        self.roof_loss_weight = float(roof_loss_weight)
        self.perimeter_loss_weight = float(perimeter_loss_weight)
        self.dist_loss_weight = float(dist_loss_weight)
        self.label_smoothing = float(label_smoothing)
        self.bg_trunc_frac = float(bg_trunc_frac)
        self.fg_trunc_frac = float(fg_trunc_frac)

    @staticmethod
    def m2f_semantic_maps(class_queries_logits: torch.Tensor, masks_queries_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls_probs = F.softmax(class_queries_logits.float(), dim=-1)[..., :-1]
        mask_probs = masks_queries_logits.float().sigmoid()
        sem_sum = torch.einsum("bqc,bqhw->bchw", cls_probs, mask_probs).clamp(0.0, 1.0)
        sem_max = (cls_probs[:, :, :, None, None] * mask_probs[:, :, None, :, :]).amax(dim=1).clamp(0.0, 1.0)
        return sem_sum, sem_max

    def forward(
        self,
        pixel_values: torch.Tensor,
        raw_image: torch.Tensor,
        mask_labels: list[torch.Tensor] | None = None,
        class_labels: list[torch.Tensor] | None = None,
        roof_mask: torch.Tensor | None = None,
        outer_perimeter: torch.Tensor | None = None,
        interior_dist: torch.Tensor | None = None,
        boundary_weight: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        perim_valid_mask: torch.Tensor | None = None,
        truncate_loss: bool = False,
    ) -> dict[str, torch.Tensor]:
        need_aux = (roof_mask is not None) and (mask_labels is not None) and (class_labels is not None)
        out = self.m2f(pixel_values=pixel_values, output_auxiliary_logits=need_aux)
        class_logits = out.class_queries_logits
        mask_logits = out.masks_queries_logits
        pix_feat = out.pixel_decoder_last_hidden_state

        with torch.amp.autocast("cuda", enabled=False):
            sem_sum, sem_max = self.m2f_semantic_maps(class_logits, mask_logits)
            refined = self.refine_head(
                raw_image.float(),
                pix_feat.float(),
                sem_sum,
                sem_max,
            )

        res: dict[str, torch.Tensor] = {
            "roof_logits": refined["roof_logits"],
            "perimeter_logits": refined["perimeter_logits"],
            "dist_logits": refined["dist_logits"],
            "m2f_roof_prob": F.interpolate(sem_max[:, 0:1], size=raw_image.shape[-2:], mode="bilinear", align_corners=False),
            "m2f_perim_prob": F.interpolate(sem_max[:, 1:2], size=raw_image.shape[-2:], mode="bilinear", align_corners=False),
            "class_queries_logits": class_logits,
            "masks_queries_logits": mask_logits,
        }

        if roof_mask is not None:
            with torch.amp.autocast("cuda", enabled=False):
                # 1. Official Mask2Former Hungarian query loss (fp32 with deep aux supervision)
                has_any = any(len(c) > 0 for c in class_labels) if class_labels is not None else False
                if need_aux and has_any:
                    aux_fp32 = None
                    if out.auxiliary_logits is not None:
                        aux_fp32 = [
                            {k: v.float() for k, v in layer_d.items()}
                            for layer_d in out.auxiliary_logits
                        ]
                    m2f_loss_dict = self.m2f.get_loss_dict(
                        masks_queries_logits=mask_logits.float(),
                        class_queries_logits=class_logits.float(),
                        mask_labels=[m.float() for m in mask_labels],
                        class_labels=class_labels,
                        auxiliary_predictions=aux_fp32,
                    )
                    loss_m2f = self.m2f.get_loss(m2f_loss_dict)
                else:
                    loss_m2f = roof_mask.new_tensor(0.0)

                # 2. Noise-robust, alignment-gated boundary-weighted BCE + masked SoftDice
                rm = roof_mask.float()
                vm = valid_mask.float() if valid_mask is not None else torch.ones_like(rm)
                pvm = perim_valid_mask.float() if perim_valid_mask is not None else vm
                bw = boundary_weight.float() if boundary_weight is not None else torch.ones_like(rm)

                rm_smooth = rm * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
                bce_map = F.binary_cross_entropy_with_logits(refined["roof_logits"], rm_smooth, reduction="none")
                eff_w = bw * vm

                if truncate_loss:
                    # Drop top 2% highest-loss background pixels (missing/unlabeled buildings)
                    # and top 1% highest-loss foreground pixels (residual false positives)
                    with torch.no_grad():
                        trunc_keep = torch.ones_like(eff_w)
                        bg_sel = (rm < 0.5) & (eff_w > 0.0)
                        if bg_sel.sum() > 100 and self.bg_trunc_frac > 0.0:
                            bg_vals = bce_map[bg_sel]
                            thr_bg = torch.quantile(bg_vals, 1.0 - self.bg_trunc_frac)
                            trunc_keep = torch.where(bg_sel & (bce_map > thr_bg), torch.zeros_like(trunc_keep), trunc_keep)
                        fg_sel = (rm >= 0.5) & (eff_w > 0.0)
                        if fg_sel.sum() > 100 and self.fg_trunc_frac > 0.0:
                            fg_vals = bce_map[fg_sel]
                            thr_fg = torch.quantile(fg_vals, 1.0 - self.fg_trunc_frac)
                            trunc_keep = torch.where(fg_sel & (bce_map > thr_fg), torch.zeros_like(trunc_keep), trunc_keep)
                    eff_w = eff_w * trunc_keep
                    dice_valid = vm * trunc_keep
                else:
                    dice_valid = vm

                loss_roof_bce = (bce_map * eff_w).sum() / eff_w.sum().clamp(min=1.0)
                loss_roof_dice = masked_soft_dice_loss(refined["roof_logits"], rm, valid=dice_valid)
                loss_roof = loss_roof_bce + loss_roof_dice

                # 3. Alignment-gated outer-perimeter loss (only well-aligned outer edges supervised!)
                op = outer_perimeter.float()
                pos_w = op.new_tensor([8.0])
                perim_bce_map = F.binary_cross_entropy_with_logits(
                    refined["perimeter_logits"], op, pos_weight=pos_w, reduction="none"
                )
                loss_perim_bce = (perim_bce_map * pvm).sum() / pvm.sum().clamp(min=1.0)
                loss_perim_dice = masked_soft_dice_loss(refined["perimeter_logits"], op, valid=pvm)
                loss_perim = 0.5 * loss_perim_bce + loss_perim_dice

                # 4. Masked interior distance-to-outer-edge loss
                dt = interior_dist.float()
                dist_pred = torch.sigmoid(refined["dist_logits"])
                dist_map = F.smooth_l1_loss(dist_pred, dt, reduction="none")
                loss_dist = (dist_map * vm).sum() / vm.sum().clamp(min=1.0)

                total_loss = (
                    self.m2f_loss_weight * loss_m2f
                    + self.roof_loss_weight * loss_roof
                    + self.perimeter_loss_weight * loss_perim
                    + self.dist_loss_weight * loss_dist
                )
                res["loss"] = total_loss
                res["loss_m2f"] = loss_m2f.detach()
                res["loss_roof"] = loss_roof.detach()
                res["loss_perimeter"] = loss_perim.detach()
                res["loss_dist"] = loss_dist.detach()

        return res
