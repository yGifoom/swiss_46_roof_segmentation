import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # Never GPU 3

import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

REPO = Path("/rcp-scratch/students/giovanni_matteo_emma/.santanto/swiss_46_roof_segmentation")
sys.path.insert(0, str(REPO))

from roof_segmentation.colorization import ColorizationAdapter, build_colorizer
from roof_segmentation.mask2former_pipeline import (
    Mask2FormerRoofModel,
    MultiScaleRoof1946Dataset,
    RoofMetricsAccumulator,
    apply_1946_degradation,
    predict_multiscale,
)


def bn_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class UNetBN(nn.Module):
    def __init__(self, in_channels=3, width=32, depth=4):
        super().__init__()
        chs = [width * (2 ** i) for i in range(depth)]
        self.encoders = nn.ModuleList()
        prev = in_channels
        for c in chs:
            self.encoders.append(bn_block(prev, c))
            prev = c
        self.bridge = bn_block(prev, prev * 2)
        prev = prev * 2
        self.decoders = nn.ModuleList()
        for c in reversed(chs):
            self.decoders.append(bn_block(prev + c, c))
            prev = c
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bridge(x)
        for dec, sk in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat((x, sk), dim=1))
        return self.head(x)


def main():
    device = torch.device("cuda:0")
    manifest = "/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000/manifest.jsonl"
    img_size = 512
    ds = MultiScaleRoof1946Dataset(
        manifest, split="test", img_size=img_size, degrade_mode="1946rand",
        multiscale=False, max_samples=1000, seed=42,
    )

    unet_ck = torch.load("/rcp-scratch/students/giovanni_matteo_emma/meregall/runs/unetbn-20ep/best.pt", map_location=device, weights_only=False)
    unet = UNetBN(in_channels=3, width=32, depth=4).to(device)
    unet.load_state_dict(unet_ck["model"], strict=True)
    unet.eval()

    v5_models = {}
    for tag, ck_path in [
        ("v5_last", "/rcp-scratch/students/giovanni_matteo_emma/runs/burzio_color_resnet34_real1946_adapt/last.pt"),
        ("v5_best", "/rcp-scratch/students/giovanni_matteo_emma/runs/burzio_color_resnet34_real1946_adapt/best.pt"),
    ]:
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        c_cfg = ck["config"]
        color_space = c_cfg.get("colorization", {}).get("color_space", "rgb")
        adapter = ColorizationAdapter(color_space=color_space)
        gen = build_colorizer(c_cfg["model"]["name"], in_channels=adapter.in_channels, out_channels=adapter.out_channels, **c_cfg["model"].get("kwargs", {})).to(device)
        gen.load_state_dict(ck["generator"], strict=True)
        gen.eval()
        v5_models[tag] = (gen, adapter)

    r3_ck = torch.load("/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/m2f_ms_perim_v3_clean_ddp/best.pt", map_location=device, weights_only=False)
    r3 = Mask2FormerRoofModel(pretrained_name=r3_ck["args"]["pretrained"]).to(device)
    r3.load_state_dict(r3_ck["model"], strict=True)
    r3.eval()

    min_area = max(16, int((img_size / 256) ** 2 * 16))
    accs = {
        "unet_clean2026": RoofMetricsAccumulator(min_inst_area=min_area),
        "unet_raw1946": RoofMetricsAccumulator(min_inst_area=min_area),
        "unet_v5_last": RoofMetricsAccumulator(min_inst_area=min_area),
        "unet_v5_best": RoofMetricsAccumulator(min_inst_area=min_area),
        "r3_on_v5_last_300": RoofMetricsAccumulator(min_inst_area=min_area),
    }

    with torch.no_grad():
        for idx, rec in enumerate(ds.records):
            rng = np.random.default_rng(42 * 100003 + idx)
            img_nat = np.array(Image.open(ds.data_root / rec["image_path"]).convert("RGB"))
            lbl_nat = np.array(Image.open(ds.data_root / rec["label_path"]))
            gt_512 = cv2.resize((lbl_nat > 0).astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0
            im_deg = apply_1946_degradation(img_nat, rng, target_size=768, effective_scale_ratio=1.0)

            clean_256 = cv2.resize(img_nat, (256, 256), interpolation=cv2.INTER_AREA)
            deg_256 = cv2.resize(im_deg, (256, 256), interpolation=cv2.INTER_AREA)

            t_clean = torch.from_numpy(clean_256).permute(2, 0, 1).float().div(255.0)[None].to(device)
            t_deg = torch.from_numpy(deg_256).permute(2, 0, 1).float().div(255.0)[None].to(device)

            def to_512_bool(prob_256):
                return cv2.resize(prob_256, (img_size, img_size), interpolation=cv2.INTER_LINEAR) >= 0.5

            p_clean = torch.sigmoid(unet(t_clean))[0, 0].cpu().numpy()
            accs["unet_clean2026"].update(to_512_bool(p_clean), gt_512, None)

            p_raw = torch.sigmoid(unet(t_deg))[0, 0].cpu().numpy()
            accs["unet_raw1946"].update(to_512_bool(p_raw), gt_512, None)

            v5_last_rgb = None
            for tag, (gen, adapter) in v5_models.items():
                m_in, l_norm, _ = adapter.prepare_input(t_deg)
                pred_space = gen(m_in)
                restored = adapter.decode_to_rgb(pred_space, l_norm).clamp(0.0, 1.0)
                p_res = torch.sigmoid(unet(restored))[0, 0].cpu().numpy()
                accs[f"unet_{tag}"].update(to_512_bool(p_res), gt_512, None)
                if tag == "v5_last":
                    v5_last_rgb = (restored[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)

            if idx < 300:
                v5_768 = cv2.resize(v5_last_rgb, (768, 768), interpolation=cv2.INTER_CUBIC)
                out_r3 = predict_multiscale(
                    r3, v5_768, scales=(1.0,), base_hw=(img_size, img_size),
                    patch_size=img_size, overlap=0.5, tta=False, device=device,
                )
                accs["r3_on_v5_last_300"].update(out_r3["roof_prob"] >= 0.5, gt_512, out_r3["perimeter_prob"] >= 0.5)

            if (idx + 1) % 200 == 0:
                print("Evaluated %d/1000" % (idx + 1), flush=True)

    results = {k: v.compute() for k, v in accs.items()}
    out_path = Path("/rcp-scratch/students/giovanni_matteo_emma/.santanto/runs/slide9_table_eval.json")
    out_path.write_text(json.dumps(results, indent=2))
    for k, m in results.items():
        print("%-18s | IoU=%.4f Dice=%.4f B-IoU=%.4f Tol2=%.4f InstF1=%.4f" % (
            k, m["pixel_iou"], m["pixel_dice"], m["boundary_iou"], m["tol2px_iou"], m["inst_f1"]
        ), flush=True)


if __name__ == "__main__":
    main()
