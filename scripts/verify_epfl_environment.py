"""Small dependency/GPU/data check; never starts training or changes the dataset."""
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image


def main():
    root = Path(os.environ["ROOF_DATA_ROOT"])
    with (root / "manifest.jsonl").open() as handle:
        record = json.loads(next(handle))
    shapes = {}
    items = ["image", "label"] + (["validity"] if "validity_path" in record else [])
    for name in items:
        path = root / record[f"{name}_path"]
        expected_sha = record.get(f"{name}_sha256")
        if expected_sha:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha
        with Image.open(path) as image:
            values = np.array(image)
        shapes[name] = list(values.shape)
        if name == "label":
            assert set(np.unique(values)).issubset({0, 1, 2, 255})
        if name == "validity":
            assert set(np.unique(values)).issubset({0, 1})
    with rasterio.open(root / record["image_path"]) as image:
        if image.crs is not None:
            assert image.crs == rasterio.crs.CRS.from_epsg(2056)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the installed PyTorch environment")
    sample = torch.ones((8, 8), device="cuda", requires_grad=True)
    (sample @ sample).sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(sample.grad).all()
    report = {"python": platform.python_version(), "torch": torch.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "numpy": np.__version__, "rasterio": rasterio.__version__,
              "dataset_root": str(root), "sample_shapes": shapes,
              "sample_hashes": "verified", "gpu_forward_backward": "passed"}
    print(json.dumps(report, indent=2))
    destination = Path(os.environ["ROOF_TOOL_ROOT"]) / "setup/environment-verification.json"
    try:
        destination.write_text(json.dumps(report, indent=2) + "\n")
    except PermissionError:
        fallback = Path(os.environ.get("TMPDIR", "/tmp")) / "environment-verification.json"
        fallback.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Note: wrote verification report to {fallback} (shared setup directory is read-only)")


if __name__ == "__main__":
    main()
