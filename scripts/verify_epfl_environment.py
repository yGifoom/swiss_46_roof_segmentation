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
    for name in ("image", "label", "validity"):
        path = root / record[f"{name}_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record[f"{name}_sha256"]
        with Image.open(path) as image:
            values = np.array(image)
        shapes[name] = list(values.shape)
        if name == "label":
            assert set(np.unique(values)).issubset({0, 1, 2})
        if name == "validity":
            assert set(np.unique(values)).issubset({0, 1})
    with rasterio.open(root / record["image_path"]) as image:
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
    destination.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
