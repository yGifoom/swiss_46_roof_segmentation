"""Shared training/inspection execution; keep previews on the actual operators."""
import hashlib

import torch


def sample_generator(seed, epoch, split, scene_id, box=None):
    epoch = epoch if split == "train" else 0
    key = f"{seed}:{epoch}:{split}:{scene_id}:{box}".encode()
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def apply_pipeline(sample, shared, input_transforms, target_transforms, generator):
    """Apply registered transforms to a sample, including optional spatial masks."""
    for transform in shared:
        sample = transform(sample, generator)
    for transform in input_transforms:
        sample["input"], sample["input_valid"] = transform(sample["input"], sample["input_valid"], generator)
    for transform in target_transforms:
        sample["target"], sample["valid"] = transform(sample["target"], sample["valid"], generator)
    return sample
