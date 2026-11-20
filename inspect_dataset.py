"""Inspect task dataset shapes and filtering without running a model."""
import argparse
import json

from roof_segmentation.datasets import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    dataset = build_dataset(args.config, args.split)
    examples = []
    for index in range(min(args.samples, len(dataset))):
        sample = dataset[index]
        examples.append({"id": sample["id"], "target_id": sample["target_id"],
                         "input_source": sample["input_source"], "target_source": sample["target_source"],
                         "paired": sample["paired"], "input": list(sample["input"].shape),
                         "target": list(sample["target"].shape), "target_dtype": str(sample["target"].dtype),
                         "valid_pixels": int(sample["valid"].sum())})
    print(json.dumps({"task": dataset.config.task, "split": args.split, "stats": dataset.stats,
                      "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
