import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from roof_segmentation.datasets import Asset, IMAGE_TRANSFORMS, ImageTransform, build_dataloader, build_dataset, read_catalog
from roof_segmentation.datasets.readers import PillowReader

torch.set_num_threads(1)


@pytest.fixture
def catalog(tmp_path):
    scenes = []
    for index, (name, split) in enumerate((("a", "train"), ("b", "train"), ("c", "val"), ("d", "test"))):
        labels = np.zeros((16, 16), dtype=np.uint8)
        labels[4:12, 4:12] = 2
        labels[4:12, 4] = 1
        valid = np.ones((16, 16), dtype=np.uint8)
        valid[:2] = 0
        y, x = np.mgrid[:16, :16]
        color = np.stack(((labels > 0) * 255, (x * 16 + index) % 256, y * 16), axis=-1).astype(np.uint8)
        files = {"rgb": color, "1946": color[..., 0],
                 "auto": labels, "manual": (labels == 2).astype(np.uint8), "valid": valid}
        for key, values in files.items():
            Image.fromarray(values).save(tmp_path / f"{name}_{key}.png")
        masks = {"automatic": {"path": f"{name}_auto.png", "validity": f"{name}_valid.png",
                                "valid_pixels": int(valid.sum()), "reference": "2026"}}
        if name == "a":
            masks["manual_1946"] = {"path": f"{name}_manual.png", "validity": f"{name}_valid.png",
                                     "reference": "1946"}
        scenes.append({"id": name, "split": split, "group": name, "aligned": True,
                       "images": {"2026": f"{name}_rgb.png", "1946": f"{name}_1946.png"},
                       "masks": masks})
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"scenes": scenes}))
    return path


def config(catalog, **kwargs):
    result = {"catalog": str(catalog), "task": "segmentation", "input_source": "2026",
              "mask_sources": ["automatic"], "size": 16,
              "label_maps": {"automatic": {"0": 0, "1": 1, "2": 1}}}
    result.update(kwargs)
    return result


def edit_catalog(path, operation):
    data = json.loads(path.read_text())
    operation(data["scenes"])
    path.write_text(json.dumps(data))


def test_manual_selection_and_automatic_fallback(catalog):
    dataset = build_dataset(config(catalog, input_source="1946", mask_sources=["manual_1946", "automatic"],
                                   allow_cross_year_masks=True))
    assert len(dataset) == 2
    manual, automatic = dataset[0], dataset[1]
    assert manual["target_source"] == "manual_1946"
    assert automatic["target_source"] == "automatic"
    assert manual["target"].sum() < automatic["target"].sum()
    assert manual["image"] is manual["input"] and manual["mask"] is manual["target"]


def test_cross_year_supervision_requires_explicit_choice(catalog):
    with pytest.raises(ValueError, match="cross-year"):
        build_dataset(config(catalog, input_source="1946"))


def test_three_class_masks_and_shared_geometry(catalog):
    dataset = build_dataset(config(catalog, encoding="classes", num_classes=3, label_maps={},
                                   shared_transforms=[{"name": "resize", "size": 12}, {"name": "flip", "horizontal": 1}]))
    sample = dataset[0]
    assert sample["target"].dtype == torch.long
    assert sample["target"].shape == (12, 12)
    assert sample["valid"].shape == (1, 12, 12)
    assert set(sample["target"].unique().tolist()) == {0, 1, 2}


def test_paired_geometry_keeps_roofs_registered(catalog):
    dataset = build_dataset(config(catalog, shared_transforms=[{"name": "flip", "horizontal": 1, "vertical": 1},
                                                               {"name": "rotate90"}, {"name": "random_crop", "size": 12}]))
    sample = dataset[0]
    assert torch.equal(sample["input"][0][sample["valid"][0]], sample["target"][0][sample["valid"][0]])
    assert sample["input"].shape[-2:] == (12, 12)


def test_colorization_changes_input_only(catalog):
    specification = {"catalog": str(catalog), "task": "colorization", "input_source": "2026",
                     "pairing": "self", "size": 16, "input_transforms": [
                         {"name": "grayscale"}, {"name": "color_jitter", "brightness": 0.2},
                         {"name": "normalize", "mean": [0.5], "std": [0.5]}]}
    sample = build_dataset(specification)[0]
    original = torch.from_numpy(np.array(Image.open(catalog.parent / "a_rgb.png"))).permute(2, 0, 1).float() / 255
    assert sample["input"].shape == (1, 16, 16)
    assert torch.equal(sample["target"], original)
    assert sample["paired"] is True


def test_super_resolution_low_high_pair(catalog):
    specification = {"catalog": str(catalog), "task": "super_resolution", "input_source": "2026",
                     "pairing": "self", "size": 16, "input_transforms": [{"name": "downscale", "factor": 4}]}
    sample = build_dataset(specification)[0]
    assert sample["input"].shape == (3, 4, 4)
    assert sample["target"].shape == (3, 16, 16)
    assert torch.allclose(sample["input"], F.avg_pool2d(sample["target"], 4))
    assert sample["input_valid"].shape == (1, 4, 4) and sample["valid"].shape == (1, 16, 16)
    specification["input_transforms"][0]["restore_size"] = True
    restored = build_dataset(specification)[0]
    assert restored["input"].shape == restored["target"].shape
    assert not torch.equal(restored["input"], restored["target"])


def test_unpaired_domains_do_not_need_scene_matches(catalog):
    def domains(scenes):
        scenes[0]["images"] = {"1946": scenes[0]["images"]["1946"]}
        scenes[1]["images"] = {"2026": scenes[1]["images"]["2026"]}
        for scene in scenes:
            scene["aligned"] = False

    edit_catalog(catalog, domains)
    dataset = build_dataset({"catalog": str(catalog), "task": "colorization", "input_source": "1946",
                             "target_source": "2026", "pairing": "unpaired", "size": 16})
    assert len(dataset) == 1
    assert dataset[0]["paired"] is False and dataset[0]["target_id"] == "b"
    assert dataset[0]["id"].startswith("a:")


def test_registered_pairs_require_matching_extent_or_declaration(catalog):
    edit_catalog(catalog, lambda scenes: scenes[0].update(aligned=False))
    specification = {"catalog": str(catalog), "task": "colorization", "input_source": "1946",
                     "target_source": "2026", "size": 16}
    with pytest.raises(ValueError, match="aligned=true"):
        build_dataset(specification)

    def extents(scenes):
        scenes[0]["images"]["1946"] = {"path": "a_1946.png", "bounds": [0, 0, 16, 16], "crs": "EPSG:2056"}
        scenes[0]["images"]["2026"] = {"path": "a_rgb.png", "bounds": [0, 0, 16, 16], "crs": "EPSG:2056"}

    edit_catalog(catalog, extents)
    assert len(build_dataset(specification)) == 2
    edit_catalog(catalog, lambda scenes: scenes[0]["images"]["2026"].update(bounds=[1, 0, 17, 16]))
    with pytest.raises(ValueError, match="matching bounds"):
        build_dataset(specification)


def test_native_jsonl_zero_label_validity_does_not_exclude_reconstruction(catalog):
    native = catalog.parent / "manifest.jsonl"
    records = [{"basename": name, "split": "train", "image_path": f"{name}_rgb.png",
                "label_path": f"{name}_auto.png", "validity_path": f"{name}_valid.png",
                "valid_pixels": 0 if name == "a" else 224,
                "bounds_lv95": [0, 0, 16, 16], "crs": "EPSG:2056"} for name in ("a", "b")]
    native.write_text("\n".join(json.dumps(r) for r in records))
    segmentation = build_dataset(config(native, input_source="modern"))
    assert len(segmentation) == 1 and segmentation.stats["invalid"] == 1
    colorization = build_dataset({"catalog": str(native), "task": "colorization", "input_source": "modern",
                                 "pairing": "self", "size": 16})
    assert len(colorization) == 2
    records[0]["image_path"] = "missing.png"
    records[0]["label_path"] = "missing-labels.png"
    native.write_text("\n".join(json.dumps(r) for r in records))
    assert len(build_dataset(config(native, input_source="modern"))) == 1


def test_invalid_patch_never_decodes_input_during_epochs(catalog, monkeypatch):
    valid_path = catalog.parent / "a_valid.png"
    validity = np.ones((16, 16), dtype=np.uint8)
    validity[:8, :8] = 0
    Image.fromarray(validity).save(valid_path)
    calls = []
    original = PillowReader.read

    def tracked(self, asset, box=None):
        if asset.path.name == "a_rgb.png":
            calls.append(box)
        return original(self, asset, box)

    monkeypatch.setattr(PillowReader, "read", tracked)
    dataset = build_dataset(config(catalog, patch_size=8, size=8))
    assert not calls
    assert dataset.stats["invalid"] >= 1
    for _ in range(2):
        for index in range(len(dataset)):
            assert dataset[index]["valid"].any()
    assert (0, 0, 8, 8) not in calls


def test_randomness_is_reproducible_by_epoch_and_worker_count(catalog):
    specification = config(catalog, input_transforms=[{"name": "gaussian_noise", "std": 0.1}])
    dataset = build_dataset(specification)
    first = dataset[0]["input"]
    assert torch.equal(first, dataset[0]["input"])
    dataset.set_epoch(1)
    assert not torch.equal(first, dataset[0]["input"])
    dataset.set_epoch(0)
    assert torch.equal(first, dataset[0]["input"])
    single = next(iter(build_dataloader(specification, batch_size=2, workers=0)))
    multiple = next(iter(build_dataloader(specification, batch_size=2, workers=2)))
    assert single["id"] == multiple["id"]
    assert torch.equal(single["input"], multiple["input"])


def test_validation_does_not_receive_random_training_augmentations(catalog):
    specification = config(catalog, shared_transforms=[{"name": "flip", "horizontal": 1}],
                           input_transforms=[{"name": "gaussian_noise", "std": 0.2}])
    validation = build_dataset(specification, "val")
    original = build_dataset(config(catalog), "val")[0]["input"]
    assert torch.equal(validation[0]["input"], original)
    validation.set_epoch(5)
    assert torch.equal(validation[0]["input"], original)


def test_native_resolution_mapping_and_virtual_windows(catalog):
    with Image.open(catalog.parent / "a_rgb.png") as image:
        image.resize((32, 32), Image.Resampling.NEAREST).save(catalog.parent / "a_large.png")
    edit_catalog(catalog, lambda scenes: scenes[0]["images"].update({"2026": "a_large.png"}))
    dataset = build_dataset({"catalog": str(catalog), "task": "colorization", "input_source": "1946",
                             "target_source": "2026", "patch_size": 8, "size": 8})
    assert dataset.entries[0][-1] == (0, 0, 16, 16)
    asset = Asset.parse({"path": "a_large.png", "window": [4, 6, 8, 10]}, catalog.parent)
    assert PillowReader().size(asset) == (10, 8)
    assert PillowReader().read(asset, (0, 0, 4, 4)).shape == (3, 4, 4)


def test_catalog_rejects_duplicate_ids_and_split_leakage(catalog):
    edit_catalog(catalog, lambda scenes: scenes[2].update(group="a"))
    with pytest.raises(ValueError, match="crosses dataset splits"):
        read_catalog(catalog)
    edit_catalog(catalog, lambda scenes: scenes[2].update(group="c", id="a"))
    with pytest.raises(ValueError, match="Duplicate scene"):
        read_catalog(catalog)


@pytest.mark.parametrize("changes, message", [
    ({"target_transforms": [{"name": "color_jitter"}]}, "Masks cannot"),
    ({"pairing": "unpaired"}, "Segmentation requires"),
    ({"input_transforms": [{"name": "typo"}]}, "Unknown transform"),
    ({"encoding": "classes", "num_classes": 1}, "num_classes"),
])
def test_invalid_recipes_fail_early(catalog, changes, message):
    with pytest.raises(ValueError, match=message):
        build_dataset(config(catalog, **changes))


def test_unmapped_labels_raise_instead_of_becoming_background(catalog):
    with pytest.raises(ValueError, match="Unmapped label"):
        build_dataset(config(catalog, label_maps={}))


def test_custom_image_transform_can_be_registered(catalog, monkeypatch):
    class Double(ImageTransform):
        def __call__(self, image, valid, generator):
            return image * 2, valid

    monkeypatch.setitem(IMAGE_TRANSFORMS, "double", Double)
    original = build_dataset(config(catalog))[0]
    changed = build_dataset(config(catalog, input_transforms=[{"name": "double"}]))[0]
    assert torch.equal(changed["input"], original["input"] * 2)
    assert torch.equal(changed["target"], original["target"])


def test_uint16_prepared_images_are_supported(tmp_path):
    values = np.arange(256, dtype=np.uint16).reshape(16, 16) * 257
    Image.fromarray(values).save(tmp_path / "image.tif")
    asset = Asset.parse({"path": "image.tif", "scale": 65535, "reader": "pillow"}, tmp_path)
    assert torch.equal(PillowReader().read(asset).long(), torch.from_numpy(values.astype(np.int64))[None])


def test_deterministic_downscale_filters_empty_validity_before_loading_images(catalog, monkeypatch):
    validity = (np.indices((16, 16)).sum(0) % 2).astype(np.uint8)
    Image.fromarray(validity).save(catalog.parent / "checker.png")

    def set_masks(scenes):
        for scene in scenes:
            name = scene["id"]
            scene["images"]["2026"] = {"path": f"{name}_rgb.png", "validity": "checker.png"}

    edit_catalog(catalog, set_masks)
    original = PillowReader.read

    def forbid_imagery(self, asset, box=None):
        assert not asset.path.name.endswith("_rgb.png")
        return original(self, asset, box)

    monkeypatch.setattr(PillowReader, "read", forbid_imagery)
    with pytest.raises(ValueError, match="No valid"):
        build_dataset({"catalog": str(catalog), "task": "super_resolution", "input_source": "2026",
                       "pairing": "self", "size": 16, "input_transforms": [{"name": "downscale", "factor": 4}]})


def test_binary_255_manual_masks_can_declare_their_encoding(catalog):
    path = catalog.parent / "a_manual.png"
    Image.fromarray(np.array(Image.open(path)) * 255).save(path)
    edit_catalog(catalog, lambda scenes: scenes[0]["masks"]["manual_1946"].update(ignore_values=[]))
    sample = build_dataset(config(catalog, input_source="1946", mask_sources=["manual_1946"],
                                  label_maps={"manual_1946": {"0": 0, "255": 1}}))[0]
    assert set(sample["target"].unique().tolist()) == {0., 1.}


def test_config_relative_paths_and_inspection_cli(catalog):
    recipe = catalog.parent / "recipe.json"
    recipe.write_text(json.dumps(config(Path("catalog.json"))))
    assert len(build_dataset(recipe)) == 2
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(repo / "inspect_dataset.py"), "--config", str(recipe)],
                            check=True, text=True, capture_output=True, timeout=60,
                            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    report = json.loads(result.stdout)
    assert report["examples"][0]["input"] == [3, 16, 16]


def test_large_rasters_require_explicit_windows_or_patches(catalog, monkeypatch):
    monkeypatch.setattr(PillowReader, "size", lambda self, asset: (100000, 100000))
    with pytest.raises(ValueError, match="smaller patch_size or asset.window"):
        build_dataset(config(catalog))


def test_windowed_raster_reader_and_png_masks(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    values = np.arange(256, dtype=np.uint8).reshape(16, 16)
    with rasterio.open(tmp_path / "image.tif", "w", driver="GTiff", width=16, height=16,
                       count=1, dtype="uint8", crs="EPSG:2056", transform=from_origin(100, 200, 1, 1)) as dst:
        dst.write(values, 1)
    Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(tmp_path / "labels.png")
    shared = {"window": [4, 4, 8, 8], "bounds": [104, 188, 112, 196], "crs": "EPSG:2056"}
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([{"id": "raster", "split": "train",
                                    "images": {"1946": {"path": "image.tif", "bands": [1], **shared}},
                                    "masks": {"manual": {"path": "labels.png", "reference": "1946", **shared}}}]))
    dataset = build_dataset({"catalog": str(catalog), "task": "segmentation", "input_source": "1946",
                             "mask_sources": ["manual"], "size": 4, "patch_size": 4})
    assert len(dataset) == 4
    assert torch.equal(dataset[0]["input"][0], torch.from_numpy(values[4:8, 4:8]).float() / 255)
    assert dataset[0]["target"].all()


def test_modular_dataset_cli_training_and_resume(catalog):
    repo = Path(__file__).resolve().parents[1]
    recipe = catalog.parent / "recipe.json"
    recipe.write_text(json.dumps(config(catalog)))
    experiment = json.loads((repo / "configs/baseline.json").read_text())
    experiment.update(output=str(catalog.parent / "run"), epochs=1, device="cpu")
    experiment["loss"] = {"name": "bce_dice", "kwargs": {"bce_weight": 0.5, "dice_weight": 0.5}}
    experiment["model"] = {"name": "tiny_fcn", "kwargs": {"width": 2}}
    experiment_path = catalog.parent / "experiment.json"
    experiment_path.write_text(json.dumps(experiment))
    command = [sys.executable, str(repo / "train.py"), "--config", str(experiment_path),
               "--dataset-config", str(recipe), "--loss", "dice"]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run(command, cwd=repo, env=environment, check=True, timeout=60)
    experiment["epochs"] = 2
    experiment_path.write_text(json.dumps(experiment))
    subprocess.run(command + ["--resume", str(catalog.parent / "run/last.pt")],
                   cwd=repo, env=environment, check=True, timeout=60)
    saved = json.loads((catalog.parent / "run/config.json").read_text())
    assert saved["dataset"]["input_source"] == "2026"
    assert saved["loss"] == {"name": "dice", "kwargs": {}}
    mismatch = subprocess.run(command + ["--resume", str(catalog.parent / "run/last.pt"), "--loss", "bce"],
                              cwd=repo, env=environment, text=True, capture_output=True, timeout=60)
    assert mismatch.returncode != 0 and "Resume config differs at loss" in mismatch.stderr


def test_provided_dataset_recipes_on_small_real_subset(tmp_path):
    root = Path(os.environ.get("ROOF_DATA_ROOT", "/path/not/configured"))
    if not (root / "manifest.jsonl").is_file():
        pytest.skip("Optional real-data check needs ROOF_DATA_ROOT")
    records = []
    with (root / "manifest.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            if record["split"] != "train":
                continue
            for key in ("image_path", "label_path", "validity_path"):
                if key in record and record[key]:
                    record[key] = str(root / record[key])
            records.append(record)
            if len(records) == 16:
                break
    subset = tmp_path / "real-subset.jsonl"
    subset.write_text("\n".join(json.dumps(r) for r in records))
    recipes = Path(__file__).resolve().parents[1] / "configs/datasets"
    expected = {"provided_roofs.json": ((3, 256, 256), (1, 256, 256)),
                "provided_colorization.json": ((1, 256, 256), (3, 256, 256)),
                "provided_super_resolution.json": ((3, 64, 64), (3, 256, 256))}
    for name, (input_shape, target_shape) in expected.items():
        specification = json.loads((recipes / name).read_text())
        specification["catalog"] = str(subset)
        dataset = build_dataset(specification)
        sample = dataset[0]
        assert sample["input"].shape == input_shape and sample["target"].shape == target_shape
        assert sample["valid"].any()
        if specification["task"] != "segmentation":
            assert len(dataset) == len(records)
