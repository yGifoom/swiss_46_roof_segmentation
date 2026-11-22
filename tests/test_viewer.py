import base64
import io
import json
import threading
from dataclasses import asdict
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
from PIL import Image

from roof_segmentation.datasets import DatasetConfig, build_dataset
from roof_segmentation.viewer.server import MAX_BODY, make_server
from roof_segmentation.viewer.service import Patch, ViewerService, WMSProvider, encode_png

torch.set_num_threads(1)


class FakeMaps:
    enabled = True

    def __init__(self):
        self.calls = []

    def fetch(self, source, bounds, size):
        self.calls.append((source, bounds, size))
        values = torch.linspace(0, 1, size[0] * size[1]).reshape(1, *size).expand(3, -1, -1).clone()
        if source == "1946":
            values = values * 0.8
        return Patch(values, torch.ones(1, *size, dtype=torch.bool), f"test {source}")

    def stats(self):
        return {"requests": len(self.calls), "cache_hits": 0, "cache_bytes": 0}


@pytest.fixture
def catalog(tmp_path):
    y, x = np.mgrid[:32, :32]
    image = np.stack((x * 8, y * 8, (x + y) * 4), axis=-1).astype(np.uint8)
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[8:24, 8:24] = 2
    labels[8:24, 8] = 1
    valid = np.ones((32, 32), dtype=np.uint8)
    valid[:8] = 0
    for name, array in (("rgb", image), ("gray", image[..., 0]), ("labels", labels), ("valid", valid)):
        Image.fromarray(array).save(tmp_path / f"{name}.png")
    bounds = [2538300, 1152600, 2538364, 1152664]
    geo = {"bounds": bounds, "crs": "EPSG:2056"}
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps([{"id": "scene", "split": "train", "aligned": True,
        "images": {"modern": {"path": "rgb.png", **geo}, "1946": {"path": "gray.png", **geo}},
        "masks": {"automatic": {"path": "labels.png", "validity": "valid.png", "valid_pixels": 768,
                                  "reference": "modern", **geo}}}]))
    return path


def recipe(catalog=None, **kwargs):
    value = {"catalog": str(catalog or "data/catalog.json"), "task": "colorization",
             "input_source": "modern", "pairing": "self", "size": 32, "seed": 42,
             "shared_transforms": [], "input_transforms": [], "target_transforms": []}
    value.update(kwargs)
    return value


def request(catalog=None, **kwargs):
    value = {"recipe": recipe(catalog), "source": "catalog:modern" if catalog else "2026",
             "reference": "none", "location": "random" if catalog else "cathedral"}
    value.update(kwargs)
    return value


def rgba(data_url):
    return np.array(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGBA"))


def test_preview_matches_actual_training_transforms(catalog):
    specification = recipe(catalog, shared_transforms=[{"name": "flip"}, {"name": "rotate90"}],
        input_transforms=[{"name": "grayscale"}, {"name": "downscale", "factor": 2, "restore_size": True},
                          {"name": "gaussian_noise", "std": 0.01}])
    training = build_dataset(specification)[0]
    service = ViewerService(catalog, FakeMaps())
    result = service.preview(request(catalog, recipe=specification))
    assert result["transformed"] == encode_png(training["input"])
    assert result["metadata"]["input_shape"] == [1, 32, 32]


def test_public_reference_has_identical_bounds_and_size():
    maps = FakeMaps()
    result = ViewerService(provider=maps).preview(request(reference="1946"))
    assert len(maps.calls) == 2
    assert maps.calls[0][1:] == maps.calls[1][1:]
    assert result["metadata"]["valid_fraction"] is None
    assert result["reference"] is not None


def test_image_coverage_stays_zero_after_noise():
    class PartialMaps(FakeMaps):
        def fetch(self, source, bounds, size):
            patch = super().fetch(source, bounds, size)
            patch.valid[:, :8] = False
            return patch

    result = ViewerService(provider=PartialMaps()).preview(request(recipe=recipe(
        input_transforms=[{"name": "gaussian_noise", "std": 0.2}])))
    assert not rgba(result["transformed"])[:8, :, :3].any()


def test_local_to_historical_comparison_uses_real_catalog_extent(catalog):
    maps = FakeMaps()
    result = ViewerService(catalog, maps).preview(request(catalog, reference="1946"))
    assert maps.calls[0][1] == tuple(result["metadata"]["bounds"])
    assert maps.calls[0][1] == (2538300., 1152600., 2538364., 1152664.)


def test_invalid_example_uses_real_bits_and_tracks_geometry(catalog):
    service = ViewerService(catalog, FakeMaps())
    specification = recipe(catalog, shared_transforms=[{"name": "flip", "vertical": 1, "horizontal": 0}])
    result = service.preview(request(catalog, location="invalid", recipe=specification))
    assert result["metadata"]["valid_fraction"] == 0.75
    original = rgba(result["overlays"]["original_invalid"])
    transformed = rgba(result["overlays"]["transformed_invalid"])
    assert np.array_equal(original[::-1], transformed)
    assert original[:8, :, 3].min() > 0 and not original[8:, :, 3].any()
    assert "classes" in result["overlays"]


def test_invalid_preset_does_not_fabricate_bits(catalog):
    Image.fromarray(np.ones((32, 32), dtype=np.uint8)).save(catalog.parent / "valid.png")
    with pytest.raises(ValueError, match="No partially invalid"):
        ViewerService(catalog, FakeMaps()).preview(request(catalog, location="invalid"))
    with pytest.raises(ValueError, match="Connect a local catalog"):
        ViewerService(provider=FakeMaps()).preview(request(location="invalid"))


def test_nearest_crop_is_explicit_and_reports_distance(catalog):
    service = ViewerService(catalog, FakeMaps())
    with pytest.raises(ValueError, match="Nearest crop"):
        service.preview(request(catalog, location="ecublens"))
    result = service.preview(request(catalog, location="ecublens", allow_nearest=True))
    assert result["metadata"]["nearest_distance_m"] > 1000


def test_recipe_roundtrip_and_display_normalization(catalog):
    service = ViewerService(catalog, FakeMaps())
    specification = recipe(catalog, input_transforms=[{"name": "grayscale"},
                                                     {"name": "normalize", "mean": [0.5], "std": [0.5]}])
    normalized, *_ = service.recipe(specification)
    assert DatasetConfig(**json.loads(json.dumps(asdict(normalized)))) == normalized
    result = service.preview(request(catalog, recipe=specification))
    clean = service.preview(request(catalog, recipe=recipe(catalog, input_transforms=[{"name": "grayscale"}])))
    assert np.max(np.abs(rgba(result["transformed"]).astype(int) - rgba(clean["transformed"]).astype(int))) <= 1
    assert result["metadata"]["tensor_range"][0] < 0


@pytest.mark.parametrize("changes", [{"size": 2048}, {"seed": -1}, {"input_transforms": [{"name": "bad"}]},
                                     {"shared_transforms": [{"name": "resize", "size": 10000}]}])
def test_preview_limits_and_unknown_transforms_are_rejected(changes):
    with pytest.raises(ValueError):
        ViewerService(provider=FakeMaps()).recipe(recipe(**changes))


def test_validation_skips_training_jitter(catalog):
    service = ViewerService(catalog, FakeMaps())
    specification = recipe(catalog, input_transforms=[{"name": "gaussian_noise", "std": 0.2}])
    clean = service.preview(request(catalog))
    validation = service.preview(request(catalog, recipe=specification, split="val"))
    assert clean["transformed"] == validation["transformed"]


def test_wms_cache_is_bounded_and_transform_edits_reuse_downloads(monkeypatch):
    provider = WMSProvider(cache_bytes=10000)
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "gray").save(buffer, format="PNG")
    payload = buffer.getvalue()

    class Response(io.BytesIO):
        class Headers:
            def get_content_type(self): return "image/png"
        headers = Headers()

    calls = []

    def get(url, consume):
        calls.append(url)
        return consume(Response(payload))

    monkeypatch.setattr(provider.client, "get", get)
    service = ViewerService(provider=provider)
    service.preview(request())
    service.preview(request(recipe=recipe(input_transforms=[{"name": "grayscale"}])))
    assert len(calls) == 1 and provider.hits == 1
    assert provider.bytes <= provider.limit


@pytest.fixture
def http_viewer(catalog):
    service = ViewerService(catalog, FakeMaps())
    server, token = make_server(service, port=0, token="test-session")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", token
    server.shutdown(); server.server_close(); thread.join(timeout=3)


def test_http_auth_static_and_recipe_export(http_viewer):
    url, token = http_viewer
    with urlopen(url) as response:
        assert b"Dataset workbench" in response.read()
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    with pytest.raises(HTTPError) as error:
        urlopen(url + "/api/state")
    assert error.value.code == 403
    headers = {"X-Viewer-Token": token, "Content-Type": "application/json"}
    with urlopen(Request(url + "/api/recipe", data=json.dumps({"recipe": recipe()}).encode(), headers=headers)) as response:
        exported = json.load(response)["recipe"]
        assert exported["input_source"] == "modern"
        assert DatasetConfig(**exported).size == (32, 32)
    headers["Origin"] = "https://example.com"
    with pytest.raises(HTTPError) as error:
        urlopen(Request(url + "/api/state", headers=headers))
    assert error.value.code == 403


def test_http_rejects_oversized_and_malformed_requests(http_viewer):
    url, token = http_viewer
    for payload, status in ((b"x" * (MAX_BODY + 1), 413), (b"not-json", 400)):
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url + "/api/preview", data=payload, headers={"X-Viewer-Token": token}))
        assert error.value.code == status


def test_random_draw_excludes_previous_scene_but_edits_keep_draw(catalog):
    scenes = json.loads(catalog.read_text())
    scenes.append({**scenes[0], "id": "another-scene"})
    catalog.write_text(json.dumps(scenes))
    service = ViewerService(catalog, FakeMaps())
    first = service.preview(request(catalog, location_seed=1))
    next_request = request(catalog, location_seed=2, exclude_scene_id=first["metadata"]["scene_id"])
    second = service.preview(next_request)
    assert first["metadata"]["scene_id"] != second["metadata"]["scene_id"]
    next_request["recipe"]["input_transforms"] = [{"name": "exposure", "stops": 1}]
    edited = service.preview(next_request)
    assert edited["metadata"]["scene_id"] == second["metadata"]["scene_id"]
    assert edited["original"] == second["original"]


def test_public_random_seed_changes_footprint():
    service = ViewerService(provider=FakeMaps())
    first = service.preview(request(location="random", location_seed=1))
    second = service.preview(request(location="random", location_seed=2))
    assert first["metadata"]["bounds"] != second["metadata"]["bounds"]


def test_public_views_find_only_geographically_matching_annotations(catalog):
    service = ViewerService(catalog, FakeMaps())
    query = request(location="custom", center=[2538332, 1152632], span_m=64)
    result = service.preview(query)
    assert result["metadata"]["has_roof_mask"]
    assert result["metadata"]["valid_fraction"] == .75
    assert "classes" in result["overlays"]
    assert "automatic" in result["metadata"]["mask_status"]
    query["source"] = "1946"
    historical = service.preview(query)
    assert not historical["metadata"]["has_roof_mask"]
    assert "classes" not in historical["overlays"]
    query["source"] = "2026"
    query["span_m"] = 128
    uncovered = service.preview(query)
    assert not uncovered["metadata"]["has_roof_mask"]
    assert "entire footprint" in uncovered["metadata"]["mask_status"]


def test_new_photometry_matches_training_and_roundtrips(catalog):
    specs = [{"name": "brightness", "factor": .9}, {"name": "contrast", "factor": 1.2},
             {"name": "exposure", "stops": -.5}, {"name": "gain", "factor": 1.2, "offset": .02},
             {"name": "gamma", "gamma": 1.4}]
    specification = recipe(catalog, input_transforms=specs)
    training = build_dataset(specification)[0]
    result = ViewerService(catalog, FakeMaps()).preview(request(catalog, recipe=specification))
    assert result["transformed"] == encode_png(training["input"])
    assert result["recipe"]["input_transforms"] == specs
