import hashlib
import io
import json
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError

import pytest
from PIL import Image

from roof_segmentation import download as dl


@pytest.fixture
def capabilities():
    return b'''<Capabilities xmlns="http://www.opengis.net/wmts/1.0"
      xmlns:ows="http://www.opengis.net/ows/1.1"><Contents>
      <Layer><ows:Identifier>ch.swisstopo.swissimage-product_1946</ows:Identifier>
        <Dimension><ows:Identifier>Time</ows:Identifier><Default>1946</Default></Dimension>
        <TileMatrixSetLink><TileMatrixSet>2056_25</TileMatrixSet></TileMatrixSetLink>
        <ResourceURL format="image/jpeg" resourceType="tile"
          template="https://example.test/1946/{Time}/{TileMatrix}/{TileCol}/{TileRow}.jpeg"/>
      </Layer>
      <TileMatrixSet><ows:Identifier>2056_25</ows:Identifier>
        <ows:SupportedCRS>urn:ogc:def:crs:EPSG::2056</ows:SupportedCRS>
        <TileMatrix><ows:Identifier>25</ows:Identifier>
          <ScaleDenominator>3571.428571428572</ScaleDenominator>
          <TopLeftCorner>2420000 1350000</TopLeftCorner>
          <TileWidth>256</TileWidth><TileHeight>256</TileHeight>
          <MatrixWidth>1875</MatrixWidth><MatrixHeight>1250</MatrixHeight>
        </TileMatrix>
      </TileMatrixSet></Contents></Capabilities>'''


@pytest.fixture
def grid(capabilities):
    return dl.parse_capabilities(capabilities)


@pytest.fixture
def jpeg():
    out = io.BytesIO()
    Image.new("L", (256, 256), 123).save(out, format="JPEG")
    return out.getvalue()


class Response(io.BytesIO):
    def __init__(self, data, content_type="image/jpeg", length=None):
        super().__init__(data)
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        self.headers["Content-Length"] = str(len(data) if length is None else length)


class Client:
    def __init__(self, jpeg):
        self.jpeg, self.calls = jpeg, []

    def get(self, url, consume):
        self.calls.append(url)
        with Response(self.jpeg) as response:
            return consume(response)


def test_capabilities_and_exact_grid_edges(grid):
    assert grid.timestamp == "1946"
    assert grid.resolution == 1.0
    assert grid.matrix == "25"
    assert grid.url(10, 20).endswith("/1946/1946/25/10/20.jpeg")
    assert grid.coverage((2420000, 1349744, 2420256, 1350000)) == (0, 0, 0, 0)
    assert grid.coverage((2420256, 1349488, 2420512, 1349744)) == (1, 1, 1, 1)
    assert grid.bounds(1, 1) == (2420256, 1349488, 2420512, 1349744)
    with pytest.raises(ValueError, match="outside"):
        grid.coverage((0, 0, 1, 1))
    with pytest.raises(ValueError, match="positive area"):
        grid.coverage((2420000, 1350000, 2420000, 1350000))


def test_unavailable_resolution_is_rejected(capabilities):
    with pytest.raises(ValueError, match="No advertised"):
        dl.parse_capabilities(capabilities, 0.5)


def test_streamed_download_and_sidecars(tmp_path, grid, jpeg):
    path = tmp_path / "tile.jpeg"
    size, checksum = dl.fetch_tile(Client(jpeg), "https://example.test/tile", path,
                                   (256, 256), 10**6, 0)
    assert path.read_bytes() == jpeg
    assert size == len(jpeg) and checksum == hashlib.sha256(jpeg).hexdigest()
    assert not path.with_suffix(".jpeg.part").exists()
    dl.write_georeferencing(path, grid, 1, 1)
    world = [float(v) for v in path.with_suffix(".jgw").read_text().splitlines()]
    assert world == [1, 0, 0, -1, 2420256.5, 1349743.5]
    assert "EPSG:2056" in path.with_suffix(".jpeg.aux.xml").read_text()


def test_bad_payloads_do_not_publish_files(tmp_path, jpeg):
    path = tmp_path / "tile.jpeg"
    with pytest.raises(ValueError, match="Truncated"):
        dl.fetch_tile(Client(jpeg[:-2]), "url", path, (256, 256), 10**6, 0)
    assert not path.exists() and not path.with_suffix(".jpeg.part").exists()
    with pytest.raises(ValueError, match="dimensions"):
        dl.fetch_tile(Client(jpeg), "url", path, (512, 512), 10**6, 0)
    with pytest.raises(dl.BudgetReached):
        dl.fetch_tile(Client(jpeg), "url", path, (256, 256), 1, 0)
    assert not path.exists()


def test_retry_after_and_permanent_errors(monkeypatch, jpeg):
    sleeps, attempts = [], []
    headers = Message()
    headers["Retry-After"] = "7"

    def opener(request, timeout):
        attempts.append(request.full_url)
        if len(attempts) == 1:
            raise HTTPError(request.full_url, 429, "slow down", headers, None)
        return Response(jpeg)

    monkeypatch.setattr(dl, "urlopen", opener)
    monkeypatch.setattr(dl.time, "sleep", sleeps.append)
    assert dl.HttpClient(retries=1).get("https://example.test", lambda r: r.read()) == jpeg
    assert len(attempts) == 2 and 7 in sleeps

    def not_found(request, timeout):
        raise HTTPError(request.full_url, 404, "not found", headers, None)

    monkeypatch.setattr(dl, "urlopen", not_found)
    with pytest.raises(HTTPError) as error:
        dl.HttpClient().get("https://example.test", lambda r: r.read())
    assert error.value.code == 404


def test_partial_network_response_is_retried(tmp_path, monkeypatch, jpeg):
    calls = []

    def opener(request, timeout):
        calls.append(request)
        return Response(jpeg[:20] if len(calls) == 1 else jpeg, length=len(jpeg))

    monkeypatch.setattr(dl, "urlopen", opener)
    monkeypatch.setattr(dl.time, "sleep", lambda _: None)
    path = tmp_path / "tile.jpeg"
    dl.fetch_tile(dl.HttpClient(retries=1), "https://example.test", path, (256, 256), 10**6, 0)
    assert len(calls) == 2 and path.read_bytes() == jpeg


def test_resume_batches_and_total_byte_budget(tmp_path, grid, jpeg):
    bbox = (2420000, 1349744, 2420768, 1350000)  # three adjacent tiles
    client = Client(jpeg)
    first = dl.download_area(grid, bbox, tmp_path, client, max_tiles=1, min_free_bytes=0)
    assert first["downloaded"] == 1 and len(client.calls) == 1
    second = dl.download_area(grid, bbox, tmp_path, client, max_bytes=2 * len(jpeg), min_free_bytes=0)
    assert second["downloaded"] == 1 and second["skipped"] == 1
    assert second["bytes"] == 2 * len(jpeg)
    assert second["stop_reason"] == "Dataset byte budget reached"
    final = dl.download_area(grid, bbox, tmp_path, client, min_free_bytes=0)
    assert final["downloaded"] == 1 and final["skipped"] == 2
    again = dl.download_area(grid, bbox, tmp_path, client, verify_existing=True, min_free_bytes=0)
    assert again["skipped"] == 3 and again["downloaded"] == 0
    assert len(client.calls) == 3
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest) == 3
    assert all((tmp_path / record["image"]).exists() for record in manifest)


def test_corruption_recovery_and_directory_identity(tmp_path, grid, jpeg):
    bbox = (2420000, 1349744, 2420256, 1350000)
    client = Client(jpeg)
    dl.download_area(grid, bbox, tmp_path, client, min_free_bytes=0)
    path = next(tmp_path.rglob("*.jpeg"))
    damaged = bytearray(jpeg)
    damaged[30] ^= 1  # same-size corruption requires --verify-existing
    path.write_bytes(damaged)
    result = dl.download_area(grid, bbox, tmp_path, client, verify_existing=True, min_free_bytes=0)
    assert result["downloaded"] == 1 and path.read_bytes() == jpeg
    with pytest.raises(ValueError, match="different area/grid"):
        dl.download_area(grid, (2420000, 1349744, 2420512, 1350000), tmp_path, client)


def test_disk_space_limit(tmp_path, grid, jpeg, monkeypatch):
    class Disk:
        free = 1

    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _: Disk())
    client = Client(jpeg)
    result = dl.download_area(grid, (2420000, 1349744, 2420256, 1350000), tmp_path, client)
    assert result["stop_reason"] == "Free-space reserve reached"
    assert not client.calls and json.loads((tmp_path / "manifest.json").read_text()) == []


def test_control_c_preserves_manifest(tmp_path, grid, jpeg):
    class Interrupt(Client):
        def get(self, url, consume):
            if self.calls:
                raise KeyboardInterrupt
            return super().get(url, consume)

    with pytest.raises(KeyboardInterrupt):
        dl.download_area(grid, (2420000, 1349744, 2420512, 1350000), tmp_path, Interrupt(jpeg), min_free_bytes=0)
    assert len(json.loads((tmp_path / "manifest.json").read_text())) == 1
