"""Bounded, resumable SWISSIMAGE HIST 1946 WMTS downloads (stdlib only)."""
import hashlib
import http.client
import json
import math
import shutil
import sqlite3
import struct
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LAYER = "ch.swisstopo.swissimage-product_1946"
CAPABILITIES_URL = "https://wmts.geo.admin.ch/EPSG/2056/1.0.0/WMTSCapabilities.xml"
USER_AGENT = "swiss-46-roof-segmentation/0.1 (research tile downloader)"
NS = {"w": "http://www.opengis.net/wmts/1.0", "o": "http://www.opengis.net/ows/1.1"}
MAX_TILE_BYTES = 2 * 1024 * 1024


class BudgetReached(Exception):
    """A configured byte limit or free-space reserve would be exceeded."""


@dataclass(frozen=True)
class Grid:
    matrix: str
    resolution: float
    origin_x: float
    origin_y: float
    tile_width: int
    tile_height: int
    columns: int
    rows: int
    timestamp: str
    url_template: str
    min_col: int = 0
    min_row: int = 0
    max_col: int | None = None
    max_row: int | None = None

    def url(self, col, row):
        return self.url_template.format(Time=self.timestamp, TileMatrix=self.matrix,
                                        TileCol=col, TileRow=row, Style="default")

    def bounds(self, col, row):
        left = self.origin_x + col * self.tile_width * self.resolution
        top = self.origin_y - row * self.tile_height * self.resolution
        return (left, top - self.tile_height * self.resolution,
                left + self.tile_width * self.resolution, top)

    def coverage(self, bbox):
        """Inclusive tile ranges intersecting a half-open LV95 bounding box."""
        x0, y0, x1, y1 = bbox
        if not all(math.isfinite(v) for v in bbox) or x0 >= x1 or y0 >= y1:
            raise ValueError("bbox must be finite minX minY maxX maxY with positive area")
        width, height = self.tile_width * self.resolution, self.tile_height * self.resolution
        c0 = max(self.min_col, math.floor((x0 - self.origin_x) / width))
        c1 = min(self.columns - 1, self.max_col if self.max_col is not None else self.columns - 1,
                 math.ceil((x1 - self.origin_x) / width) - 1)
        r0 = max(self.min_row, math.floor((self.origin_y - y1) / height))
        r1 = min(self.rows - 1, self.max_row if self.max_row is not None else self.rows - 1,
                 math.ceil((self.origin_y - y0) / height) - 1)
        if c0 > c1 or r0 > r1:
            raise ValueError("bbox is outside the advertised WMTS tile grid")
        return c0, r0, c1, r1


def parse_capabilities(document: bytes, resolution: float = 1.0) -> Grid:
    root = ET.fromstring(document)
    layer = next((e for e in root.findall(".//w:Layer", NS)
                  if e.findtext("o:Identifier", namespaces=NS) == LAYER), None)
    if layer is None:
        raise ValueError(f"WMTS capabilities do not advertise {LAYER}")
    resource = next((e for e in layer.findall("w:ResourceURL", NS)
                     if e.get("format") == "image/jpeg" and e.get("resourceType") == "tile"), None)
    if resource is None:
        raise ValueError("Layer has no JPEG tile endpoint")
    timestamp = next((e.findtext("w:Default", namespaces=NS)
                      for e in layer.findall("w:Dimension", NS)
                      if e.findtext("o:Identifier", namespaces=NS) == "Time"), None)
    if not timestamp:
        raise ValueError("Layer does not advertise a default time")
    sets = {e.findtext("o:Identifier", namespaces=NS): e
            for e in root.findall(".//w:Contents/w:TileMatrixSet", NS)}
    for link in layer.findall("w:TileMatrixSetLink", NS):
        matrix_set = sets.get(link.findtext("w:TileMatrixSet", namespaces=NS))
        if matrix_set is None:
            continue
        crs = matrix_set.findtext("o:SupportedCRS", namespaces=NS, default="")
        if not crs.endswith((":2056", "/2056")):
            continue
        for matrix in matrix_set.findall("w:TileMatrix", NS):
            actual_resolution = float(matrix.findtext("w:ScaleDenominator", namespaces=NS)) * 0.00028
            if not math.isclose(actual_resolution, resolution, rel_tol=1e-7):
                continue
            identifier = matrix.findtext("o:Identifier", namespaces=NS)
            origin = [float(v) for v in matrix.findtext("w:TopLeftCorner", namespaces=NS).split()]
            limits = {}
            for limit in link.findall("w:TileMatrixSetLimits/w:TileMatrixLimits", NS):
                if limit.findtext("w:TileMatrix", namespaces=NS) == identifier:
                    limits = {k: int(limit.findtext("w:" + tag, namespaces=NS)) for k, tag in
                              [("min_col", "MinTileCol"), ("max_col", "MaxTileCol"),
                               ("min_row", "MinTileRow"), ("max_row", "MaxTileRow")]}
            # Snap numerical scale-denominator roundoff to the requested grid.
            return Grid(identifier, resolution, *origin,
                        *[int(matrix.findtext("w:" + tag, namespaces=NS)) for tag in
                          ("TileWidth", "TileHeight", "MatrixWidth", "MatrixHeight")],
                        timestamp, resource.attrib["template"], **limits)
    raise ValueError(f"No advertised EPSG:2056 grid at {resolution} m/pixel")


class HttpClient:
    def __init__(self, requests_per_second=1.0, retries=4, timeout=30.0):
        self.interval = 1 / requests_per_second
        self.retries, self.timeout, self.next_request = retries, timeout, 0.0

    def get(self, url, consume):
        """Retry only transient HTTP/network errors; honour Retry-After."""
        for attempt in range(self.retries + 1):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + self.interval
            try:
                request = Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
                with urlopen(request, timeout=self.timeout) as response:
                    return consume(response)
            except (HTTPError, URLError, TimeoutError, ConnectionError, http.client.HTTPException) as error:
                if isinstance(error, HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                    error.close()
                    raise
                if attempt == self.retries:
                    if isinstance(error, HTTPError):
                        error.close()
                    raise
                delay = min(60, 2 ** attempt)
                if isinstance(error, HTTPError):
                    header = error.headers.get("Retry-After")
                    if header:
                        try:
                            delay = max(delay, float(header))
                        except ValueError:
                            try:
                                delay = max(delay, (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
                            except (TypeError, ValueError, OverflowError):
                                pass
                    error.close()
                print(f"Transient request error; retry {attempt + 1}/{self.retries} in {delay:.1f}s", file=sys.stderr, flush=True)
                time.sleep(delay)


def jpeg_dimensions(path: Path):
    """Check JPEG framing and read SOF dimensions without decoding into RAM."""
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise ValueError("Response is not a JPEG image")
        handle.seek(-2, 2)
        if handle.read(2) != b"\xff\xd9":
            raise ValueError("Truncated JPEG response")
        handle.seek(2)
        while handle.read(1) == b"\xff":
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if not marker or marker[0] in {0xD9, 0xDA}:
                break
            raw_length = handle.read(2)
            if len(raw_length) != 2:
                break
            length = struct.unpack(">H", raw_length)[0]
            if length < 2:
                break
            if marker[0] in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                frame = handle.read(5)
                if len(frame) != 5:
                    break
                height, width = struct.unpack(">HH", frame[1:])
                return width, height
            handle.seek(length - 2, 1)
    raise ValueError("JPEG has no readable image dimensions")


def fetch_tile(client, url, destination, expected_shape, remaining_bytes, min_free_bytes):
    """Stream into .part; publish only a complete, correctly sized JPEG."""
    partial = destination.with_suffix(destination.suffix + ".part")

    def consume(response):
        if response.headers.get_content_type() != "image/jpeg":
            raise ValueError(f"Expected image/jpeg, got {response.headers.get_content_type()}")
        declared = response.headers.get("Content-Length")
        expected_bytes = int(declared) if declared is not None else None
        if expected_bytes is not None and expected_bytes > min(remaining_bytes, MAX_TILE_BYTES):
            if expected_bytes > MAX_TILE_BYTES:
                raise ValueError("Tile response is unexpectedly large")
            raise BudgetReached("Dataset byte budget reached")
        total, digest = 0, hashlib.sha256()
        with partial.open("wb") as handle:
            while chunk := response.read(65536):
                total += len(chunk)
                if total > MAX_TILE_BYTES:
                    raise ValueError("Tile response is unexpectedly large")
                if total > remaining_bytes:
                    raise BudgetReached("Dataset byte budget reached")
                if shutil.disk_usage(destination.parent).free - len(chunk) < min_free_bytes:
                    raise BudgetReached("Free-space reserve reached")
                handle.write(chunk)
                digest.update(chunk)
        if expected_bytes is not None and total != expected_bytes:
            raise http.client.IncompleteRead(b"", expected_bytes - total)
        if jpeg_dimensions(partial) != expected_shape:
            raise ValueError("JPEG dimensions differ from the advertised tile size")
        partial.replace(destination)
        return total, digest.hexdigest()

    try:
        return client.get(url, consume)
    finally:
        partial.unlink(missing_ok=True)


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def write_georeferencing(path: Path, grid: Grid, col: int, row: int):
    left, _, _, top = grid.bounds(col, row)
    res = grid.resolution
    atomic_text(path.with_suffix(".jgw"), "\n".join(map(str, (res, 0, 0, -res, left + res / 2, top - res / 2))) + "\n")
    # GDAL PAM preserves the CRS as well as the corner-based affine transform.
    root = ET.Element("PAMDataset")
    ET.SubElement(root, "SRS", dataAxisToSRSAxisMapping="1,2").text = "EPSG:2056"
    ET.SubElement(root, "GeoTransform").text = ", ".join(map(str, (left, res, 0, top, 0, -res)))
    atomic_text(path.with_suffix(path.suffix + ".aux.xml"), ET.tostring(root, encoding="unicode") + "\n")


def export_manifest(connection, output):
    """Stream records from SQLite so metadata stays bounded for large datasets."""
    temporary = output / "manifest.json.tmp"
    with temporary.open("w") as handle:
        handle.write("[\n")
        first = True
        for (relative_path,) in connection.execute("SELECT path FROM tiles ORDER BY row, col"):
            if not first:
                handle.write(",\n")
            json.dump({"image": relative_path, "crs": "EPSG:2056"}, handle)
            first = False
        handle.write("\n]\n")
    temporary.replace(output / "manifest.json")


def download_area(grid, bbox, output, client, max_bytes=10**9, max_tiles=None,
                  min_free_bytes=500_000_000, verify_existing=False, capabilities=None):
    """Resume at tile granularity; budgets count total tracked JPEG bytes."""
    c0, r0, c1, r1 = grid.coverage(bbox)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # flock is released automatically after a crash; prevent concurrent writers.
    import fcntl
    with (output / ".download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another downloader is using this output directory") from error
        with sqlite3.connect(output / "downloads.sqlite3") as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
            connection.execute("CREATE TABLE IF NOT EXISTS tiles (col INTEGER, row INTEGER, path TEXT, url TEXT, bytes INTEGER, sha256 TEXT, PRIMARY KEY (col, row))")
            identity = json.dumps({"layer": LAYER, "grid": asdict(grid), "bbox": list(bbox)}, sort_keys=True)
            previous = connection.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if previous and previous[0] != identity:
                raise ValueError("Output directory belongs to a different area/grid; choose a new --output")
            connection.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (identity,))
            connection.commit()
            atomic_text(output / "source.json", json.dumps(json.loads(identity), indent=2) + "\n")
            if capabilities is not None:
                atomic_text(output / "capabilities.xml", capabilities.decode("utf-8"))
            downloaded = skipped = failures = 0
            used = connection.execute("SELECT COALESCE(SUM(bytes), 0) FROM tiles").fetchone()[0]
            reason = "area complete"
            try:
                for row in range(r0, r1 + 1):
                    for col in range(c0, c1 + 1):
                        relative = f"tiles/{grid.matrix}/{col}/{row}.jpeg"
                        path = output / relative
                        record = connection.execute("SELECT bytes, sha256 FROM tiles WHERE col=? AND row=?", (col, row)).fetchone()
                        if record and path.is_file() and path.stat().st_size == record[0]:
                            if not verify_existing or file_sha256(path) == record[1]:
                                write_georeferencing(path, grid, col, row)
                                skipped += 1
                                continue
                        if record:
                            connection.execute("DELETE FROM tiles WHERE col=? AND row=?", (col, row))
                            connection.commit()
                            used -= record[0]
                            record = None
                        if max_tiles is not None and downloaded >= max_tiles:
                            raise BudgetReached("Per-run tile limit reached")
                        remaining = max_bytes - used
                        if remaining <= 0:
                            raise BudgetReached("Dataset byte budget reached")
                        if shutil.disk_usage(output).free < min_free_bytes + MAX_TILE_BYTES:
                            raise BudgetReached("Free-space reserve reached")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            size, checksum = fetch_tile(client, grid.url(col, row), path,
                                                        (grid.tile_width, grid.tile_height), remaining, min_free_bytes)
                            write_georeferencing(path, grid, col, row)
                        except (HTTPError, URLError, TimeoutError, ConnectionError, http.client.HTTPException, ValueError) as error:
                            failures += 1
                            print(f"Failed tile {col}/{row}: {error}", file=sys.stderr, flush=True)
                            continue
                        connection.execute("INSERT OR REPLACE INTO tiles VALUES (?, ?, ?, ?, ?, ?)",
                                           (col, row, relative, grid.url(col, row), size, checksum))
                        connection.commit()
                        used += size
                        downloaded += 1
                        print(f"Downloaded {downloaded}: {col}/{row}; tracked imagery {used / 10**9:.3f} GB", flush=True)
            except BudgetReached as error:
                reason = str(error)
            finally:
                export_manifest(connection, output)
            return {"downloaded": downloaded, "skipped": skipped, "failed": failures,
                    "bytes": used, "stop_reason": reason, "manifest": str(output / "manifest.json")}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()
