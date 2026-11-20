"""Download selected SWISSIMAGE HIST 1946 tiles without ML dependencies."""
import argparse
import json
import math
import sys
from pathlib import Path

from roof_segmentation.download import CAPABILITIES_URL, HttpClient, download_area, parse_capabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox", nargs=4, required=True, type=float,
                        metavar=("MIN_X", "MIN_Y", "MAX_X", "MAX_Y"), help="Area in EPSG:2056 / LV95 metres")
    parser.add_argument("--output", type=Path, required=True, help="Dedicated dataset directory")
    parser.add_argument("--resolution", type=float, default=1, help="Advertised metres/pixel (default: 1; do not use finer than 1)")
    parser.add_argument("--max-gb", type=float, default=1, help="Total tracked JPEG budget in decimal GB, including prior runs (default: 1)")
    parser.add_argument("--max-tiles", type=int, help="Maximum newly downloaded tiles this run; rerun to fetch the next batch")
    parser.add_argument("--min-free-gb", type=float, default=0.5, help="Leave this much free disk space (default: 0.5)")
    parser.add_argument("--requests-per-second", type=float, default=1, help="Sequential request rate (default: 1)")
    parser.add_argument("--retries", type=int, default=4, help="Retries for transient failures (default: 4)")
    parser.add_argument("--timeout", type=float, default=30, help="HTTP socket timeout in seconds (default: 30)")
    parser.add_argument("--verify-existing", action="store_true", help="Rehash completed files before skipping them")
    parser.add_argument("--capabilities", type=Path, help="Use saved capabilities XML instead of fetching metadata")
    parser.add_argument("--dry-run", action="store_true", help="Print tile count and an example URL; write/download no tiles")
    args = parser.parse_args()
    for key in ("resolution", "max_gb", "requests_per_second", "timeout"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"{key.replace('_', '-')} must be positive and finite")
    if args.resolution < 1:
        parser.error("1946 source resolution is 1 metre; finer requests add no source detail")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb < 0 or args.retries < 0:
        parser.error("min-free-gb and retries must be nonnegative")
    if args.max_tiles is not None and args.max_tiles < 1:
        parser.error("max-tiles must be positive")
    try:
        client = HttpClient(args.requests_per_second, args.retries, args.timeout)
        if args.capabilities:
            document = args.capabilities.expanduser().read_bytes()
        else:
            def read_metadata(response):
                document = response.read(16 * 1024 * 1024 + 1)
                if len(document) > 16 * 1024 * 1024:
                    raise ValueError("Capabilities document exceeds 16 MiB")
                return document
            document = client.get(CAPABILITIES_URL, read_metadata)
        grid = parse_capabilities(document, args.resolution)
        c0, r0, c1, r1 = grid.coverage(args.bbox)
        count = (c1 - c0 + 1) * (r1 - r0 + 1)
        print(f"{count:,} intersecting tiles; {grid.tile_width}x{grid.tile_height} pixels; {grid.resolution:g} m/pixel; EPSG:2056; time={grid.timestamp}", flush=True)
        print(f"Example GET: {grid.url(c0, r0)}", flush=True)
        print(f"JPEG budget: {args.max_gb:g} GB; free-space reserve: {args.min_free_gb:g} GB. Compressed size varies by tile.", flush=True)
        if args.dry_run:
            return 0
        result = download_area(grid, args.bbox, args.output, client, int(args.max_gb * 10**9),
                               args.max_tiles, int(args.min_free_gb * 10**9), args.verify_existing, document)
        print(json.dumps(result, indent=2), flush=True)
        return 1 if result["failed"] else 0
    except KeyboardInterrupt:
        print("Interrupted; completed tiles are saved. Rerun the same command to continue.", file=sys.stderr)
        return 130
    except (OSError, ValueError) as error:
        parser.exit(1, f"Download failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
