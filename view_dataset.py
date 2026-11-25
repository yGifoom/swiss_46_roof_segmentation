"""Start the local dataset browser; use SSH port forwarding for remote data."""
import argparse
import errno
import getpass
import os
from pathlib import Path
import signal

from roof_segmentation.viewer.server import make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, help="Scene catalog or supplied SWISSIMAGE manifest.jsonl")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--offline", action="store_true", help="Disable public map requests; inspect local catalog assets only")
    parser.add_argument("--annotation-dir", type=Path, help="Separate directory for manual labels and training catalog (defaults to scratch when configured)")
    parser.add_argument("--sam-checkpoint", type=Path, help="Optional local SAM ViT-B checkpoint; never downloaded at runtime")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must lie between 0 and 65535")
    # Reserve the actual listening socket before importing torch or reading data.
    # A separate probe would race another process trying to use the same port.
    try:
        server, token = make_server(None, args.port, os.environ.get("ROOF_VIEWER_TOKEN"))
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            parser.exit(2, f"Port {args.port} on 127.0.0.1 is already in use. "
                        "Choose --port 0 for a free port, or --port <another-port>. "
                        "No dataset was loaded.\n")
        raise

    def stop(signum, frame):
        raise KeyboardInterrupt

    previous_handlers = {}
    try:
        for name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                signum = getattr(signal, name)
                previous_handlers[signum] = signal.signal(signum, stop)
        print(f"Reserved 127.0.0.1:{server.server_port}; loading viewer and catalog…", flush=True)
        import torch
        from roof_segmentation.viewer.service import ViewerService, WMSProvider

        if args.catalog is None:
            root = Path(os.environ.get("ROOF_DATA_ROOT", "/rcp-scratch/students/giovanni_matteo_emma/swissimage_20000"))
            if (root / "manifest.jsonl").is_file():
                args.catalog = root / "manifest.jsonl"
        torch.set_num_threads(1)
        service = ViewerService(args.catalog, WMSProvider(enabled=not args.offline))
        from roof_segmentation.viewer.labeling import LabelingService
        tool_root = Path(os.environ.get("ROOF_TOOL_ROOT", Path.cwd() / "data"))
        annotation_dir = args.annotation_dir or Path(os.environ.get("ROOF_ANNOTATION_ROOT", tool_root / "manual_annotations"))
        checkpoint = args.sam_checkpoint or Path(os.environ.get("ROOF_SAM_CHECKPOINT", tool_root / "models" / "sam_vit_b_01ec64.pth"))
        service.labeling = LabelingService(service, annotation_dir, checkpoint)
        server.service = service
        print(f"Dataset viewer (via SSH tunnel): http://127.0.0.1:8765/#token={token}", flush=True)
        print(f"Catalog scenes: {len(service.scenes)}. Images load only on demand; no dataset copies are written.", flush=True)
        ssh_host = os.environ.get("ROOF_SSH_HOST", f"{getpass.getuser()}@dhlabsrv1.epfl.ch")
        print(f"For remote use: ssh -N -L 8765:127.0.0.1:{server.server_port} {ssh_host}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped; listening socket closed.", flush=True)
    finally:
        server.server_close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
