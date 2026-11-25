"""Loopback HTTP server: dataset inspection and isolated manual annotations."""
import hmac
import json
import secrets
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

STATIC = Path(__file__).parent / "static"
MAX_BODY = 256 * 1024


def make_server(service, port=8765, token=None):
    token = token or secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Tokens/recipe payloads never enter access logs.

        def send_content(self, status, body, content_type="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authorized(self):
            origin = self.headers.get("Origin")
            if origin:
                parsed = urlsplit(origin)
                host = urlsplit("//" + self.headers.get("Host", ""))
                if (parsed.hostname not in {"127.0.0.1", "localhost"}
                        or parsed.netloc.lower() != host.netloc.lower()):
                    self.send_content(403, {"error": "Only the local viewer origin may access this API"})
                    return False
            if not hmac.compare_digest(self.headers.get("X-Viewer-Token", ""), token):
                self.send_content(403, {"error": "Open the viewer URL printed by the server (including its #token fragment)"})
                return False
            return True

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/state":
                if self.authorized():
                    self.send_content(200, server.service.state())
                return
            if path in {"/api/labeling/state", "/api/labeling/catalog"}:
                if not self.authorized():
                    return
                labeling = getattr(server.service, "labeling", None)
                if labeling is None:
                    self.send_content(400, {"error": "Start view_dataset.py to enable the labeling workspace"})
                elif path.endswith("/state"):
                    self.send_content(200, labeling.state())
                else:
                    self.send_content(200, labeling._index())
                return
            files = {"/": ("index.html", "text/html; charset=utf-8"),
                     "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
                     "/viewer.css": ("viewer.css", "text/css; charset=utf-8"),
                     "/label": ("label.html", "text/html; charset=utf-8"),
                     "/label.js": ("label.js", "text/javascript; charset=utf-8"),
                     "/label.css": ("label.css", "text/css; charset=utf-8")}
            if path in files:
                name, mime = files[path]
                self.send_content(200, (STATIC / name).read_bytes(), mime)
            else:
                self.send_content(404, {"error": "Not found"})

        def do_POST(self):
            if not self.authorized():
                return
            if self.path not in {"/api/preview", "/api/recipe", "/api/labeling/open", "/api/labeling/propose", "/api/labeling/save", "/api/labeling/reference", "/api/labeling/output"}:
                self.send_content(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    self.send_content(413, {"error": "JSON request must fit in 256 KiB"})
                    return
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Request must be a JSON object")
                if self.path.startswith("/api/labeling/"):
                    labeling = getattr(server.service, "labeling", None)
                    if labeling is None:
                        raise ValueError("Start view_dataset.py to enable manual labeling")
                    operation = self.path.rsplit("/", 1)[1]
                    result = getattr(labeling, operation)(request)
                elif self.path == "/api/recipe":
                    config, *_ = server.service.recipe(request["recipe"])
                    result = {"recipe": asdict(config)}
                else:
                    result = server.service.preview(request)
                self.send_content(200, result)
            except (ValueError, TypeError, KeyError) as error:
                self.send_content(getattr(error, "status_code", 400), {"error": str(error)})
            except (OSError, TimeoutError) as error:
                self.send_content(502, {"error": str(error)})
            except Exception:
                self.send_content(500, {"error": "Preview failed; inspect the server terminal for details"})
                import traceback
                traceback.print_exc()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.service = service
    server.daemon_threads = True
    return server, token
