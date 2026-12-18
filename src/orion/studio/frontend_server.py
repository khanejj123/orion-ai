"""Static server for the dashboard on its own port (default http://127.0.0.1:3000).

The dashboard is plain HTML/CSS/JS (no build step, no CDN). Served here, it calls the API on another
origin (``--api``, default http://127.0.0.1:8000), which allows it through CORS. ``/config.js`` tells
the page where the API is. Only the files of ``dashboard/static`` can be read.
"""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

STATIC = Path(__file__).resolve().parent / "dashboard" / "static"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
}


def make_handler(api_base: str) -> type[BaseHTTPRequestHandler]:
    files = {p.name: p for p in STATIC.iterdir() if p.is_file()}
    config = f"window.ORION_API_BASE = {json.dumps(api_base.rstrip('/'))};\n".encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "ORIONStudioFrontend"

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            path = urlparse(self.path).path
            if path in ("/", "/studio", "/index.html"):
                self._send(200, files["index.html"].read_bytes(), "text/html; charset=utf-8")
            elif path == "/config.js":
                self._send(200, config, "application/javascript; charset=utf-8")
            elif path == "/healthz":
                self._send(200, b'{"status":"ok"}', "application/json")
            elif path.startswith("/static/") and (name := path[len("/static/") :]) in files:
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype.endswith("javascript"):
                    ctype += "; charset=utf-8"
                self._send(200, files[name].read_bytes(), ctype)
            elif path == "/favicon.ico":
                self._send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")

        do_HEAD = do_GET  # noqa: N815

        def log_message(self, fmt: str, *args: object) -> None:  # quieter than the default
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                super().log_message(fmt, *args)

    return Handler


def serve_frontend(
    host: str = "127.0.0.1", port: int = 3000, api_base: str = "http://127.0.0.1:8000"
) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(api_base))
    print(f"ORION Studio dashboard on http://{host}:{port}  (API: {api_base})", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
