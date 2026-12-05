"""
Loopback-only HTTP server with hardened security headers for the Datathon HR Attrition Portal.

Security properties:
  - Binds strictly to loopback interfaces (127.0.0.1 and ::1 when available), never 0.0.0.0.
  - Strict allowlist serving only '/', '/index.html', and '/hr_attrition_dashboard.html'.
  - Blocks directory listing, path traversal, and arbitrary filesystem reads.
  - Sends strict offline CSP, X-Frame-Options: DENY, X-Content-Type-Options: nosniff,
    Referrer-Policy: no-referrer, and Permissions-Policy headers.
"""
from __future__ import annotations

import argparse
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "dashboard"
ALLOWED_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/hr_attrition_dashboard.html": "hr_attrition_dashboard.html",
}

CSP_VALUE = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src data:; connect-src 'none'; frame-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'"
)


def make_handler(serve_dir: Path):
    """Build a hardened request handler locked to the allowlisted portal HTML files."""

    class SecurePortalHandler(BaseHTTPRequestHandler):
        def _send_security_headers(self) -> None:
            self.send_header("Content-Security-Policy", CSP_VALUE)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            self.send_header("Cache-Control", "no-store")

        def do_GET(self) -> None:
            clean_path = urlsplit(self.path).path
            if clean_path == "/favicon.ico":
                self.send_response(204)
                self._send_security_headers()
                self.end_headers()
                return

            target_name = ALLOWED_FILES.get(clean_path)
            if target_name is None:
                body = b"404 Not Found"
                self.send_response(404)
                self._send_security_headers()
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            file_path = (serve_dir / target_name).resolve()
            if not file_path.is_file() or file_path.parent != serve_dir.resolve():
                self.send_error(404)
                return

            data = file_path.read_bytes()
            self.send_response(200)
            self._send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_HEAD(self) -> None:
            clean_path = urlsplit(self.path).path
            target_name = ALLOWED_FILES.get(clean_path)
            if target_name is None:
                self.send_response(204 if clean_path == "/favicon.ico" else 404)
                self._send_security_headers()
                self.end_headers()
                return
            file_path = (serve_dir / target_name).resolve()
            data_len = file_path.stat().st_size
            self.send_response(200)
            self._send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(data_len))
            self.end_headers()

        def log_message(self, fmt: str, *args) -> None:
            print(f"[{self.client_address[0]}] {fmt % args}", flush=True)

    return SecurePortalHandler


class IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def serve(port: int = 8501, directory: Path = DEFAULT_DIR) -> None:
    """Start loopback-only HTTP server threads on 127.0.0.1 and ::1."""
    handler = make_handler(directory)
    servers = []

    srv_v4 = ThreadingHTTPServer(("127.0.0.1", port), handler)
    servers.append(srv_v4)

    try:
        srv_v6 = IPv6ThreadingHTTPServer(("::1", port), handler)
        servers.append(srv_v6)
    except OSError:
        pass

    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for t in threads:
        t.start()

    print(f"Secure loopback portal listening on http://localhost:{port}/ (serving {directory})", flush=True)
    try:
        while any(t.is_alive() for t in threads):
            threads[0].join(timeout=1.0)
    except KeyboardInterrupt:
        for s in servers:
            s.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hardened loopback server for Datathon portal")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORTAL_PORT", "8501")))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    ns = parser.parse_args()
    serve(port=ns.port, directory=ns.directory)
