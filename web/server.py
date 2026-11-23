"""Stdlib HTTP server for the BrowserClaw Control Panel.

Why `http.server` and not Flask:

* `requirements.txt` pins a deliberately tiny dependency set for low-end
  hardware (the project targets a Core 2 Quad / 4 GB). Adding a web framework
  would mean five new transitive packages for one page and a handful of JSON
  endpoints.
* Importing Flask costs roughly 80-150 MB of RSS. `http.server` costs nothing
  because it is stdlib.
* The panel is single-user, localhost-only, and serves one HTML file. That does
  not justify a framework.

The server is intentionally thin: it validates the request, hands off to
`panel.config_store`, and returns JSON. All policy about what a field means
lives in the store, next to the declared consumer.
"""

import json
import logging
import mimetypes
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from web import config_store

logger = logging.getLogger("BrowserClaw.web")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# A localhost control panel can rewrite the config that drives a browser
# automation agent. Binding to 127.0.0.1 stops the network; rejecting foreign
# Host/Origin headers stops a malicious web page from reaching us through DNS
# rebinding, which is the realistic local attack.
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
MAX_BODY = 512 * 1024


class PanelHandler(BaseHTTPRequestHandler):
    server_version = "NEXUSPanel/1.0"
    protocol_version = "HTTP/1.1"

    # -- plumbing -----------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), fmt % args)

    def _expected_port(self) -> Optional[int]:
        return getattr(self.server, "bound_port", None)

    def _split_authority(self, value: str) -> Tuple[str, Optional[int]]:
        value = (value or "").strip()
        if value.startswith("["):
            host, _, rest = value[1:].partition("]")
            port_text = rest[1:] if rest.startswith(":") else ""
        else:
            host, sep, port_text = value.partition(":")
            if not sep:
                port_text = ""
        host = host.lower().rstrip(".")
        if not port_text:
            return host, None
        try:
            return host, int(port_text)
        except ValueError:
            return host, -1

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip()
        if not host:
            return True  # HTTP/1.0 client
        name, port = self._split_authority(host)
        expected = self._expected_port()
        return name in ALLOWED_HOSTS and (port is None or port == expected)

    def _origin_ok(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return True  # Non-browser clients do not send Origin.
        try:
            parts = urllib.parse.urlsplit(origin)
        except ValueError:
            return False
        name, port = self._split_authority(parts.netloc)
        expected = self._expected_port()
        if port is None:
            port = 80 if parts.scheme == "http" else 443
        return (parts.scheme == "http" and name in ALLOWED_HOSTS
                and port == expected)

    def _content_type_ok(self) -> bool:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0]
        return ctype.strip().lower() == "application/json"

    def _guard(self) -> bool:
        if self._host_ok() and self._origin_ok():
            return True
        self._send_json(403, {"ok": False,
                              "error": "request rejected: non-localhost origin"})
        return False

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        body = path.read_bytes()
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    # -- routes -------------------------------------------------------------

    def _query(self) -> Dict[str, str]:
        """Query parameters as a dict. One pair per key, no URL decoding games."""
        pairs = {}
        for chunk in urlparse(self.path).query.split("&"):
            if not chunk:
                continue
            key, _, value = chunk.partition("=")
            pairs[key] = value
        return pairs

    def _get_state(self) -> None:
        self._send_json(200, config_store.read_state())

    def _get_runtime(self) -> None:
        self._send_json(200, {"ok": True, "runtime": config_store.runtime_report()})

    def _get_role_skills(self) -> None:
        key = self._query().get("role_key", "")
        self._send_json(200, {
            "ok": True,
            "role_key": key,
            "skill_ids": config_store.role_skills(key),
        })

    def _get_file(self) -> None:
        """Read a config file back exactly as BrowserClaw reads it.

        Read-only and limited to a fixed set of names, so this cannot become a
        path traversal.
        """
        name = self._query().get("name", "")
        target = {
            "browserclaw_control": config_store.BROWSERCLAW_CONTROL,
            "persona": config_store.PERSONA_FILE,
            "default_config": config_store.DEFAULT_CONFIG,
        }.get(name)
        if not target:
            self._send_json(400, {"ok": False, "error": "unknown file"})
            return
        exists = Path(target).is_file()
        self._send_json(200, {
            "ok": True,
            "path": str(target),
            "exists": exists,
            "content": Path(target).read_text(encoding="utf-8-sig") if exists else "",
        })

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        if not self._guard():
            return
        route = urlparse(self.path).path
        handlers = {
            "/": lambda: self._send_file(STATIC_DIR / "index.html"),
            "/index.html": lambda: self._send_file(STATIC_DIR / "index.html"),
            "/api/state": self._get_state,
            "/api/runtime": self._get_runtime,
            "/api/role-skills": self._get_role_skills,
            "/api/file": self._get_file,
        }
        try:
            handler = handlers.get(route)
            if handler is None:
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            handler()
        except Exception as exc:
            logger.exception("GET %s failed", route)
            self._send_json(500, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        if not self._guard():
            return
        if not self._content_type_ok():
            self._send_json(415, {"ok": False,
                                  "error": "Content-Type must be application/json"})
            return
        route = urlparse(self.path).path

        try:
            payload = self._read_body()
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        try:
            result = self._dispatch(route, payload)
        except config_store.ConfigError as exc:
            # A validation rejection is the user's input, not a server fault.
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        except Exception as exc:
            logger.exception("POST %s failed", route)
            self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if result is None:
            self._send_json(404, {"ok": False, "error": "not found"})
            return

        self._send_json(200, result)
        if route == "/api/shutdown":
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _dispatch(self, route: str, payload: Dict[str, Any]) -> Any:
        """Run the store call for this route, or None if the route is unknown."""
        if route == "/api/config":
            return config_store.save_fields(payload.get("values") or {})
        if route == "/api/role":
            return config_store.save_role(
                payload.get("role_key", ""), payload.get("patch") or {})
        if route == "/api/role-skills":
            return config_store.set_role_skills(
                payload.get("role_key", ""), payload.get("skill_ids") or [])
        if route == "/api/shutdown":
            return {"ok": True, "stopping": True}
        return None


def serve(host: str = "127.0.0.1", port: int = 8770) -> None:
    """Start the panel and block until interrupted."""
    httpd = ThreadingHTTPServer((host, port), PanelHandler)
    httpd.bound_port = httpd.server_address[1]
    httpd.daemon_threads = True
    shown = "localhost" if host in ("127.0.0.1", "") else host
    print(f"BrowserClaw Control Panel -> http://{shown}:{port}/")
    print("  loads and writes the real config; Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping panel")
    finally:
        httpd.server_close()
