"""Native WebSocket CDP (Chrome DevTools Protocol) engine for BrowserClaw v09.

Zero-overhead async Chrome DevTools client using the `websockets` library.
Attaches to Chrome on port 9222 (headed UI, real profile). No Selenium,
no Playwright, no headless mode.

Core atomic primitives:
  - click(css_selector) -> bool
  - type_text(css_selector, text, human_delay_ms) -> bool
  - scroll(delta_y) -> bool
  - eval_js(expression) -> Any
  - wait_until(condition, timeout_sec) -> dict      <- state-driven wait
  - capture_bbox_screenshot(path, condition) -> str  <- proof-of-work capture
"""

import asyncio
import base64
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import websockets

from core.conditions import resolve as resolve_condition

logger = logging.getLogger("BrowserClaw.cdp")

CDP_HOST = "127.0.0.1"
CDP_PORT = 9222
CDP_VERSION = "1.3"
CMD_TIMEOUT_SEC = 30.0
EVAL_TIMEOUT_SEC = 15.0

# How often a state condition is re-probed. 250ms is the project's one and only
# wait cadence: fast enough that a page which is ready the instant we look costs
# nothing, slow enough that polling a busy main thread does not starve the very
# event loop the page is trying to run on.
POLL_INTERVAL_MS = 250

# Anchored to the repo root, not the CWD, for the same reason
# bridge/gemini_session.py anchors its state file: the worker can be started
# from anywhere, and a relative path would silently fall back to 9222.
CONTROL_FILE = Path(__file__).resolve().parents[1] / "browserclaw_control.json"

# Chrome does not always bind the debugger port on IPv4. A stock install
# started from the taskbar listens on ::1 only, and 127.0.0.1 then refuses the
# connection even though the very same debugger is alive and reachable. That
# reads exactly like "no Chrome", so both loopback families are probed and the
# one that answers is cached.
_HOST_CANDIDATES = ("127.0.0.1", "[::1]")
_RESOLVED_BASE: Optional[str] = None


def configured_port() -> int:
    """Read `browser.port` from browserclaw_control.json, defaulting to 9222.

    Without this the port in the control file was decorative: the engine always
    dialled the hardcoded 9222, so editing the config appeared to work and then
    silently did nothing. An unreadable or nonsensical value falls back rather
    than raising, because losing the debugger is worse than ignoring the config.
    """
    global CDP_PORT
    try:
        port = int(
            (json.loads(CONTROL_FILE.read_text(encoding="utf-8-sig"))
             .get("browser", {}) or {}).get("port", CDP_PORT)
        )
        if 1 <= port <= 65535:
            CDP_PORT = port
    except Exception:
        pass
    return CDP_PORT


def redact_url(url: str) -> str:
    """Strip userinfo/query/token material before a URL is logged."""
    try:
        parts = urllib.parse.urlsplit(str(url or ""))
        host = parts.hostname or ""
        try:
            port = parts.port or ""
        except ValueError:
            port = ""
        netloc = f"[{host}]" if ":" in host and not host.startswith("[") else host
        if port:
            netloc = f"{netloc}:{port}"
        return f"{parts.scheme}://{netloc}{parts.path}" if parts.scheme else netloc
    except Exception:
        return "<invalid-url>"


def validated_http_base(raw: str, *, allow_http_loopback: bool = True) -> str:
    """Validate a CDP/API base URL and return a normalised base string.

    Blocks non-http(s) schemes and embedded credentials. Remote HTTP endpoints
    are allowed only in this local debugger context; callers that send secrets
    must apply their own stricter policy.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty endpoint URL")
    parsed = urllib.parse.urlsplit(text if "://" in text else f"http://{text}")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"unsupported endpoint scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("endpoint URL must not contain credentials")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("invalid endpoint port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("endpoint port out of range")
    if not allow_http_loopback and parsed.scheme != "https":
        raise ValueError("only https:// endpoints are allowed here")
    host = parsed.hostname
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, netloc, path, "", ""))


def remote_endpoint() -> Optional[tuple[str, int]]:
    """Read and validate an optional remote CDP endpoint (Termux -> desktop)."""
    raw = (os.environ.get("BROWSERCLAW_CDP_URL") or "").strip()
    if not raw:
        return None
    try:
        base = validated_http_base(raw, allow_http_loopback=True)
    except ValueError as exc:
        logger.error("Ignoring invalid %s: %s", "BROWSERCLAW_CDP_URL", exc)
        return None
    parts = urllib.parse.urlsplit(base)
    return (parts.hostname or "", int(parts.port or CDP_PORT))


def ws_url_allowed(ws_url: str) -> bool:
    """Only accept debugger sockets belonging to the resolved CDP endpoint."""
    try:
        parts = urllib.parse.urlsplit(str(ws_url or ""))
        base = urllib.parse.urlsplit(cdp_base_url())
    except Exception:
        return False
    if parts.scheme not in ("ws", "wss") or not parts.hostname:
        return False
    if (parts.hostname, parts.port) != (base.hostname, base.port):
        return False
    # Non-loopback debugger traffic must be authenticated/encrypted in transit.
    if parts.hostname not in ("127.0.0.1", "::1", "localhost") and parts.scheme != "wss":
        return False
    return True


def _probe_base(candidate: str) -> Optional[str]:
    base = f"http://{candidate}:{CDP_PORT}"
    try:
        with urllib.request.urlopen(f"{base}/json/version", timeout=5) as resp:
            if json.loads(resp.read().decode("utf-8")).get("Browser"):
                return base
    except Exception:
        pass
    return None


def cdp_base_url(refresh: bool = False) -> str:
    """Return a reachable debugger base URL, remembering it for later calls."""
    global _RESOLVED_BASE
    if _RESOLVED_BASE and not refresh:
        return _RESOLVED_BASE
    raw = (os.environ.get("BROWSERCLAW_CDP_URL") or "").strip()
    if raw:
        try:
            _RESOLVED_BASE = validated_http_base(raw, allow_http_loopback=True)
        except ValueError as exc:
            logger.error("Invalid remote CDP URL: %s", exc)
            _RESOLVED_BASE = f"http://127.0.0.1:{CDP_PORT}"
        return _RESOLVED_BASE
    configured_port()
    for candidate in _HOST_CANDIDATES:
        base = _probe_base(candidate)
        if base:
            if base != f"http://{CDP_HOST}:{CDP_PORT}":
                logger.warning(
                    "Chrome debugger is on %s, not 127.0.0.1 — using %s",
                    candidate, base,
                )
            _RESOLVED_BASE = base
            return base
    return f"http://{CDP_HOST}:{CDP_PORT}"


def _discover_targets() -> List[Dict[str, Any]]:
    """Query the debugger's /json endpoint for available targets/tabs."""
    url = f"{cdp_base_url()}/json"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.error("CDP target discovery failed: %s", e)
        return []


def open_tab(url: str) -> Optional[Dict[str, Any]]:
    """Open a new browser tab for `url` via the debugger's /json/new endpoint.

    Needed by the autonomous loop: a platform that has no tab yet still has to
    be visited, otherwise the run would silently skip it forever. Returns the
    created target (id + url + ws) so callers can track the tab by id even
    before its URL settles; None on failure. Existing truthiness checks
    (`if not open_tab(...)`) keep working.
    """
    try:
        endpoint = (
            f"{cdp_base_url()}/json/new?{urllib.parse.quote(url, safe='')}"
        )
        req = urllib.request.Request(endpoint, method="PUT")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        logger.info("Opened tab: %s", redact_url(data.get("url", url)))
        if not data.get("id"):
            return None
        return {
            "id": data.get("id", ""),
            "title": data.get("title", ""),
            "url": data.get("url", url),
            "ws_url": data.get("webSocketDebuggerUrl", ""),
        }
    except Exception as e:
        logger.error("Could not open tab for %s: %s", url, e)
        return None


def list_page_targets() -> List[Dict[str, Any]]:
    """Return all real page tabs (title + url + ws) from the debugger port."""
    return [
        {
            "id": t.get("id", ""),
            "title": t.get("title", ""),
            "url": t.get("url", ""),
            "ws_url": t.get("webSocketDebuggerUrl", ""),
        }
        for t in _discover_targets()
        if t.get("type") == "page"
        and t.get("webSocketDebuggerUrl")
        and ws_url_allowed(t["webSocketDebuggerUrl"])
    ]


def close_tab(target_id: str) -> bool:
    """Close one page tab by target id.

    The 2-tab memory rule needs this: on a 4GB machine every extra tab costs
    real RAM, so surplus tabs are closed rather than left open.
    """
    if not target_id:
        return False
    try:
        endpoint = f"{cdp_base_url()}/json/close/{target_id}"
        with urllib.request.urlopen(endpoint, timeout=15) as resp:
            resp.read()
        logger.info("Closed tab %s", target_id)
        return True
    except Exception as e:
        logger.error("Could not close tab %s: %s", target_id, e)
        return False


def find_page_target(url_contains: str) -> Optional[Dict[str, Any]]:
    """Find the first page tab whose URL contains `url_contains`."""
    needle = url_contains.lower()
    for t in list_page_targets():
        if needle in str(t.get("url", "")).lower():
            return t
    return None


def _get_ws_url(target_id: Optional[str] = None) -> Optional[str]:
    """Return a validated WebSocket URL for target_id, else the first page."""
    targets = _discover_targets()
    if not targets:
        return None
    candidates = []
    if target_id:
        candidates.extend(t for t in targets if t.get("id") == target_id)
    candidates.extend(t for t in targets if t.get("type") == "page")
    candidates.extend(targets)
    for target in candidates:
        ws = target.get("webSocketDebuggerUrl", "")
        if ws and ws_url_allowed(ws):
            return ws
    logger.error("No trusted CDP WebSocket target found for %s", target_id or "first page")
    return None


class CDPSession:
    """A single CDP WebSocket session with message-ID tracking.

    A background reader task forwards CDP responses/events to the
    pending futures so _send_cmd can await them.
    """

    def __init__(self, ws_url: str):
        if not ws_url_allowed(ws_url):
            raise ValueError("refusing untrusted CDP WebSocket URL")
        self.ws_url = ws_url
        self.ws = None
        self._msg_id = 0
        self._pending: Dict[int, asyncio.Future] = {}
        self._reader_task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        """Open WebSocket connection to the Chrome target."""
        try:
            self.ws = await websockets.connect(self.ws_url, max_size=2**24)
            self._reader_task = asyncio.ensure_future(self._reader())
            logger.info("CDP WebSocket connected to %s", redact_url(self.ws_url))
            return True
        except Exception as e:
            logger.error("CDP WebSocket connection failed: %s", e)
            return False

    async def _reader(self) -> None:
        """Background task: read incoming messages and dispatch responses."""
        try:
            async for raw in self.ws:
                self._handle_event(raw)
        except Exception:
            # Connection closed or reader stopped
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("CDP connection closed"))
            self._pending.clear()

    def _handle_event(self, raw: Any) -> None:
        """Dispatch an incoming CDP message to its pending future."""
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            obj = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if "id" not in obj:
            return  # async event (not a command response)
        msg_id = obj["id"]
        future = self._pending.get(msg_id)
        if future and not future.done():
            if "error" in obj:
                future.set_exception(RuntimeError(obj["error"].get("message", "CDP error")))
            else:
                future.set_result(obj.get("result", {}))

    async def _send_cmd(self, method: str, params: Optional[Dict] = None) -> Dict:
        """Send a CDP command and await its response."""
        self._msg_id += 1
        msg_id = self._msg_id
        payload = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        future = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = future
        try:
            await self.ws.send(json.dumps(payload))
            return await asyncio.wait_for(future, timeout=CMD_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            raise TimeoutError(f"CDP command {method} timed out")
        finally:
            self._pending.pop(msg_id, None)

    async def close(self) -> None:
        """Close the WebSocket session and stop the reader task."""
        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reader_task = None
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
            self.ws = None


class CDPEngine:
    """Async Chrome DevTools Protocol engine.

    Usage:
        async with CDPEngine() as engine:
            await engine.click('button.submit')
            await engine.type_text('input[name=q]', 'hello')
    """

    def __init__(self, host: Optional[str] = None, port: Optional[int] = None):
        remote = remote_endpoint()
        if remote:
            self.host, self.port = remote
        else:
            self.host = host or CDP_HOST
            self.port = int(port) if port is not None else configured_port()
        self.ws_url: Optional[str] = None
        self.page_url: Optional[str] = None
        self.session: Optional[CDPSession] = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def bring_to_front(self) -> bool:
        """Focus this tab in the real browser window.

        Needed whenever the page must visibly work: Gemini will not render an
        image in a backgrounded tab for long, and Chrome throttles timers and
        rendering in hidden tabs, so a background generation can appear to
        hang and then produce nothing. Text drafting is fine in the background
        and deliberately does not call this, so the tab the user is working in
        is not stolen away for every caption.
        """
        if not self._connected:
            return False
        try:
            await self.session._send_cmd("Page.bringToFront", {})
            await asyncio.sleep(0.3)
            logger.info("Brought tab to front: %s", (self.page_url or "")[:60])
            return True
        except Exception as e:
            logger.warning("Could not bring tab to front: %s", e)
            return False

    async def connect(self, url_contains: Optional[str] = None,
                      target: Optional[Dict[str, Any]] = None) -> bool:
        """Discover target and open the WebSocket CDP session.

        With `url_contains` the engine attaches to the specific page tab whose
        URL matches (e.g. "gemini.google.com" vs "facebook.com"), which is how
        the two-tab Gemini -> Facebook pipeline switches contexts without ever
        navigating away from an existing tab.

        With `target` it attaches to a known page target by id. This is how a
        single reusable social tab is carried across platforms: the tab is
        still showing the PREVIOUS platform, so a URL match would fail even
        though the tab is right there.
        """
        if target is not None and target.get("ws_url"):
            if not ws_url_allowed(target["ws_url"]):
                logger.error("Refusing untrusted CDP target socket")
                return False
            self.ws_url = target["ws_url"]
            self.page_url = target.get("url", "")
        elif url_contains:
            target = await asyncio.to_thread(find_page_target, url_contains)
            if not target:
                logger.error("No page tab matching %r on %s:%d", url_contains, self.host, self.port)
                return False
            if not ws_url_allowed(target["ws_url"]):
                logger.error("Refusing untrusted CDP target socket")
                return False
            self.ws_url = target["ws_url"]
            self.page_url = target.get("url", "")
        else:
            self.ws_url = await asyncio.to_thread(_get_ws_url)
            if not self.ws_url:
                logger.error("No CDP target found on %s:%d", self.host, self.port)
                return False
        self.session = CDPSession(self.ws_url)
        if not await self.session.connect():
            return False
        await self._enable_domains()
        self._connected = True
        logger.info("CDPEngine connected and ready (%s)",
                    self.page_url or redact_url(self.ws_url))
        return True

    async def get_page_url(self) -> str:
        """Return the current live URL of the attached tab."""
        url = await self.eval_js("location.href")
        return url if isinstance(url, str) else (self.page_url or "")

    async def _enable_domains(self) -> None:
        """Enable required CDP domains (best-effort, non-fatal)."""
        for method in ["Runtime.enable", "DOM.enable", "Input.enable", "Page.enable"]:
            try:
                await self.session._send_cmd(method)
            except Exception:
                pass

    async def click(self, css_selector: str) -> bool:
        """Click element by CSS selector using native Input.dispatchMouseEvent.

        Only a VISIBLE, in-viewport match is clicked. `querySelector` happily
        returns a hidden duplicate (Facebook ships several "Create a post"
        nodes, only one of them on screen), and dispatching a mouse event at the
        hidden one's coordinates silently does nothing at all.
        """
        if not self._connected:
            logger.warning("CDPEngine not connected")
            return False
        sel = json.dumps(css_selector)
        point_js = (
            f"(() => {{ const nodes = document.querySelectorAll({sel}); "
            f"let best = null, bestArea = 0; "
            f"for (const el of nodes) {{ "
            f"  const r = el.getBoundingClientRect(); "
            f"  if (r.width < 2 || r.height < 2) continue; "
            f"  if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight "
            f"      || r.left > window.innerWidth) continue; "
            f"  const area = r.width * r.height; "
            f"  if (area > bestArea) {{ bestArea = area; best = el; }} }} "
            f"if (!best) return null; "
            f"best.scrollIntoView({{block: 'center', inline: 'center'}}); "
            f"const r = best.getBoundingClientRect(); "
            f"return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }})()"
        )
        return await self._click_point(point_js, css_selector)

    async def _click_point(self, rect_js: str, label: str) -> bool:
        """Resolve a JS expression to a click point and press it with real mouse events."""
        try:
            result = await self.eval_js(rect_js, timeout_sec=EVAL_TIMEOUT_SEC)
            if not isinstance(result, dict) or "x" not in result:
                logger.warning("Element not found for click: %s", label)
                return False
            x, y = result["x"], result["y"]
            for method, params in [
                ("Input.dispatchMouseEvent",
                 {"type": "mouseMoved", "x": x, "y": y}),
                ("Input.dispatchMouseEvent",
                 {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1}),
                ("Input.dispatchMouseEvent",
                 {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1}),
            ]:
                await self.session._send_cmd(method, params)
            logger.info("Clicked %s at (%d, %d)", label, int(x), int(y))
            return True
        except Exception as e:
            logger.error("CDP click failed (%s): %s", label, e)
            return False

    async def click_text(self, text: str, tag: str = "button",
                         exact: bool = True) -> bool:
        """Click the first visible element whose text matches `text`.

        Some UIs (LinkedIn's hashed class names, X's test ids) have no stable CSS
        hook for the publish button, so matching on visible label text is the
        only reliable way to press it.
        """
        if not self._connected:
            return False
        match = "===" if exact else "includes"
        js = (
            f"(() => {{ const want = {json.dumps(text)}; "
            f"const els = Array.from(document.querySelectorAll({json.dumps(tag)})); "
            f"let best = null, bestArea = Infinity; "
            f"for (const el of els) {{ "
            f"  const t = (el.innerText || '').trim(); "
            f"  if (!(t.{match}(want) && (el.offsetWidth || el.offsetHeight))) continue; "
            f"  const b = el.closest('button') || el; "
            f"  if (b.disabled || b.getAttribute('aria-disabled') === 'true') continue; "
            f"  const r = b.getBoundingClientRect(); "
            f"  if (r.width < 2 || r.height < 2) continue; "
            f"  if (r.bottom < 0 || r.top > window.innerHeight "
            f"      || r.right < 0 || r.left > window.innerWidth) continue; "
            f"  const area = r.width * r.height; "
            f"  if (area < bestArea) {{ bestArea = area; best = b; }} }} "
            f"if (!best) return null; "
            f"best.scrollIntoView({{block: 'center', inline: 'center'}}); "
            f"const rr = best.getBoundingClientRect(); "
            f"return {{x: rr.left + rr.width / 2, y: rr.top + rr.height / 2}}; }})()"
        )
        return await self._click_point(js, f"text:{text}")

    async def click_js(self, css_selector: str) -> bool:
        """Resolve the best visible match and click it INSIDE one JS eval.

        Coordinate dispatch is racy: the page can re-lay-out between the eval
        that measures a rect and the Input event that uses it, and the click
        then lands on whatever moved into those pixels (a notification bell,
        once). Resolving and calling `.click()` in a single evaluation removes
        the gap entirely.
        """
        if not self._connected:
            logger.warning("CDPEngine not connected")
            return False
        js = (
            f"(() => {{ const sel = {json.dumps(css_selector)}; "
            f"const nodes = Array.from(document.querySelectorAll(sel)); "
            f"let best = null, bestArea = 0; "
            f"for (const el of nodes) {{ "
            f"  const r = el.getBoundingClientRect(); "
            f"  if (r.width < 2 || r.height < 2) continue; "
            f"  if (r.bottom < 0 || r.right < 0 || r.top > window.innerHeight "
            f"      || r.left > window.innerWidth) continue; "
            f"  if (el.getAttribute('aria-disabled') === 'true') continue; "
            f"  const area = r.width * r.height; "
            f"  if (area > bestArea) {{ bestArea = area; best = el; }} }} "
            f"if (!best) return false; "
            f"best.scrollIntoView({{block: 'center', inline: 'center'}}); "
            f"best.click(); return true; }})()"
        )
        ok = await self.eval_js(js, timeout_sec=EVAL_TIMEOUT_SEC)
        logger.info("JS-clicked %s -> %s", css_selector, bool(ok))
        return bool(ok)

    async def click_text_js(self, text: str, tag: str = "button",
                            exact: bool = True) -> bool:
        """Same-eval text click.

        Picks the DEEPEST visible element containing `text` (an outer wrapper
        would swallow the click), then upgrades to its nearest `role="button"`
        ancestor, which is the actually pressable surface.
        """
        if not self._connected:
            return False
        match = "===" if exact else "includes"
        js = (
            f"(() => {{ const want = {json.dumps(text)}; "
            f"const els = Array.from(document.querySelectorAll({json.dumps(tag)})); "
            f"let leaf = null, bestArea = Infinity; "
            f"for (const el of els) {{ "
            f"  const t = (el.innerText || '').trim(); "
            f"  if (!(t.{match}(want) && (el.offsetWidth || el.offsetHeight))) continue; "
            f"  const r = el.getBoundingClientRect(); "
            f"  if (r.width < 2 || r.height < 2) continue; "
            f"  if (r.bottom < 0 || r.top > window.innerHeight "
            f"      || r.right < 0 || r.left > window.innerWidth) continue; "
            f"  const area = r.width * r.height; "
            f"  if (area < bestArea) {{ bestArea = area; leaf = el; }} }} "
            f"if (!leaf) return false; "
            f"let target = null; "
            f"for (let cur = leaf, i = 0; cur && i < 8; cur = cur.parentElement, i++) {{ "
            f"  if (cur.getAttribute('role') === 'button') {{ target = cur; break; }} }} "
            f"if (!target) target = leaf; "
            f"if (target.getAttribute('aria-disabled') === 'true') return false; "
            f"target.scrollIntoView({{block: 'center', inline: 'center'}}); "
            f"target.click(); return true; }})()"
        )
        ok = await self.eval_js(js, timeout_sec=EVAL_TIMEOUT_SEC)
        logger.info("JS-clicked text:%s -> %s", text, bool(ok))
        return bool(ok)

    async def paste_text(self, css_selector: str, text: str) -> bool:
        """Put text into an element the way a paste does, then verify it landed.

        `type_text` dispatches one key event per character, and long prompts
        containing newlines lose characters on the way: a 1825-char Gemini
        prompt landed as 1221 chars, and the truncated prompt then produced no
        image at all. `Input.insertText` is the same insertion path the browser
        uses for a real paste, so it is atomic and lossless.

        The readback is compared against the input rather than merely checked
        for emptiness. A partial write looks "successful" if you only test for
        non-empty text, which is exactly how a truncated prompt reaches Gemini.
        """
        if not self._connected:
            logger.warning("CDPEngine not connected")
            return False
        sel = json.dumps(css_selector)
        try:
            present = await self.eval_js(f"!!document.querySelector({sel})")
            if not present:
                logger.warning("paste_text: selector not found: %s", css_selector)
                return False

            # Focus, select everything, delete, so the insert replaces rather
            # than appends to whatever the composer already held.
            await self.eval_js(
                "(() => { const el = document.querySelector(" + sel + ");"
                " if (!el) return false; el.focus();"
                " const range = document.createRange();"
                " range.selectNodeContents(el);"
                " const s = window.getSelection(); s.removeAllRanges();"
                " s.addRange(range);"
                " try { document.execCommand('delete'); } catch (_) {}"
                " return true; })()"
            )
            await asyncio.sleep(0.1)
            await self.session._send_cmd("Input.insertText", {"text": text})
            await asyncio.sleep(0.3)

            landed = await self.eval_js(
                f"(document.querySelector({sel})?.innerText || '').trim()"
            )
            landed = landed if isinstance(landed, str) else ""

            def _norm(value: str) -> str:
                return re.sub(r"\s+", " ", value).strip()

            if _norm(landed) != _norm(text):
                logger.error(
                    "paste_text: readback mismatch in %s (sent %d, got %d)",
                    css_selector, len(text), len(landed),
                )
                return False
            logger.info(
                "Pasted %d chars into %s (readback=%d chars)",
                len(text), css_selector, len(landed),
            )
            return True
        except Exception as e:
            logger.error("CDP paste_text failed: %s", e)
            return False

    async def type_text(self, css_selector: str, text: str, human_delay_ms: int = 50) -> bool:
        """Focus element and type text, then verify the text actually landed.

        Raw `Input.dispatchKeyEvent` alone is silently dropped by Facebook's
        React-controlled contenteditable composer, so we also use
        `Input.insertText` (the same path used by real IME/paste input) and
        read the value back before reporting success.
        """
        if not self._connected:
            logger.warning("CDPEngine not connected")
            return False
        try:
            sel = json.dumps(css_selector)
            found = await self.session._send_cmd("Runtime.evaluate", {
                "expression": f"!!document.querySelector({sel})",
                "returnByValue": True
            })
            if not found.get("result", {}).get("value"):
                logger.warning("type_text: selector not found: %s", css_selector)
                return False

            await self.session._send_cmd("Runtime.evaluate", {
                "expression": f"document.querySelector({sel})?.focus(); true;",
                "returnByValue": True
            })
            await asyncio.sleep(0.15)

            for ch in text:
                key_event = {
                    "type": "keyDown",
                    "text": ch,
                    "unmodifiedText": ch,
                    "key": ch if ch.isprintable() else " ",
                    "code": f"Key{ch.upper()}",
                }
                await self.session._send_cmd("Input.dispatchKeyEvent", key_event)
                await self.session._send_cmd("Input.dispatchKeyEvent", {**key_event, "type": "keyUp"})
                await asyncio.sleep(human_delay_ms / 1000.0)

            landed = await self.eval_js(
                f"(document.querySelector({sel})?.innerText || '').trim()"
            )
            if not isinstance(landed, str) or not landed.strip():
                await self.session._send_cmd("Input.insertText", {"text": text})
                await asyncio.sleep(0.2)
                landed = await self.eval_js(
                    f"(document.querySelector({sel})?.innerText || '').trim()"
                )

            landed = landed if isinstance(landed, str) else ""
            if not landed.strip():
                logger.error("type_text: text did not land in %s", css_selector)
                return False
            logger.info(
                "Typed %d chars into %s (readback=%d chars)",
                len(text), css_selector, len(landed),
            )
            return True
        except Exception as e:
            logger.error("CDP type_text failed: %s", e)
            return False

    async def clear_element(self, css_selector: str) -> bool:
        """Clear a text field the way a user does: focus, Ctrl+A, Backspace.

        Setting `innerHTML = ''` is NOT enough for framework-controlled editors
        (React contenteditable, Quill): they keep their own model and re-render
        the old text. Real select-all + delete keystrokes clear both the DOM and
        the framework state.
        """
        if not self._connected:
            return False
        sel = json.dumps(css_selector)
        try:
            focused = await self.session._send_cmd("Runtime.evaluate", {
                "expression": f"(() => {{ const el = document.querySelector({sel}); "
                              f"if (!el) return false; el.focus(); "
                              f"return document.activeElement === el; }})()",
                "returnByValue": True,
            })
            if not focused.get("result", {}).get("value"):
                logger.warning("clear_element: could not focus %s", css_selector)
                return False

            await self.session._send_cmd("Input.dispatchKeyEvent", {
                "type": "rawKeyDown", "modifiers": 2,
                "key": "a", "code": "KeyA",
                "windowsVirtualKeyCode": 65, "nativeVirtualKeyCode": 65,
            })
            await self.session._send_cmd("Input.dispatchKeyEvent", {
                "type": "keyUp", "modifiers": 2,
                "key": "a", "code": "KeyA",
                "windowsVirtualKeyCode": 65, "nativeVirtualKeyCode": 65,
            })
            await self.session._send_cmd("Input.dispatchKeyEvent", {
                "type": "rawKeyDown", "key": "Backspace", "code": "Backspace",
                "windowsVirtualKeyCode": 8, "nativeVirtualKeyCode": 8,
            })
            await self.session._send_cmd("Input.dispatchKeyEvent", {
                "type": "keyUp", "key": "Backspace", "code": "Backspace",
                "windowsVirtualKeyCode": 8, "nativeVirtualKeyCode": 8,
            })
            await asyncio.sleep(0.15)

            remaining = await self.eval_js(
                f"(document.querySelector({sel})?.innerText || '').trim()"
            )
            left = len(remaining) if isinstance(remaining, str) else 0
            logger.info("Cleared %s (remaining=%d chars)", css_selector, left)
            return True
        except Exception as e:
            logger.error("CDP clear_element failed: %s", e)
            return False

    async def set_file_input_files(self, css_selector: str,
                                   file_paths: List[str]) -> bool:
        """Assign files through CDP without opening the operating-system picker."""
        if not self._connected or not file_paths:
            return False
        try:
            document = await self.session._send_cmd("DOM.getDocument", {
                "depth": 0,
                "pierce": True,
            })
            root_id = document.get("root", {}).get("nodeId")
            if not root_id:
                return False
            found = await self.session._send_cmd("DOM.querySelector", {
                "nodeId": root_id,
                "selector": css_selector,
            })
            node_id = found.get("nodeId")
            if not node_id:
                logger.warning("File input not found: %s", css_selector)
                return False
            await self.session._send_cmd("DOM.setFileInputFiles", {
                "nodeId": node_id,
                "files": file_paths,
            })
            logger.info("Assigned %d file(s) to %s via CDP", len(file_paths), css_selector)
            return True
        except Exception as exc:
            logger.error("CDP file assignment failed (%s): %s", css_selector, exc)
            return False

    async def press_key(self, key: str, modifiers: int = 0) -> bool:
        """Dispatch a real key press to the page.

        Enter needs a `keyDown` carrying `text: "\\r"` — a bare `rawKeyDown`
        never produces the char and frameworks like Gemini's editor ignore it.
        """
        if not self._connected:
            return False
        vk = {"Enter": 13, "Escape": 27}.get(key, 0)
        payload = {
            "type": "keyDown",
            "key": key,
            "code": key,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
            "modifiers": modifiers,
        }
        if key == "Enter":
            payload["text"] = "\r"
            payload["unmodifiedText"] = "\r"
        try:
            await self.session._send_cmd("Input.dispatchKeyEvent", payload)
            await self.session._send_cmd(
                "Input.dispatchKeyEvent", {**payload, "type": "keyUp", "text": ""}
            )
            logger.info("Pressed key %s", key)
            return True
        except Exception as e:
            logger.error("CDP press_key failed: %s", e)
            return False

    async def navigate(self, url: str, wait_sec: float = 3.0,
                       load_timeout: float = 60.0) -> bool:
        """Navigate the attached page to a URL and confirm it actually loaded.

        `Page.navigate` returning is not proof of success: a heavy SPA can leave
        the renderer wedged, and every later evaluate then times out. So after
        navigating we poll for real body content and treat a dead renderer as a
        failed navigation, which is what lets the caller replace the tab instead
        of grinding through the full per-call timeout.
        """
        if not self._connected:
            return False
        try:
            result = await self.session._send_cmd("Page.navigate", {"url": url})
            if "error" in result:
                logger.error("CDP navigate failed: %s", result["error"])
                return False
        except Exception as e:
            # A timeout here usually means the renderer is already busy, not
            # that the navigation failed; the load poll below decides.
            logger.warning("Page.navigate did not return cleanly: %s", e)
        await asyncio.sleep(wait_sec)
        deadline = time.monotonic() + load_timeout
        while time.monotonic() < deadline:
            try:
                state = await self.eval_js(
                    "({href: location.href, len: (document.body && "
                    "document.body.innerText || '').length})",
                    timeout_sec=10.0,
                )
            except Exception:
                state = None
            if isinstance(state, dict):
                if str(state.get("href", "")).startswith("chrome-error"):
                    logger.error("Navigation produced a chrome-error page")
                    return False
                if state.get("len", 0) > 300:
                    logger.info("Navigated to %s", state.get("href") or url)
                    return True
            await asyncio.sleep(2.0)
        logger.error("Page at %s never produced content within %.0fs",
                     url, load_timeout)
        return False

    async def scroll(self, delta_y: int) -> bool:
        """Scroll by delta_y pixels using synthetic mouse wheel."""
        if not self._connected:
            logger.warning("CDPEngine not connected")
            return False
        try:
            await self.session._send_cmd("Input.dispatchMouseEvent", {
                "type": "mouseWheel", "deltaY": delta_y, "deltaX": 0,
                "x": 0, "y": 0, "pointerType": "mouse",
            })
            logger.info("Scrolled delta_y=%d", delta_y)
            return True
        except Exception as e:
            logger.error("CDP scroll failed: %s", e)
            return False

    async def eval_js(self, expression: str, timeout_sec: float = EVAL_TIMEOUT_SEC,
                      await_promise: bool = False) -> Any:
        """Run Runtime.evaluate with returnByValue: true.

        The call is time-boxed: after a publish click the page can stop
        answering `Runtime.evaluate` for tens of seconds, and a single stuck
        evaluation must never stall the whole pipeline.
        """
        if not self._connected:
            return None
        try:
            coro = self.session._send_cmd("Runtime.evaluate", {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            })
            result = await asyncio.wait_for(coro, timeout=timeout_sec)
            if "exceptionDetails" in result or "exceptionDetails" in result.get("result", {}):
                logger.debug("CDP eval_js reported exceptionDetails")
                return None
            return result.get("result", {}).get("value")
        except asyncio.TimeoutError:
            logger.error("CDP eval_js timed out after %.1fs", timeout_sec)
            return None
        except Exception as e:
            logger.error("CDP eval_js failed: %s", e)
            return None

    async def wait_until(self, condition: str, timeout_sec: float = 0.0,
                         args: Optional[Dict[str, Any]] = None,
                         poll_interval_ms: int = POLL_INTERVAL_MS) -> Dict[str, Any]:
        """Block until a named state condition holds. No fixed sleep, ever.

        This is the single primitive the whole state-driven architecture rests
        on. The contract says WHAT must be true; this decides WHEN it is, by
        re-probing every `poll_interval_ms` and returning on the first truthy
        answer. A page that satisfies the condition in 900ms costs 900ms, not
        the 25s a hardcoded sleep would have burned.

        A stuck page is the reason the probe is time-boxed and the failure is
        reported rather than raised. After a publish click, `Runtime.evaluate`
        can stop answering for tens of seconds while the main thread rebuilds
        the feed. Treating that as "not yet" and continuing to poll lets the
        page recover inside the wait instead of failing the step instantly; only
        the overall deadline ends it.

        The returned dict is the evidence trail for a proof-of-work pipeline:
        `elapsed_ms` shows how long the wait really cost, so a flow that waits
        0.2s can be distinguished from one that waits 30s.
        """
        started = time.monotonic()
        result: Dict[str, Any] = {
            "condition": str(condition),
            "satisfied": False,
            "timed_out": False,
            "elapsed_ms": 0.0,
            "polls": 0,
            "probe_errors": 0,
            "timeout_sec": 0.0,
        }
        if not self._connected:
            result["error"] = "CDP session is not connected"
            return result

        try:
            cond = resolve_condition(condition)
        except KeyError as exc:
            # An unknown condition is a configuration bug, not a slow page.
            # Surface it as a hard error so it cannot masquerade as a timeout.
            result["error"] = str(exc)
            return result

        timeout = float(timeout_sec or cond.default_timeout_sec)
        result["timeout_sec"] = timeout
        probe = cond.probe_js(args)
        pre = cond.pre_js(args)

        if pre:
            try:
                await self.eval_js(pre, timeout_sec=5.0)
            except Exception as exc:
                logger.warning("Condition %s pre-hook failed: %s", condition, exc)

        interval = max(0.05, float(poll_interval_ms) / 1000.0)
        # Probe immediately, then sleep: the first check costs no interval, so
        # an already-satisfied condition returns in one round trip.
        while True:
            value = await self.eval_js(probe, timeout_sec=5.0)
            result["polls"] += 1
            if value:
                result["satisfied"] = True
                break
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                result["timed_out"] = True
                break
            await asyncio.sleep(min(interval, remaining))

        result["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        if result["satisfied"]:
            logger.info("Condition %s satisfied after %d poll(s) in %.0fms",
                        condition, result["polls"], result["elapsed_ms"])
        else:
            logger.warning("Condition %s NOT satisfied after %.1fs (%d polls, %d probe errors)",
                           condition, timeout, result["polls"], result["probe_errors"])
        return result

    async def count_images(self, min_width: int = 200) -> int:
        """Count rendered images, so a wait can target the NEWEST one.

        Used to snapshot the baseline before an action: `IMAGE_RENDERED` with
        `before=N` then only fires once image N+1 exists, instead of latching
        onto an image that was already on screen.
        """
        script = (
            "(() => { return Array.from(document.querySelectorAll('img'))"
            ".filter(i => { const r = i.getBoundingClientRect();"
            " return r.width > " + str(int(min_width)) + " && i.complete"
            " && (i.naturalWidth || 0) > 0; }).length; })()"
        )
        value = await self.eval_js(script, timeout_sec=5.0)
        return int(value) if isinstance(value, (int, float)) else 0

    async def capture_bbox_screenshot(self, path: str, selector: str = "",
                                     condition: str = "", args: Optional[Dict] = None,
                                     padding: int = 8,
                                     capture_beyond_viewport: bool = True
                                     ) -> Optional[str]:
        """Screenshot a clip rectangle from the page via `Page.captureScreenshot`.

        This replaces the old download-the-blob dance for grabbing a Gemini
        image. That path had to find a download button, await a file, then
        re-read the DOM, and every one of those steps could fail in a way that
        looked like "Gemini refused to generate".

        Clipping the already-painted pixels is strictly more robust: if the
        image is visible, the bytes are on screen, so the capture cannot fail
        for a reason unrelated to the image existing. The rect is resolved from
        a condition probe (default: the newest rendered image) or a selector.

        Returns the written path, or None with the reason logged.
        """
        if not self._connected:
            logger.error("capture_bbox_screenshot: CDP session is not connected")
            return None

        rect = None
        if condition:
            cond = resolve_condition(condition)
            rect_script = cond.rect_js(args) if hasattr(cond, "rect_js") else None
            if rect_script is None:
                # Fall back to locating the target element generically.
                rect_script = (
                    "(() => { const imgs = Array.from(document.querySelectorAll('img'))"
                    ".filter(i => { const r = i.getBoundingClientRect();"
                    " return r.width > 200 && r.height > 100 && i.complete"
                    " && (i.naturalWidth || 0) > 0; });"
                    " const el = imgs[imgs.length - 1]; if (!el) return null;"
                    " const r = el.getBoundingClientRect();"
                    " return {x: r.left, y: r.top, width: r.width, height: r.height}; })()"
                )
            rect = await self.eval_js(rect_script, timeout_sec=8.0)
        elif selector:
            rect = await self.eval_js(
                "(() => { const el = document.querySelector(" + json.dumps(selector)
                + "); if (!el) return null; el.scrollIntoView({block: 'center'});"
                " const r = el.getBoundingClientRect();"
                " return {x: r.left, y: r.top, width: r.width, height: r.height}; })()",
                timeout_sec=8.0,
            )

        if not isinstance(rect, dict) or not rect.get("width"):
            logger.error("capture_bbox_screenshot: could not resolve a bounding box")
            return None

        # Page.captureScreenshot clips in CSS pixels relative to the viewport,
        # and needs a positive scale with an integral width/height.
        pad = int(padding)
        clip = {
            "x": max(0.0, float(rect.get("x", 0.0)) - pad),
            "y": max(0.0, float(rect.get("y", 0.0)) - pad),
            "width": float(rect.get("width", 0.0)) + pad * 2,
            "height": float(rect.get("height", 0.0)) + pad * 2,
            "scale": 1.0,
        }
        clip["width"] = max(1.0, clip["width"])
        clip["height"] = max(1.0, clip["height"])
        try:
            result = await self.session._send_cmd("Page.captureScreenshot", {
                "format": "png",
                "clip": clip,
                "captureBeyondViewport": bool(capture_beyond_viewport),
            })
        except Exception as exc:
            logger.error("capture_bbox_screenshot: CDP capture failed: %s", exc)
            return None
        encoded = result.get("data", "")
        if not encoded:
            logger.error("capture_bbox_screenshot: CDP returned no image data")
            return None

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            out.write_bytes(base64.b64decode(encoded))
        except Exception as exc:
            logger.error("capture_bbox_screenshot: could not write %s: %s", out, exc)
            return None
        logger.info("Captured %s (clip %.0fx%.0f at %.0f,%.0f)",
                    out.name, clip["width"], clip["height"], clip["x"], clip["y"])
        return str(out)

    async def wait_for_selector(self, css_selector: str, timeout_sec: float = 5.0) -> bool:
        """Wait for a CSS selector to appear in the DOM."""
        if not self._connected:
            return False
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                result = await self.session._send_cmd("Runtime.evaluate", {
                    "expression": f"!!document.querySelector({json.dumps(css_selector)})",
                    "returnByValue": True
                })
                if result.get("result", {}).get("value") is True:
                    logger.info("Selector found: %s", css_selector)
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.2)
        logger.warning("Selector not found within %.1fs: %s", timeout_sec, css_selector)
        return False

    async def get_page_info(self) -> Dict[str, Any]:
        """Get page readyState, URL, and title."""
        ready_state = await self.eval_js("document.readyState")
        url = await self.eval_js("location.href") or ""
        title = await self.eval_js("document.title") or ""
        return {"ready_state": ready_state, "url": url, "title": title}

    async def check_modals(self) -> bool:
        """Check for unexpected [role='dialog'] or [aria-modal='true']."""
        result = await self.eval_js(
            "(document.querySelectorAll('[role=\"dialog\"], [aria-modal=\"true\"]').length) > 0"
        )
        return bool(result)

    async def dismiss_modal(self) -> bool:
        """Dismiss modal with Escape key event (JS + CDP fallback)."""
        try:
            await self.session._send_cmd("Input.dispatchKeyEvent", {
                "type": "keyDown", "key": "Escape", "windowsVirtualKeyCode": 27
            })
            await self.session._send_cmd("Input.dispatchKeyEvent", {
                "type": "keyUp", "key": "Escape", "windowsVirtualKeyCode": 27
            })
            logger.info("Modal dismissed via Escape")
            return True
        except Exception as e:
            logger.error("Failed to dismiss modal: %s", e)
            return False

    async def close(self) -> None:
        """Close the CDP session."""
        self._connected = False
        if self.session:
            await self.session.close()
            self.session = None

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *args):
        await self.close()