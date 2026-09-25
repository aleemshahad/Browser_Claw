"""Native WebSocket CDP (Chrome DevTools Protocol) engine for NEXUS v09.

Zero-overhead async Chrome DevTools client using the `websockets` library.
Attaches to Chrome on port 9222 (headed UI, real profile). No Selenium,
no Playwright, no headless mode.

Core atomic primitives:
  - click(css_selector) -> bool
  - type_text(css_selector, text, human_delay_ms) -> bool
  - scroll(delta_y) -> bool
  - eval_js(expression) -> Any
  - wait_for_selector(css_selector, timeout_sec) -> bool
"""

import asyncio
import json
import logging
import time
import urllib.request
from typing import Any, Dict, List, Optional

import websockets

logger = logging.getLogger("nexus.cdp")

CDP_HOST = "127.0.0.1"
CDP_PORT = 9222
CDP_VERSION = "1.3"
CMD_TIMEOUT_SEC = 30.0


def _discover_targets() -> List[Dict[str, Any]]:
    """Query http://127.0.0.1:9222/json for available targets/tabs."""
    url = f"http://{CDP_HOST}:{CDP_PORT}/json"
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.error("CDP target discovery failed: %s", e)
        return []


def _get_ws_url(target_id: Optional[str] = None) -> Optional[str]:
    """Return WebSocket URL for the first page target (or target_id)."""
    targets = _discover_targets()
    if not targets:
        return None
    # Prefer a "page" target (a real tab)
    for t in targets:
        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
            return t["webSocketDebuggerUrl"]
    if target_id:
        for t in targets:
            if t.get("id") == target_id and t.get("webSocketDebuggerUrl"):
                return t["webSocketDebuggerUrl"]
    target = next((t for t in targets if t.get("webSocketDebuggerUrl")), None)
    return target["webSocketDebuggerUrl"] if target else None


class CDPSession:
    """A single CDP WebSocket session with message-ID tracking.

    A background reader task forwards CDP responses/events to the
    pending futures so _send_cmd can await them.
    """

    def __init__(self, ws_url: str):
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
            logger.info("CDP WebSocket connected to %s", self.ws_url)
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

    def __init__(self, host: str = CDP_HOST, port: int = CDP_PORT):
        self.host = host
        self.port = port
        self.ws_url: Optional[str] = None
        self.session: Optional[CDPSession] = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self) -> bool:
        """Discover target and open the WebSocket CDP session."""
        self.ws_url = _get_ws_url()
        if not self.ws_url:
            logger.error("No CDP target found on %s:%d", self.host, self.port)
            return False
        self.session = CDPSession(self.ws_url)
        if not await self.session.connect():
            return False
        await self._enable_domains()
        self._connected = True
        logger.info("CDPEngine connected and ready")
        return True

    async def _enable_domains(self) -> None:
        """Enable required CDP domains (best-effort, non-fatal)."""
        for method in ["Runtime.enable", "DOM.enable", "Input.enable", "Page.enable"]:
            try:
                await self.session._send_cmd(method)
            except Exception:
                pass

    async def click(self, css_selector: str) -> bool:
        """Click element by CSS selector using native Input.dispatchMouseEvent."""
        if not self._connected:
            logger.warning("CDPEngine not connected")
            return False
        try:
            rect_js = (
                f"(() => {{ const el = document.querySelector({json.dumps(css_selector)}); "
                f"if (!el) return null; const r = el.getBoundingClientRect(); "
                f"return {{x: r.left + r.width/2, y: r.top + r.height/2}}; }})();"
            )
            result = await self.session._send_cmd("Runtime.evaluate", {
                "expression": rect_js, "returnByValue": True
            })
            rect = result.get("result", {}).get("value")
            if not rect:
                logger.warning("Element not found for click: %s", css_selector)
                return False
            x, y = rect["x"], rect["y"]
            for method, params in [
                ("Input.dispatchMouseEvent",
                 {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1}),
                ("Input.dispatchMouseEvent",
                 {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1}),
            ]:
                await self.session._send_cmd(method, params)
            logger.info("Clicked %s at (%d, %d)", css_selector, x, y)
            return True
        except Exception as e:
            logger.error("CDP click failed: %s", e)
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

    async def navigate(self, url: str, wait_sec: float = 3.0) -> bool:
        """Navigate the attached page to a URL and confirm it loaded."""
        if not self._connected:
            return False
        try:
            result = await self.session._send_cmd("Page.navigate", {"url": url})
            if "error" in result:
                logger.error("CDP navigate failed: %s", result["error"])
                return False
            await asyncio.sleep(wait_sec)
            current = await self.eval_js("location.href")
            logger.info("Navigated to %s", current or url)
            return bool(current and not str(current).startswith("chrome-error"))
        except Exception as e:
            logger.error("CDP navigate failed: %s", e)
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

    async def eval_js(self, expression: str) -> Any:
        """Run Runtime.evaluate with returnByValue: true."""
        if not self._connected:
            return None
        try:
            result = await self.session._send_cmd("Runtime.evaluate", {
                "expression": expression, "returnByValue": True
            })
            if "exceptionDetails" in result.get("result", {}):
                return None
            return result.get("result", {}).get("value")
        except Exception as e:
            logger.error("CDP eval_js failed: %s", e)
            return None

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