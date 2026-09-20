"""Desktop vision worker — screenshot capture and basic pyautogui helpers.

All heavy libraries are imported lazily to keep baseline RSS low on
resource-constrained machines (e.g. Core 2 Quad / 4 GB RAM).
"""

import gc
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests


class DesktopVisionWorker:
    """Capture screens, encode to JPEG, talk to a vision endpoint."""

    def __init__(
        self,
        vision_endpoint: str = "",
        vision_api_key: Optional[str] = None,
        max_dim: int = 800,
        jpeg_quality: int = 45,
        timeout_sec: float = 12.0,
        snapshot_dir: str = "tmp_snapshots",
    ):
        self.vision_endpoint = vision_endpoint.rstrip("/") if vision_endpoint else ""
        self.vision_api_key = vision_api_key
        self.max_dim = max_dim
        self.jpeg_quality = jpeg_quality
        self.timeout_sec = timeout_sec
        self.snapshot_dir = snapshot_dir
        os.makedirs(snapshot_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Lazy imports
    # ------------------------------------------------------------------

    def _import_pil(self):
        from PIL import Image, ImageGrab
        return Image, ImageGrab

    def _import_pyautogui(self):
        import pyautogui as pg
        pg.FAILSAFE = True
        pg.PAUSE = 0.1
        return pg

    # ------------------------------------------------------------------
    # Screen capture
    # ------------------------------------------------------------------

    def capture_screen(
        self,
        region: Optional[Tuple[int, int, int, int]] = None,
        save_path: Optional[str] = None,
    ) -> bytes:
        """Grab screen, downscale, return raw JPEG bytes."""
        try:
            Image, ImageGrab = self._import_pil()
        except ImportError as exc:
            return self._error_bytes(f"PIL not available: {exc}")

        try:
            if region:
                img = ImageGrab.grab(bbox=region)
            else:
                img = ImageGrab.grab()
        except OSError as exc:
            return self._error_bytes(f"ImageGrab failed (no display?): {exc}")

        w, h = img.size
        if max(w, h) > self.max_dim:
            scale = self.max_dim / max(w, h)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            img = img.resize((new_w, new_h), Image.LANCZOS)

        img = img.convert("RGB")
        buf = self._encode_jpeg(img)
        del img
        gc.collect()

        if save_path:
            with open(save_path, "wb") as f:
                f.write(buf)
            self._prune_snapshots()
        return buf

    def capture_and_encode_b64(
        self,
        region: Optional[Tuple[int, int, int, int]] = None,
        save_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return JPEG bytes as base64 string plus metadata."""
        import base64
        raw = self.capture_screen(region=region, save_path=save_path)
        if self._is_error_dict(raw):
            return raw
        is_err = raw == b""
        return {
            "ok": not is_err,
            "data": base64.b64encode(raw).decode("ascii") if not is_err else "",
            "size_bytes": len(raw),
            "path": save_path,
        }

    def ask_vision(
        self,
        prompt: str,
        region: Optional[Tuple[int, int, int, int]] = None,
        save_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """Send a screenshot + prompt to a vision API endpoint."""
        if not self.vision_endpoint:
            return {"ok": False, "error": "No vision_endpoint configured"}

        save_path = None
        if save_snapshot:
            save_path = os.path.join(self.snapshot_dir, f"vision_{int(time.time()*1000)}.jpg")

        b64_result = self.capture_and_encode_b64(region=region, save_path=save_path)
        if not b64_result.get("ok"):
            return b64_result

        headers: Dict[str, str] = {}
        if self.vision_api_key:
            headers["Authorization"] = f"Bearer {self.vision_api_key}"
        headers["Content-Type"] = "application/json"

        payload = {
            "prompt": prompt,
            "image_b64": b64_result["data"],
        }
        try:
            resp = requests.post(
                self.vision_endpoint,
                json=payload,
                headers=headers,
                timeout=(self.timeout_sec, self.timeout_sec * 2),
            )
            resp.raise_for_status()
            return {"ok": True, "response": resp.json(), "snapshot_path": save_path}
        except requests.RequestException as exc:
            return {"ok": False, "error": str(exc), "snapshot_path": save_path}

    def diagnose_error(
        self,
        context: str,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Dict[str, Any]:
        """Capture a diagnostic snapshot and return structured info."""
        save_path = os.path.join(
            self.snapshot_dir, f"diag_{int(time.time()*1000)}.jpg"
        )
        raw = self.capture_screen(region=region, save_path=save_path)
        if self._is_error_dict(raw):
            return {"ok": False, "context": context, "error": raw}
        return {
            "ok": True,
            "context": context,
            "snapshot_path": save_path,
            "size_bytes": len(raw),
        }

    # ------------------------------------------------------------------
    # pyautogui coordinate helpers
    # ------------------------------------------------------------------

    def click(
        self, x: int, y: int, clicks: int = 1, interval: float = 0.1, button: str = "left"
    ) -> Dict[str, Any]:
        try:
            pg = self._import_pyautogui()
            pg.click(x=x, y=y, clicks=clicks, interval=interval, button=button)
            return {"ok": True, "action": "click", "x": x, "y": y}
        except Exception as exc:
            return {"ok": False, "action": "click", "error": str(exc)}

    def move_to(self, x: int, y: int, duration: float = 0.5) -> Dict[str, Any]:
        try:
            pg = self._import_pyautogui()
            pg.moveTo(x, y, duration=duration)
            return {"ok": True, "action": "move_to", "x": x, "y": y}
        except Exception as exc:
            return {"ok": False, "action": "move_to", "error": str(exc)}

    def type_text(self, text: str, interval: float = 0.05) -> Dict[str, Any]:
        try:
            pg = self._import_pyautogui()
            pg.typewrite(text, interval=interval)
            return {"ok": True, "action": "type_text", "text": text}
        except Exception as exc:
            return {"ok": False, "action": "type_text", "error": str(exc)}

    def press(self, key: str) -> Dict[str, Any]:
        try:
            pg = self._import_pyautogui()
            pg.press(key)
            return {"ok": True, "action": "press", "key": key}
        except Exception as exc:
            return {"ok": False, "action": "press", "error": str(exc)}

    def hotkey(self, *keys: str) -> Dict[str, Any]:
        try:
            pg = self._import_pyautogui()
            pg.hotkey(*keys)
            return {"ok": True, "action": "hotkey", "keys": list(keys)}
        except Exception as exc:
            return {"ok": False, "action": "hotkey", "error": str(exc)}

    def get_screen_size(self) -> Dict[str, Any]:
        try:
            pg = self._import_pyautogui()
            w, h = pg.size()
            return {"ok": True, "width": w, "height": h}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _encode_jpeg(self, img) -> bytes:
        from PIL import Image
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)
        return buf.getvalue()

    @staticmethod
    def _error_bytes(msg: str) -> bytes:
        return ("ERROR:" + msg).encode("utf-8")

    @staticmethod
    def _is_error_dict(result: Any) -> bool:
        return isinstance(result, dict) and not result.get("ok", True)

    def _prune_snapshots(self, keep: int = 5) -> None:
        """Delete oldest JPEG snapshots beyond `keep` newest."""
        try:
            files = sorted(
                [
                    os.path.join(self.snapshot_dir, f)
                    for f in os.listdir(self.snapshot_dir)
                    if f.lower().endswith(".jpg")
                ],
                key=os.path.getmtime,
                reverse=True,
            )
            for old in files[keep:]:
                os.remove(old)
        except OSError:
            pass
