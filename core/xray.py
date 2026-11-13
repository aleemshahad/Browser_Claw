"""Local screenshot capture (x-ray) for evidence — zero LLM.

Replaces core/doctor.take_xray with an honest name: this captures a local
viewport screenshot for human diagnosis, never for LLM consultation.
"""

import base64
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("BrowserClaw.xray")

DEFAULT_XRAY_PATH = Path("tmp_snapshots/xray.jpg")


async def capture_xray(cdp: Any, path: Path = DEFAULT_XRAY_PATH) -> Optional[str]:
    """Capture a full-viewport JPEG screenshot via CDP.

    Returns the path to the saved file, or None on failure.
    """
    try:
        result = await cdp.session._send_cmd("Page.captureScreenshot", {
            "format": "jpeg", "quality": 65,
        })
        encoded = result.get("data", "")
        if not encoded:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded))
        logger.info("X-ray captured to %s", path)
        return str(path)
    except Exception as exc:
        logger.warning("X-ray capture failed: %s", exc)
        return None