"""Screenshot-guided rescue for unresolved semantic intents."""

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from browser.cdp_engine import CDPEngine, find_page_target
from core import diagnostics

logger = logging.getLogger("nexus.doctor")
BASE = Path(__file__).resolve().parent.parent
XRAY_FILE = BASE / "tmp_snapshots" / "xray.jpg"
GEMINI_HINT = "gemini.google.com"

# The failure summary riding along in the prompt. Enough to identify the cause,
# short enough that it cannot crowd out the instruction to answer in JSON.
MAX_REASON_CHARS = 240

PROMPT_SELECTORS = [
    "rich-textarea .ql-editor",
    "div[contenteditable='true'][role='textbox']",
    "rich-textarea",
]


class Doctor:
    """Use Gemini's visual inspection as the last recovery layer."""

    async def take_xray(self, cdp: Any) -> Optional[str]:
        try:
            result = await cdp.session._send_cmd("Page.captureScreenshot", {
                "format": "jpeg", "quality": 65,
            })
            encoded = result.get("data", "")
            if not encoded:
                return None
            XRAY_FILE.parent.mkdir(parents=True, exist_ok=True)
            XRAY_FILE.write_bytes(base64.b64decode(encoded))
            return str(XRAY_FILE)
        except Exception as exc:
            logger.warning("Doctor x-ray failed: %s", exc)
            return None

    async def consult(self, cdp: Any, image_path: str, intent: str,
                      reason: str = "") -> Dict[str, str]:
        """Ask Gemini for strict JSON while leaving the social session intact.

        `reason` is a capped one-line summary of what already failed. Passing it
        is what stops the Doctor from proposing the exact click that was just
        tried and exhausted its retries: without it the model sees a screenshot
        and no history, so its best guess is the same guess three times running.
        """
        engine = CDPEngine()
        try:
            if not await engine.connect(url_contains=GEMINI_HINT):
                return {}
            prompt = (
                f"I am trying to execute intent '{intent}'. Inspect this screenshot "
                "and return strictly JSON: {\"action\": \"CLICK\", "
                "\"target_text\": \"exact text on button or element to click\"}"
            )
            if reason:
                prompt += (
                    "\nAlready attempted and failed, so do not repeat it: "
                    f"{diagnostics.capped(reason, MAX_REASON_CHARS)}"
                )
            editor = await self._find_editor(engine)
            if not editor:
                return {}
            await engine.clear_element(editor)
            if image_path:
                for selector in ("input[type='file']", "input[accept*='image' i]"):
                    if await engine.set_file_input_files(selector, [image_path]):
                        break
            if not await engine.type_text(editor, prompt, 15):
                return {}
            if not await engine.press_key("Enter"):
                return {}
            raw = await self._latest_response(engine)
            match = re.search(r"\{.*?\}", raw, re.S)
            if not match:
                return {}
            remedy = json.loads(match.group(0))
            return remedy if isinstance(remedy, dict) else {}
        except Exception as exc:
            diagnostics.log_failure(logger, "Doctor consultation failed", exc,
                                    context="consult")
            return {}
        finally:
            await engine.close()

    async def apply_remedy(self, cdp: Any, remedy: Dict[str, str]) -> bool:
        target = str(remedy.get("target_text", "")).strip()
        if not target or str(remedy.get("action", "")).upper() != "CLICK":
            return False
        return await cdp.click_text(target, tag="button, [role='button'], a, div", exact=False)

    async def _find_editor(self, engine: Any) -> Optional[str]:
        for selector in PROMPT_SELECTORS:
            if await engine.eval_js("!!document.querySelector(" + json.dumps(selector) + ")"):
                return selector
        return None

    async def _latest_response(self, engine: Any) -> str:
        value = await engine.eval_js(
            "(() => { const nodes = Array.from(document.querySelectorAll('model-response, .markdown')); "
            "for (let i = nodes.length - 1; i >= 0; i--) { const t = (nodes[i].innerText || '').trim(); "
            "if (t) return t; } return ''; })()"
        )
        return value if isinstance(value, str) else ""


_doctor = Doctor()
take_xray = _doctor.take_xray
consult = _doctor.consult
apply_remedy = _doctor.apply_remedy
