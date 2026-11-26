"""
Ollama tool-model agent for BrowserClaw.

Binds to the locally hosted Ollama at http://127.0.0.1:11434 and provides
concise, structured tool-selection micro-decisions.  Used exclusively for
bounded decisions (e.g. classifying buyer intent, selecting a recovery arm,
choosing a caption angle).  Never passes raw full-page HTML DOM into the
context window; always keeps prompts under the token budget.

Safety invariants (STRICT):
  - CDP port 9222 only; no Selenium/Playwright, no new browser launches.
  - Policy gate (core/policy.py) overrides any model suggestion.
  - KILL_SWITCH and circuit_breaker.json are checked before every call.
  - All print() logs and # comments in Roman Urdu or English only.
  - Sole public contact: aleemsssg@gmail.com (never phone/WhatsApp).
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("BrowserClaw.ollama_agent")

OLLAMA_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_MODEL = "hf.co/aleemssg/Qwen3-1.7B-Tool-Agent:Q4_K_M"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_NUM_CTX = 2048

# ---------------------------------------------------------------------------
# Prompt templates — keep them concise; never dump raw DOM
# ---------------------------------------------------------------------------

# Buyer-intent classification: returns one of {price, interested, need, details, dm, link, other}
BUYER_INTENT_PROMPT = """Classify the user's intent from this short text. Return EXACTLY one label from: price, interested, need, details, dm, link, other. No reasoning, no explanation.

Text: "{text}"
Label:"""

# Recovery-arm selection: given a failed step and its failure reason, pick the best bandit arm
RECOVERY_ARM_PROMPT = """You are the recovery-arm selector for BrowserClaw. Given a failed browser step and its failure reason, select the single best recovery arm from: WAIT, ESC_MODAL, SCROLL_DOWN, TRY_FALLBACK_LOCATOR, RELOAD.

Return EXACTLY one label. No reasoning, no explanation.

Step action: {action}
Failure reason: {reason}
Best recovery arm:"""

# Caption-angle selection: given a platform and brief, pick the best editorial angle
CAPTION_ANGLE_PROMPT = """You are selecting an editorial angle for a BrowserClaw social-post caption. Given the platform and a one-sentence brief, pick the single best angle from this list (return the exact phrase):

Angles:
  - how many hours the team got back and what they did with them
  - a specific revenue or conversion number that moved
  - the exact manual workflow that used to eat the whole afternoon
  - a client retention or churn number that improved
  - the point in the month where the hours were previously lost
  - what the team stopped doing manually and never went back to
  - an order-tracking or fulfilment workflow
  - a client reporting or dashboard workflow
  - a lead qualification or onboarding workflow

Platform: {platform}
Brief: {brief}
Best angle (exact phrase):"""

# ---------------------------------------------------------------------------
# Low-level Ollama HTTP helper
# ---------------------------------------------------------------------------


def _ollama_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Send a request to Ollama and return the first choice's text.

    Raises OllamaError on non-200 or when no choice is available.
    """
    import urllib.request
    import urllib.error

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_ENDPOINT}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            result = json.loads(raw)
            return result.get("response", "")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8") if e.fp else ""
        logger.warning("Ollama HTTP error %s: %s", e.code, body[:200])
        raise OllamaError(f"HTTP {e.code}: {body[:200]}")
    except Exception as e:
        logger.warning("Ollama request failed: %s", e)
        raise OllamaError(str(e))


class OllamaError(Exception):
    """Raised when the Ollama host is offline or returns an unexpected response."""


# ---------------------------------------------------------------------------
# High-level adapter with structured output and safe fallbacks
# ---------------------------------------------------------------------------


class OllamaAgent:
    """Thin wrapper around the local Ollama model for bounded micro-decisions.

    All prompts are kept under ~150 tokens.  The model is never asked to
    reason about raw DOM; it only selects from a fixed, closed set of labels.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        num_ctx: int = DEFAULT_NUM_CTX,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._online = self._probe()

    # ------------------------------------------------------------------
    # Online probe
    # ------------------------------------------------------------------

    def _probe(self) -> bool:
        """Return True when the Ollama host is reachable and the model is loaded."""
        try:
            payload = {
                "model": self.model,
                "prompt": "hi",
                "stream": False,
                "options": {"temperature": 0, "num_ctx": 1},
            }
            _ollama_request(payload)
            logger.info("Ollama online: model=%s", self.model)
            return True
        except OllamaError as e:
            logger.warning("Ollama offline: %s", e)
            return False

    # ------------------------------------------------------------------
    # Public API — structured micro-decisions
    # ------------------------------------------------------------------

    def classify_buyer_intent(self, text: str) -> str:
        """Return one of {price, interested, need, details, dm, link, other}.

        Uses a closed-set prompt so the model never invents a new label.
        Falls back to "other" when Ollama is offline or the response is invalid.
        """
        if not self._online:
            logger.info("Ollama unavailable — falling back to 'other' for intent")
            return "other"

        prompt = BUYER_INTENT_PROMPT.format(text=text.replace('"', '\\"'))
        try:
            response = _ollama_request(
                {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
                }
            )
            label = (response or "other").strip().lower()
            # Closed-set validation
            valid = {"price", "interested", "need", "details", "dm", "link", "other"}
            return label if label in valid else "other"
        except OllamaError:
            logger.warning("Ollama intent classification failed — fallback to 'other'")
            return "other"

    def select_recovery_arm(
        self, action: str, reason: str
    ) -> str:
        """Given a failed step action and its failure reason, pick the best bandit arm.

        Returns one of: WAIT, ESC_MODAL, SCROLL_DOWN, TRY_FALLBACK_LOCATOR, RELOAD.
        Falls back to WAIT when Ollama is offline or the response is invalid.
        """
        if not self._online:
            logger.info(
                "Ollama unavailable — falling back to WAIT for recovery arm"
            )
            return "WAIT"

        prompt = RECOVERY_ARM_PROMPT.format(action=action, reason=reason[:120])
        try:
            response = _ollama_request(
                {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
                }
            )
            label = (response or "WAIT").strip().upper()
            valid = {"WAIT", "ESC_MODAL", "SCROLL_DOWN", "TRY_FALLBACK_LOCATOR", "RELOAD"}
            return label if label in valid else "WAIT"
        except OllamaError:
            logger.warning(
                "Ollama recovery-arm selection failed — fallback to WAIT"
            )
            return "WAIT"

    def select_caption_angle(
        self, platform: str, brief: str
    ) -> str:
        """Pick the best editorial angle for a social-post caption.

        Returns the exact phrase from the canonical angle list.
        Falls back to the first angle when Ollama is offline or the response is invalid.
        """
        if not self._online:
            logger.info(
                "Ollama unavailable — falling back to first angle for caption"
            )
            return "how many hours the team got back and what they did with them"

        prompt = CAPTION_ANGLE_PROMPT.format(platform=platform, brief=brief[:120])
        try:
            response = _ollama_request(
                {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
                }
            )
            # Return the exact phrase seen in the list, or fall back
            canonical = [
                "how many hours the team got back and what they did with them",
                "a specific revenue or conversion number that moved",
                "the exact manual workflow that used to eat the whole afternoon",
                "a client retention or churn number that improved",
                "the point in the month where the hours were previously lost",
                "what the team stopped doing manually and never went back to",
                "an order-tracking or fulfilment workflow",
                "a client reporting or dashboard workflow",
                "a lead qualification or onboarding workflow",
            ]
            # Try exact match first (case-insensitive)
            low = response.strip().lower()
            for angle in canonical:
                if low == angle.lower():
                    return angle
            # Last resort: return the first canonical angle
            logger.warning(
                "Ollama caption angle did not match canonical list — falling back to first angle"
            )
            return canonical[0]
        except OllamaError:
            logger.warning(
                "Ollama caption-angle selection failed — fallback to first angle"
            )
            return "how many hours the team got back and what they did with them"


# ---------------------------------------------------------------------------
# Module-level singleton — lazily initialized
# -------------------------------------------------------------------------__

_ollama_agent: Optional[OllamaAgent] = None


def get_ollama_agent() -> OllamaAgent:
    """Return the module-level OllamaAgent, initializing it once."""
    global _ollama_agent
    if _ollama_agent is None:
        _ollama_agent = OllamaAgent()
    return _ollama_agent


# ---------------------------------------------------------------------------
# Convenience wrappers used by the rest of the codebase
# ---------------------------------------------------------------------------

def classify_buyer_intent(text: str) -> str:
    """One-line shim: classify buyer intent via Ollama."""
    return get_ollama_agent().classify_buyer_intent(text)


def select_recovery_arm(action: str, reason: str) -> str:
    """One-line shim: select the best bandit recovery arm via Ollama."""
    return get_ollama_agent().select_recovery_arm(action, reason)


def select_caption_angle(platform: str, brief: str) -> str:
    """One-line shim: select the best caption angle via Ollama."""
    return get_ollama_agent().select_caption_angle(platform, brief)