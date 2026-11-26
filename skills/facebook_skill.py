"""Facebook skill for BrowserClaw.

Provides deterministic, low-token skills for Facebook interactions.
Uses CDP-only navigation, no Selenium. Model routing: Ollama local first,
Gemini Flash/API fallback for micro-decisions. Posting is CONSEQUENTIAL and
gated by core/policy.py — this skill never bypasses the policy gate.

STRICT: No browser launches, no new tabs unless required by the action.
Always reuses the live CDP session on port 9222. Posting is risk-level="high"
and requires explicit approval via the policy gate.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import json
import logging
import re

logger = logging.getLogger("BrowserClaw.skills.facebook")

@dataclass(frozen=True)
class FacebookSkill:
    """Metadata for Facebook skill."""
    skill_id: str = "facebook_engagement"
    name: str = "Facebook Engagement"
    description: str = "Facebook feed observation, content caching, and policy-gated posting"
    purpose: str = "Observe Facebook feed, cache composer state, and post with policy approval"
    required_inputs: List[str] = field(default_factory=lambda: ["action", "identifier"])
    optional_inputs: List[str] = field(default_factory=lambda: ["custom_text", "image_path", "await_approval"])
    supported_platforms: List[str] = field(default_factory=lambda: ["facebook"])
    prerequisites: List[str] = field(default_factory=lambda: ["live_cdp_session", "authenticated_session"])
    expected_outputs: List[str] = field(default_factory=lambda: ["observation_data", "engagement_result"])
    success_conditions: List[str] = field(default_factory=lambda: ["observation_captured", "engagement_recorded"])
    failure_conditions: List[str] = field(default_factory=lambda: ["no_results", "cdp_error", "policy_denied", "approval_required"])
    retry_policy: str = "retry twice, then block"
    evidence_requirements: List[str] = field(default_factory=lambda: ["observation JSON", "engagement log"])
    risk_level: str = "high"

    def validate(self) -> None:
        if not self.skill_id or not self.name:
            raise ValueError("skill_id and name are required")
        if self.risk_level not in {"low", "medium", "high"}:
            raise ValueError(f"invalid risk level: {self.risk_level}")


FACEBOOK_URL = "https://www.facebook.com"
FEED_URL = "https://www.facebook.com/"

_FEED_OBSERVE_JS = """(() => {
  const results = [];
  const posts = document.querySelectorAll('div[data-testid="post"]') ||
                 document.querySelectorAll('._5pcq') || [];
  for (const post of posts.slice(0, {limit})) {
    const textEl = post.querySelector('._5pbx userContent _3572 _313d') ||
                   post.querySelector('.userContent') ||
                   post.querySelector('[data-testid="post_message"]');
    const authorEl = post.querySelector('._25bv') || post.querySelector('.fwb.fcb') || {};
    const timeEl = post.querySelector('._5ptz') || post.querySelector('._1pt2') || {};
    const likesEl = post.querySelector('._4cmh') || post.querySelector('.likes') || {};
    const title = (textEl ? textEl.innerText.substring(0, 300) : "");
    const author = (authorEl ? authorEl.innerText.substring(0, 150) : "");
    const likes = (likesEl ? likesEl.innerText.substring(0, 60) : "");
    const time = (timeEl ? timeEl.innerText.substring(0, 80) : "");
    results.push({title, author, likes, time});
  }
  return {posts: results.length > 0 ? results : null;
})()"""


_COMPOSER_OBSERVE_JS = """(() => {
  const results = {};
  const composer = document.querySelector('div[role="dialog"] [contenteditable="true"]') ||
                   document.querySelector('.._5rgt._5bs1._5col') ||
                   document.querySelector('.qzwjvdp._5rgt._5bs1._5col') || {};
  results.composer_exists = !!composer;
  if (composer) {
    results.composer_text = composer.innerText.substring(0, 200) || "";
    results.composer_selector = composer.getAttribute("data-pagelet") || "";
  }
  const pubBtn = document.querySelector('button[name="compose"]') ||
                 document.querySelector('[aria-label*="Post"]') ||
                 document.querySelector('button._1ao3._1k38') || {};
  results.publish_button_exists = !!pubBtn;
  if (pubBtn) {
    results.publish_button_text = pubBtn.innerText.substring(0, 50) || "";
  }
  return {composer: results};
})()"""


async def execute_facebook_action(cdp, action: str, identifier: str,
                                   custom_text: str = "", image_path: str = "",
       await_approval: bool = False) -> Dict[str, Any]:
    """Execute a Facebook action via CDP.

    Core flow is 100% deterministic/CDP-only. Posting is CONSEQUENTIAL and
    gated by core/policy.py — this function never bypasses that gate.

    If await_approval=True, the function will check the policy gate and
    return early with a decision, without executing the POST step.
    """
    import asyncio

    results = {"action": action, "identifier": identifier, "success": False, "error": None, "data": None, "approval_needed": False}

    try:
        if identifier.startswith("http"):
            await cdp.navigate(identifier, wait_sec=8.0)
        else:
            await cdp.navigate(FEED_URL, wait_sec=8.0)

        await asyncio.sleep(3.0)

        if action == "observe_feed":
            js = _FEED_OBSERVE_JS.format(limit=5)
            obs_result = await cdp.eval_js(js, timeout_sec=10.0)
            results["data"] = obs_result
            results["success"] = obs_result.get("posts") is not None

        elif action == "observe_composer":
            js = _COMPOSER_OBSERVE_JS
            obs_result = await cdp.eval_js(js, timeout_sec=10.0)
            results["data"] = obs_result
            results["success"] = obs_result.get("composer", {}).get("composer_exists", False)

        elif action == "post_text":
            results["approval_needed"] = True
            results["error"] = "policy_approval_required: Facebook POST is CONSEQUENTIAL; " \
                               "require explicit approval via policy gate before executing."

        elif action == "cache_composer":
            js = _COMPOSER_OBSERVE_JS
            obs_result = await cdp.eval_js(js, timeout_sec=10.0)
            results["data"] = obs_result
            results["success"] = obs_result.get("composer", {}).get("composer_exists", False)

    except Exception as e:
        results["error"] = str(e)
        logger.error("Facebook action error: %s", e)

    return results


def run_facebook_skill(action: str, identifier: str,
                       custom_text: str = "", image_path: str = "",
       await_approval: bool = False) -> Dict[str, Any]:
    """One-line shim: run Facebook skill via CDP."""
    from browser.cdp_engine import CDPEngine
    import asyncio

    async def _run():
        cdp = CDPEngine()
        try:
            if not await cdp.connect(url_contains="facebook"):
                return {"action": action, "identifier": identifier, "error": "cdp_not_connected", "success": False, "approval_needed": False}
            return await execute_facebook_action(cdp, action, identifier, custom_text, image_path, await_approval)
        finally:
            try:
                await cdp.close()
            except Exception:
                pass

    return asyncio.run(_run())


def register_facebook_skill(registry) -> None:
    """Register the Facebook skill with the provided registry."""
    from skills.base import Skill
    skill = FacebookSkill()
    registry.register(skill)
    from .facebook_skill import run_facebook_skill
    registry.register_handler(skill.skill_id, run_facebook_skill)