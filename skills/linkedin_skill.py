"""LinkedIn skill for BrowserClaw.

Provides deterministic, low-token skills for LinkedIn interactions.
Uses CDP-only navigation, no Selenium. Model routing: Ollama local first,
Gemini Flash/API fallback for micro-decisions.

STRICT: No browser launches, no new tabs unless required by the action.
Always reuses the live CDP session on port 9222.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import json
import logging
import re

logger = logging.getLogger("BrowserClaw.skills.linkedin")

# ---------------------------------------------------------------------------
# Skill metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinkedInSkill:
    """Metadata for LinkedIn skill."""
    skill_id: str = "linkedin_engagement"
    name: str = "LinkedIn Engagement"
    description: str = "LinkedIn profile/feed observation and engagement actions"
    purpose: str = "Observe LinkedIn feed, extract post/info data, and perform engagement actions"
    required_inputs: List[str] = field(default_factory=lambda: ["action", "identifier"])
    optional_inputs: List[str] = field(default_factory=lambda: ["custom_message", "target_profile"])
    supported_platforms: List[str] = field(default_factory=lambda: ["linkedin"])
    prerequisites: List[str] = field(default_factory=lambda: ["live_cdp_session", "authenticated_session"])
    expected_outputs: List[str] = field(default_factory=lambda: ["observation_data", "engagement_result"])
    success_conditions: List[str] = field(default_factory=lambda: ["observation_captured", "engagement_recorded"])
    failure_conditions: List[str] = field(default_factory=lambda: ["no_results", "cdp_error", "auth_failed"])
    retry_policy: str = "retry twice, then block"
    evidence_requirements: List[str] = field(default_factory=lambda: ["observation JSON", "engagement log"])
    risk_level: str = "medium"

    def validate(self) -> None:
        if not self.skill_id or not self.name:
            raise ValueError("skill_id and name are required")
        if self.risk_level not in {"low", "medium", "high"}:
            raise ValueError(f"invalid risk level: {self.risk_level}")


# ---------------------------------------------------------------------------
# LinkedIn platform URLs
# ---------------------------------------------------------------------------

LINKEDIN_URL = "https://www.linkedin.com"
LINKEDIN_FEED_URL = "https://www.linkedin.com/feed/"
LINKEDIN_PROFILE_URL = "https://www.linkedin.com/in/"


# ---------------------------------------------------------------------------
# Deterministic CDP actions
# ---------------------------------------------------------------------------

# Feed observation JS - bounded extraction
_FEED_OBSERVE_JS = """(() => {
  const results = [];
  const posts = document.querySelectorAll('article') || document.querySelectorAll('.feed-update-V2') || [];
  for (const post of posts.slice(0, {limit})) {
    const titleEl = post.querySelector('h3') || post.querySelector('h2') || post.querySelector('.break-word');
    const authorEl = post.querySelector('.feed-shared-actor-name') || post.querySelector('.author-name');
    const textEl = post.querySelector('.feed-shared-text') || post.querySelector('.lt-Reaction-image-text');
    const timeEl = post.querySelector('time') || post.querySelector('.update-time');
    const title = (titleEl ? titleEl.innerText.substring(0, 200) : "");
    const author = (authorEl ? authorEl.innerText.substring(0, 100) : "");
    const text = (textEl ? textEl.innerText.substring(0, 500) : "");
    const time = (timeEl ? timeEl.getAttribute('datetime') || timeEl.innerText.substring(0, 80) : "");
    results.push({title, author, text, time});
  }
  return {posts: results.length > 0 ? results : null};
})()"""


# Profile observation JS
_PROFILE_OBSERVE_JS = """(() => {
  const results = {};
  const nameEl = document.querySelector('.text-heading-xlarge') || document.querySelector('.pv-person-info') || {};
  results.name = nameEl ? nameEl.innerText.substring(0, 200) : "";
  const headlineEl = document.querySelector('.text-body-medium') || document.querySelector('.pv-public-profile-header__headline') || {};
  results.headline = headlineEl ? headlineEl.innerText.substring(0, 200) : "";
  // Skills section
  const skillItems = document.querySelectorAll('.pp-skills .pv-skill-category-entity') || [];
  results.skills = [];
  for (const s of skillItems.slice(0, 10)) {
    const sk = s.innerText.substring(0, 50);
    if (sk) results.skills.push(sk);
  }
  return {profile: results};
})()"""


# Engagement action JS (comment/like)
_ENGAGE_JS = """(() => {
  const action = "{action}";
  const target = "{target_id}";
  let success = false;
  let error = "";

  if (action === "like") {
    const likeBtn = document.querySelector('button[aria-label*="Like"]') ||
                    document.querySelector('[data-test-id="like"]') ||
                    document.querySelector('.social-details-plugin .like-action-text');
    if (likeBtn) {
      try { likeBtn.click(); success = true; }
      catch (e) { error = "click_failed: " + e.message; }
    } else { error = "like_button_not_found"; }
  } else if (action === "comment") {
    const commentBox = document.querySelector('div[role="textbox"][contenteditable="true"]') ||
                       document.querySelector('.comment-box-text-input') ||
                       document.querySelector('[data-test-id="comment-box"]');
    if (commentBox) {
      const msg = "{custom_message}";
      if (msg) {
        try { commentBox.value = msg; commentBox.dispatchEvent(new Event("input", {bubbles: true})); }
        catch (e) { error = "type_failed: " + e.message; }
      }
      const postBtn = document.querySelector('button[aria-label*="Post"]') ||
                      document.querySelector('[data-test-id="comment-submit"]');
      if (postBtn) {
        try { postBtn.click(); success = true; }
        catch (e) { error = "post_failed: " + e.message; }
      } else { error = "post_button_not_found"; }
    } else { error = "comment_box_not_found"; }
  }

  return {success, error};
})()"""


# ---------------------------------------------------------------------------
# Skill execution (CDP-only, deterministic core)
# ---------------------------------------------------------------------------

async def execute_linkedin_action(cdp, action: str, identifier: str,
                                  custom_message: str = "", target_profile: str = "") -> Dict[str, Any]:
    """Execute a LinkedIn action via CDP.

    Core flow is 100% deterministic/CDP-only. Model-aided decisions
    are logged only and do not affect the execution path.
    """
    import asyncio

    results = {"action": action, "identifier": identifier, "success": False, "error": None, "data": None}

    try:
        # Navigate to the appropriate LinkedIn page
        if identifier.startswith("http"):
            await cdp.navigate(identifier, wait_sec=8.0)
        elif identifier.startswith("profile:"):
            await cdp.navigate(LINKEDIN_PROFILE_URL + identifier.split(":", 1)[1], wait_sec=8.0)
        else:
            # Assume it's a search or feed action; navigate to feed
            await cdp.navigate(LINKEDIN_FEED_URL, wait_sec=8.0)

        # Wait for page load
        await asyncio.sleep(3.0)

        if action == "observe_feed":
            js = _FEED_OBSERVE_JS.format(limit=5)
            obs_result = await cdp.eval_js(js, timeout_sec=10.0)
            results["data"] = obs_result
            results["success"] = obs_result.get("posts") is not None

        elif action == "observe_profile":
            js = _PROFILE_OBSERVE_JS
            obs_result = await cdp.eval_js(js, timeout_sec=10.0)
            results["data"] = obs_result
            results["success"] = bool(obs_result.get("profile", {}).get("name"))

        elif action in ("like", "comment"):
            # Extract target ID from identifier if it's a post ID
            tid = identifier
            if identifier.startswith("post:"):
                tid = identifier.split(":", 1)[1]
            cjss = _ENGAGE_JS.format(action=action, target_id=tid, custom_message=custom_message)
            engage_result = await cdp.eval_js(cjss, timeout_sec=10.0)
            results["success"] = engage_result.get("success", False)
            results["error"] = engage_result.get("error", None)

    except Exception as e:
        results["error"] = str(e)
        logger.error("LinkedIn action error: %s", e)

    return results


# ---------------------------------------------------------------------------
# Public shim (one-liner for the skill system)
# ---------------------------------------------------------------------------

def run_linkedin_skill(action: str, identifier: str,
                       custom_message: str = "", target_profile: str = "") -> Dict[str, Any]:
    """One-line shim: run LinkedIn skill via CDP.

    Returns result dict. Falls back to failure on error.
    """
    from browser.cdp_engine import CDPEngine
    import asyncio

    async def _run():
        cdp = CDPEngine()
        try:
            if not await cdp.connect(url_contains="linkedin"):
                return {"action": action, "identifier": identifier, "error": "cdp_not_connected", "success": False}
            return await execute_linkedin_action(cdp, action, identifier, custom_message, target_profile)
        finally:
            try:
                await cdp.close()
            except Exception:
                pass

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_linkedin_skill(registry) -> None:
    """Register the LinkedIn skill with the provided registry."""
    from skills.base import Skill

    skill = LinkedInSkill()
    registry.register(skill)

    from .linkedin_skill import run_linkedin_skill
    registry.register_handler(skill.skill_id, run_linkedin_skill)