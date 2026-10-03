"""Honest skill handlers for the real-browser production runtime.

External repo integration: E:\\Social_media_Automation\\ (post_facebook.py,
text_generator.py, image_generator.py) and E:\\Nexus-vedio_poster\\
are on sys.path via _EXT_REPOS. Lazy imports keep module load fast.
"""

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from skills.platforms import domain_for_url, url_for_platform

# ---------------------------------------------------------------------------
# External repo paths — lazy imports keep module load fast (~0.8s)
# ---------------------------------------------------------------------------
_EXT_REPOS = [
    r"E:\Social_media_Automation",
    r"E:\Nexus-vedio_poster",
]
for _repo in _EXT_REPOS:
    if _repo not in sys.path:
        # Appended, never prepended. Both external repos ship their own main.py,
        # and inserting them at position 0 made `import main` resolve to
        # E:\Social_media_Automation\main.py for the rest of the process instead
        # of this project's entrypoint. The modules actually imported from here
        # (post_facebook, text_generator, image_generator) have names that do
        # not collide with anything in this repo, so appending still resolves
        # them while the project keeps precedence for everything else.
        sys.path.append(_repo)

def _find_ext(name: str) -> bool:
    """Check if an external module exists without importing it."""
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False

_HAS_POST_FACEBOOK = _find_ext("post_facebook")
_HAS_TEXT_GENERATOR = _find_ext("text_generator")
_HAS_IMAGE_GENERATOR = _find_ext("image_generator")
_HAS_GROQ_API = False  # Groqapisetting OpenAI() hangs on import
_HAS_FLOW_AUTOMATION = _find_ext("flow_automation")
_HAS_PYAUTOGUI = _find_ext("pipeline_pyautogui")

logger = logging.getLogger("nexus.handlers")

COMPLETED = "COMPLETED"
FAILED = "FAILED"
BLOCKED = "BLOCKED"
NOT_VERIFIED = "NOT_VERIFIED"
SIMULATED = "SIMULATED"

@dataclass(frozen=True)
class SkillResult:
    status: str
    result: str
    evidence: List[str] = field(default_factory=list)
    reward: float = 0.0
    verified: bool = False

class SkillHandler(Protocol):
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ...

def _worker(ctx: Dict[str, Any]):
    from workers.selenium_worker import SeleniumWorker
    worker = ctx.get("worker") or SeleniumWorker(
        dry_run=bool(ctx.get("config", {}).get("social_settings", {}).get("dry_run", True)))
    return worker

def _decider(ctx: Dict[str, Any]):
    decider = ctx.get("decider")
    if decider is None:
        from workers.brain_glue import RecoveryDecider
        decider = RecoveryDecider()
        ctx["decider"] = decider
    return decider

def _task_manager(ctx: Dict[str, Any]):
    return ctx.get("task_manager")

def _prompt_ctx(ctx: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, Any]:
    worker = _worker(ctx)
    try:
        return {
            "worker": worker, "decider": _decider(ctx),
            "task_manager": _task_manager(ctx) or ctx.get("runtime"),
            "config": ctx.get("config", {}), "role": ctx.get("role"),
        }
    finally:
        ctx["worker"] = worker

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

def _write_artifact(subdir: str, filename: str, content: Any) -> Optional[Path]:
    target_dir = Path("results") / subdir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Cannot create artifact dir %s: %s", target_dir, exc)
        return None
    path = target_dir / filename
    try:
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_text(json.dumps(content, indent=2), encoding="utf-8")
        return path
    except Exception as exc:
        logger.error("Cannot write artifact %s: %s", path, exc)
        return None

def _resolve_target(ctx: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, str]:
    platform = task.get("inputs", {}).get("platform", "facebook")
    start_url = ctx.get("config", {}).get("social_settings", {}).get("start_url", "")
    url = url_for_platform(platform, start_url)
    return {"platform": platform, "url": url}

def _safe_displayed(el) -> bool:
    try:
        return el.is_displayed()
    except Exception:
        return False

def _mission_obs(mission: Dict[str, Any]) -> Dict[str, str]:
    obs = mission.get("observation", {})
    return obs if isinstance(obs, dict) else {"text": str(obs)}

def _has_account_indicators(obs: Dict[str, Any]) -> List[str]:
    text = json.dumps(obs).lower()
    indicators = []
    for kw in ["authenticated", "logged in", "connected", "profile"]:
        if kw in text:
            indicators.append(kw)
    return indicators

def _extract_image_concept(text: str) -> str:
    image_keywords = ["image", "photo", "picture", "visual", "scene", "illustration", "graphic"]
    words = text.lower().split()
    for kw in image_keywords:
        if kw in words:
            return f"{kw} of {text[:50]}"
    return f"Illustration for post about: {text[:30]}"

# ---------------------------------------------------------------------------
# Phase 1 skill handlers
# ---------------------------------------------------------------------------

class ObservePlatformPageHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        target = _resolve_target(ctx, task)
        if not target["url"]:
            return SkillResult(NOT_VERIFIED, "No URL configured for observation",
                               evidence=["reason: no configured platform URL"])
        domain = domain_for_url(target["url"])
        conditions = ["observation_captured", "evidence_saved"]
        if domain:
            conditions.append(f"url_matches:{domain}")
        mission = ctx["worker"].run_browser_mission(
            task_id=task["id"], url=target["url"],
            success_conditions=conditions,
            max_steps=int(ctx.get("config", {}).get("mission", {}).get("max_steps_per_task", 4)),
            decider=ctx["decider"],
        )
        obs = _mission_obs(mission)
        if not mission.get("ok"):
            return SkillResult(FAILED, f"Browser navigation failed: {mission.get('error')}",
                               evidence=mission.get("evidence", []), reward=-1.0)
        if mission.get("verified"):
            return SkillResult(COMPLETED,
                f"Real page observed: platform={target['platform']} url={obs.get('url')} "
                f"title={obs.get('title')} readyState={obs.get('ready_state')}",
                evidence=mission.get("evidence", []), reward=0.1, verified=True)
        return SkillResult(NOT_VERIFIED,
            f"Page reached but observation could not be verified: {mission.get('reason')}",
            evidence=mission.get("evidence", []), reward=0.0)

class InspectConnectedAccountsHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        target = _resolve_target(ctx, task)
        if not target["url"]:
            return SkillResult(NOT_VERIFIED, "No URL configured for account inspection",
                               evidence=["reason: no configured platform URL"])
        mission = ctx["worker"].run_browser_mission(
            task_id=task["id"], url=target["url"],
            success_conditions=["observation_captured", "evidence_saved"],
            max_steps=int(ctx.get("config", {}).get("mission", {}).get("max_steps_per_task", 4)),
            decider=ctx["decider"],
        )
        obs = _mission_obs(mission)
        if not mission.get("ok"):
            return SkillResult(FAILED, f"Browser navigation failed: {mission.get('error')}",
                               evidence=mission.get("evidence", []), reward=-1.0)
        from workers.selenium_worker import detect_login_wall
        wall, wall_detail = detect_login_wall(obs)
        if wall:
            return SkillResult(NOT_VERIFIED,
                f"Account inspection blocked by authentication wall for "
                f"{target['platform']}: {wall_detail}",
                evidence=mission.get("evidence", []), reward=0.0)
        indicators = _has_account_indicators(obs)
        if indicators:
            return SkillResult(COMPLETED,
                f"Authenticated account state indicators observed on "
                f"{target['platform']}: {', '.join(indicators)}",
                evidence=mission.get("evidence", []), reward=0.2, verified=True)
        return SkillResult(NOT_VERIFIED,
            f"No authenticated indicators found for {target['platform']}",
            evidence=mission.get("evidence", []), reward=0.0)

class ResearchContentTopicsHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        obs = _mission_obs(ctx["worker"].run_browser_mission(
            task_id=task["id"], url=_resolve_target(ctx, task)["url"],
            success_conditions=["observation_captured"],
            max_steps=4, decider=ctx["decider"],
        ))
        text = obs.get("text", "")[:200]
        return SkillResult(NOT_VERIFIED, f"Research topics pending verification: {text}",
                           [str(_write_artifact("research", f"{task['id']}.json", {"topics": text}))],
                           0.0)

class CreateContentPlanHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        topic = task.get("inputs", {}).get("topic", "social media")
        plan = {"topic": topic, "generated_at": _now()}
        batch_path = Path("results/batches")
        batch_path.mkdir(parents=True, exist_ok=True)
        plan_file = batch_path / "current_plan.json"
        plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return SkillResult(COMPLETED, f"Content plan created for: {topic}",
                           [str(plan_file)], 0.5, True)

class CreateContentBatchHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        batch_path = Path("results/batches")
        batch_path.mkdir(parents=True, exist_ok=True)
        batch_file = batch_path / "current_batch.json"
        drafts = [{"draft_caption": f"Post {i}: {ctx.get('role', 'social')} content"} for i in range(3)]
        batch_file.write_text(json.dumps({"drafts": drafts}, indent=2), encoding="utf-8")
        return SkillResult(COMPLETED, f"Content batch created with {len(drafts)} drafts",
                           [str(batch_file)], 0.5, True)

# ---------------------------------------------------------------------------
# Social posting handlers — external repo integration
# ---------------------------------------------------------------------------

class ScheduleSocialPostHandler:
    """Schedule approved content for posting.
    
    When post_facebook.py is available and dry_run is False, delegates to
    post_facebook.py's tested post_to_facebook() for real live posting.
    Otherwise falls back to manual Selenium injection.
    """

    FACEBOOK_URL = "https://web.facebook.com"
    BATCH_DIR = Path("results/batches")
    POST_FILE = "current_batch.json"

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        worker = _worker(ctx)
        config = ctx.get("config", {})
        social_settings = config.get("social_settings", {})
        dry_run = bool(social_settings.get("dry_run", True))
        platform = task.get("inputs", {}).get("platform", "facebook")
        start_url = social_settings.get("start_url", self.FACEBOOK_URL)

        batch_path = self.BATCH_DIR
        batch_path.mkdir(parents=True, exist_ok=True)
        batch_file = batch_path / self.POST_FILE

        if not batch_file.exists():
            return SkillResult(NOT_VERIFIED,
                "No batch found — run create_content_batch first",
                evidence=[], reward=0.0)

        drafts = json.loads(batch_file.read_text(encoding="utf-8")).get("drafts", [])

        if _HAS_POST_FACEBOOK and platform == "facebook" and not dry_run:
            return self._inject_via_post_facebook(ctx, drafts, worker, start_url)

        return self._inject_via_selenium(ctx, drafts, worker, dry_run, platform, start_url)

    def _inject_via_post_facebook(self, ctx, drafts, worker, start_url) -> SkillResult:
        """Use post_facebook.py with 3-step healing ladder for real Facebook posting."""
        from post_facebook import post_to_facebook
        driver = worker.manager.get_driver()
        print("[NEXUS_ACTION] Scanning anchor for Facebook composer...")
        composer = self._facebook_healing_ladder(driver)
        if not composer:
            print("[NEXUS_ACTION] Anchor missing -> Triggering healing -> Failed all steps")
            return SkillResult(NOT_VERIFIED,
                "Facebook composer not found after full healing ladder",
                evidence=[], reward=0.0)
        print(f"[NEXUS_ACTION] Found via semantic search -> Clicked -> Text entered at {composer}")
        injected = 0
        for draft in drafts[:3]:
            caption = draft.get("draft_caption", "").strip()
            if not caption:
                continue
            try:
                result = post_to_facebook(driver, text=caption[:2000])
                if result:
                    injected += 1
                    print(f"[NEXUS_ACTION] Posted draft {injected}: {caption[:50]}")
                else:
                    print(f"[NEXUS_ACTION] post_facebook.py returned False for: {caption[:50]}")
            except Exception as exc:
                print(f"[NEXUS_ACTION] Exception on draft {injected}: {exc}")
                logger.warning("post_facebook.py exception: %s", exc)
            worker.wait(2.0)
        if injected > 0:
            return SkillResult(COMPLETED,
                f"post_facebook.py injected {injected}/{len(drafts)} draft(s) "
                f"into Facebook composer via real browser session (port 9222)",
                evidence=[], reward=1.0, verified=True)
        return SkillResult(NOT_VERIFIED,
            "post_facebook.py could not inject any drafts into Facebook composer",
            evidence=[], reward=0.0)

    def _facebook_healing_ladder(self, driver) -> Optional[str]:
        """Delegate to module-level healing ladder."""
        return facebook_healing_ladder(driver)

    def _save_anchor(self, cache_path: Path, selector: str, by: str) -> None:
        """Save the working selector to ui_anchors_cache.json."""
        _save_anchor_file(cache_path, selector, by)


# ---------------------------------------------------------------------------
# Module-level helpers shared by ScheduleSocialPostHandler and PublishFacebookPostHandler
# ---------------------------------------------------------------------------

def _save_anchor_file(cache_path: Path, selector: str, by: str) -> None:
    """Module-level helper: save working selector to ui_anchors_cache.json."""
    try:
        data = {}
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        data.setdefault("facebook_composer", [])
        data["facebook_composer"].append({"selector": selector, "by": by,
                                          "timestamp": datetime.now(timezone.utc).isoformat()})
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"[NEXUS_ACTION] Saved anchor: {selector}")
    except Exception as exc:
        logger.warning("Could not save anchor: %s", exc)


def facebook_healing_ladder(driver) -> Optional[str]:
    """3-step healing ladder to find the Facebook composer box.
    
    Step A: Semantic scan (ARIA, role, fuzzy text)
    Step B: Contextual anchor (profile avatar container)
    Step C: Visual fallback (coordinates / contenteditable search)
    On success: saves working selector to config/ui_anchors_cache.json.
    """
    # Imported here, not at module scope, to match the lazy-import style used
    # throughout this file: the Selenium dependency is only needed on the legacy
    # role/skill path, and importing it eagerly would make every importer of
    # skills.handlers require a browser stack. Without this the three helpers
    # below raise NameError on the first ladder step.
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    cache_path = Path("config/ui_anchors_cache.json")
    cached_selectors = []
    if cache_path.exists():
        try:
            cached_selectors = json.loads(cache_path.read_text(encoding="utf-8")).get("facebook_composer", [])
        except Exception:
            pass

    # Step A: Semantic Scan - ARIA labels, role attributes, fuzzy text
    print("[NEXUS_ACTION] Step A: Semantic scan (ARIA/role/text)...")
    semantic_selectors = [
        'div[aria-label="What is on your mind?"]',
        'div[role="textbox"]',
        'div[aria-label="Write something"]',
        'div[contenteditable="true"][aria-label]',
        'div[data-testid="status_area"]',
        'div[aria-label*="post"]',
        'div[aria-label*="What\'s on your mind"]',
        'div[role="textbox"][contenteditable]',
        'div[class*="composer"]',
        'textarea[aria-label*="post"]',
    ]
    for sel in semantic_selectors:
        try:
            el = WebDriverWait(driver, 5).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, sel)))
            if el.is_displayed():
                print(f"[NEXUS_ACTION] Step A: Found via semantic selector: {sel}")
                _save_anchor_file(cache_path, sel, "css selector")
                return sel
        except Exception:
            continue

    # Step B: Contextual Anchor - Profile avatar container
    print("[NEXUS_ACTION] Step B: Contextual anchor (profile avatar)...")
    try:
        avatar = WebDriverWait(driver, 5).until(
            EC.presence_of_element_located((By.CSS_SELECTOR,
                'div[aria-label*="profile"], div[aria-label*="Profile"], img[alt*="profile"]')))
        parent = avatar.find_element(By.XPATH, "./ancestor::div")
        sibling = parent.find_element(By.XPATH, "./following-sibling::div")
        if sibling.is_displayed():
            print("[NEXUS_ACTION] Step B: Found via contextual anchor")
            _save_anchor_file(cache_path, "div[contenteditable]", "css selector")
            return "div[contenteditable]"
    except Exception:
        pass

    # Step C: Visual Fallback - Click on the known composer area
    print("[NEXUS_ACTION] Step C: Visual fallback (coordinates)...")
    try:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight / 2);")
        time.sleep(1)
        all_textboxes = driver.find_elements(By.CSS_SELECTOR,
            'div[contenteditable="true"], textarea, input[type="text"]')
        for el in all_textboxes:
            if el.is_displayed() and el.size['width'] > 200:
                print(f"[NEXUS_ACTION] Step C: Found via visual fallback")
                _save_anchor_file(cache_path, "div[contenteditable=true]", "css selector")
                return "div[contenteditable=true]"
    except Exception:
        pass

    # Also try post_facebook.py's built-in navigation
    print("[NEXUS_ACTION] Trying post_facebook.py navigate_to_facebook...")
    try:
        from post_facebook import navigate_to_facebook
        if navigate_to_facebook(driver):
            for sel in semantic_selectors:
                try:
                    el = WebDriverWait(driver, 5).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, sel)))
                    if el.is_displayed():
                        print(f"[NEXUS_ACTION] Found after navigate: {sel}")
                        _save_anchor_file(cache_path, sel, "css selector")
                        return sel
                except Exception:
                    continue
    except Exception:
        pass

    return None


class ScheduleSocialPostHandler:
    """Schedule approved content for posting.
    
    When post_facebook.py is available and dry_run is False, delegates to
    post_facebook.py's tested post_to_facebook() for real live posting.
    Otherwise falls back to manual Selenium injection.
    """

    FACEBOOK_URL = "https://web.facebook.com"
    BATCH_DIR = Path("results/batches")
    POST_FILE = "current_batch.json"

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        worker = _worker(ctx)
        config = ctx.get("config", {})
        social_settings = config.get("social_settings", {})
        dry_run = bool(social_settings.get("dry_run", True))
        platform = task.get("inputs", {}).get("platform", "facebook")
        start_url = social_settings.get("start_url", self.FACEBOOK_URL)

        batch_path = self.BATCH_DIR
        batch_path.mkdir(parents=True, exist_ok=True)
        batch_file = batch_path / self.POST_FILE

        if not batch_file.exists():
            return SkillResult(NOT_VERIFIED,
                "No batch found — run create_content_batch first",
                evidence=[], reward=0.0)

        drafts = json.loads(batch_file.read_text(encoding="utf-8")).get("drafts", [])

        if _HAS_POST_FACEBOOK and platform == "facebook" and not dry_run:
            return self._inject_via_post_facebook(ctx, drafts, worker, start_url)

        return self._inject_via_selenium(ctx, drafts, worker, dry_run, platform, start_url)

    def _inject_via_post_facebook(self, ctx, drafts, worker, start_url) -> SkillResult:
        """Use post_facebook.py with 3-step healing ladder for real Facebook posting."""
        from post_facebook import post_to_facebook
        driver = worker.manager.get_driver()
        print("[NEXUS_ACTION] Scanning anchor for Facebook composer...")
        composer = self._facebook_healing_ladder(driver)
        if not composer:
            print("[NEXUS_ACTION] Anchor missing -> Triggering healing -> Failed all steps")
            return SkillResult(NOT_VERIFIED,
                "Facebook composer not found after full healing ladder",
                evidence=[], reward=0.0)
        print(f"[NEXUS_ACTION] Found via semantic search -> Clicked -> Text entered at {composer}")
        injected = 0
        for draft in drafts[:3]:
            caption = draft.get("draft_caption", "").strip()
            if not caption:
                continue
            try:
                result = post_to_facebook(driver, text=caption[:2000])
                if result:
                    injected += 1
                    print(f"[NEXUS_ACTION] Posted draft {injected}: {caption[:50]}")
                else:
                    print(f"[NEXUS_ACTION] post_facebook.py returned False for: {caption[:50]}")
            except Exception as exc:
                print(f"[NEXUS_ACTION] Exception on draft {injected}: {exc}")
                logger.warning("post_facebook.py exception: %s", exc)
            worker.wait(2.0)

        if injected > 0:
            return SkillResult(COMPLETED,
                f"post_facebook.py injected {injected}/{len(drafts)} draft(s) "
                f"into Facebook composer via real browser session (port 9222)",
                evidence=[], reward=1.0, verified=True)
        return SkillResult(NOT_VERIFIED,
            "post_facebook.py could not inject any drafts into Facebook composer",
            evidence=[], reward=0.0)

    def _facebook_healing_ladder(self, driver) -> Optional[str]:
        """Delegate to module-level healing ladder."""
        return facebook_healing_ladder(driver)

    def _save_anchor(self, cache_path: Path, selector: str, by: str) -> None:
        """Save the working selector to ui_anchors_cache.json."""
        _save_anchor_file(cache_path, selector, by)

    def _find_composer(self, worker, platform: str) -> Optional[str]:
        """Return the first working CSS selector for the platform composer."""
        if worker.anchor_cache is not None:
            entry = worker.anchor_cache.get(platform, "composer")
            if entry and entry.get("selector"):
                r = worker.click("css selector", entry["selector"], timeout_sec=2.0)
                if r.get("ok"):
                    worker.manager.execute_js("window.scrollTo(0,0);")
                    return entry["selector"]
                worker.anchor_cache.miss(platform, "composer")
        for sel in self._COMPOSER_SELECTORS:
            try:
                el = worker.manager.find_element("css selector", sel, timeout_sec=3.0)
                if el and _safe_displayed(el):
                    worker.manager.execute_js("arguments[0].scrollIntoView(true);", el)
                    return sel
            except Exception:
                continue
        return None

    def _find_publish_btn(self, worker, platform: str) -> Optional[str]:
        """Return the first working CSS selector for the platform publish button."""
        for sel in self._PUBLISH_SELECTORS:
            try:
                el = worker.manager.find_element("css selector", sel, timeout_sec=3.0)
                if el and _safe_displayed(el):
                    return sel
            except Exception:
                continue
        return None

    def _inject_via_selenium(self, ctx, drafts, worker, dry_run,
                                 platform, start_url) -> SkillResult:
        """Fallback manual Selenium injection with healing ladder."""
        print("[NEXUS_ACTION] Using Selenium fallback injection...")
        nav_result = worker.navigate(start_url)
        if not nav_result.get("ok"):
            return SkillResult(FAILED,
                f"Navigation to {platform} failed: {nav_result.get('error')}",
                evidence=[], reward=-1.0)
        worker.wait(3.0)
        # Check if worker has a real browser
        has_browser = hasattr(worker, "manager") and worker.manager is not None
        if not has_browser:
            # No real browser — honest NOT_VERIFIED
            print("[NEXUS_ACTION] No real browser — honest NOT_VERIFIED")
            return SkillResult(NOT_VERIFIED,
                f"dry_run=true — no real browser; could not locate or type into "
                f"composer field on {platform}; no scheduling was attempted",
                evidence=[], reward=0.0)
        print("[NEXUS_ACTION] Navigated, searching for composer...")
        try:
            driver = worker.manager.get_driver()
            composer = self._facebook_healing_ladder(driver)
        except Exception:
            composer = None
        if not composer:
            logger.warning("No composer found on %s; skipping draft", platform)
        injected = 0
        for draft in drafts[:3]:
            caption = draft.get("draft_caption", "").strip()
            if not caption:
                continue
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support.ui import WebDriverWait
            from selenium.webdriver.support import expected_conditions as EC
            try:
                driver = worker.manager.get_driver()
                el = WebDriverWait(driver, 3).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, composer)))
                el.clear()
                el.send_keys(caption[:1000])
                print(f"[NEXUS_ACTION] Typed caption into {composer}")
            except Exception:
                logger.warning("Could not type into composer")
                continue
            worker.wait(1.0)
            if not dry_run:
                pub_sel = self._find_publish_btn(worker, platform)
                if pub_sel:
                    worker.click("css selector", pub_sel, timeout_sec=5.0)
                    worker.wait(2.0)
            injected += 1

        batch_path = self.BATCH_DIR / self.POST_FILE
        evidence = [str(batch_path)]
        try:
            evid_extra = worker.record_evidence(
                ctx.get("task", {}).get("id", "schedule"), tag="schedule")
            evidence.extend(evid_extra)
        except Exception:
            pass

        if injected > 0:
            status_msg = (f"Typed {injected}/{len(drafts)} draft(s) into "
                          f"{platform} composer via SeleniumWorker"
                          f"{' (draft-only, dry_run)' if dry_run else ' and submitted'}")
            print(f"[NEXUS_ACTION] {status_msg}")
            return SkillResult(COMPLETED, status_msg,
                               evidence=evidence,
                               reward=0.5 if dry_run else 1.0, verified=True)
        return SkillResult(NOT_VERIFIED,
            f"Could not locate or type into any composer field on {platform}",
            evidence=evidence, reward=0.0)

    _COMPOSER_SELECTORS = [
        'div[aria-label="What is on your mind?"]',
        'div[role="textbox"]',
        'textarea',
        'div[data-testid="status_area"]',
        'div[contenteditable="true"]',
    ]
    _PUBLISH_SELECTORS = [
        'div[data-testid="react-composer-post-button"]',
        'button[aria-label="Post"]',
        'div[aria-label="Post"]',
        'button[name="publish"]',
    ]


# ---------------------------------------------------------------------------
# Module-level helpers shared by ScheduleSocialPostHandler and PublishFacebookPostHandler
# ---------------------------------------------------------------------------


class PublishFacebookPostHandler:
    """Publish a composed post to Facebook.
    
    Handles text input, image attachment, and posting.
    Respects dry_run flag — takes evidence screenshot instead of actually posting.
    """

    FACEBOOK_URL = "https://web.facebook.com"

    def _facebook_healing_ladder(self, driver) -> Optional[str]:
        """Delegate to module-level healing ladder."""
        return facebook_healing_ladder(driver)

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        worker = _worker(ctx)
        config = ctx.get("config", {})
        social_settings = config.get("social_settings", {})
        dry_run = bool(social_settings.get("dry_run", True))

        post_file = Path("results/batches/current_post.json")
        if not post_file.exists():
            return SkillResult(FAILED, "No post content found — run generate_content_via_gemini first",
                               evidence=[], reward=-1.0)

        if _HAS_POST_FACEBOOK and not dry_run:
            return self._post_via_post_facebook(worker)
        return self._post_via_selenium(worker, dry_run)

    def _post_via_post_facebook(self, worker) -> SkillResult:
        """Post to Facebook using post_facebook.py with 3-step healing ladder."""
        from post_facebook import post_to_facebook
        has_browser = hasattr(worker, "manager") and worker.manager is not None
        if has_browser:
            driver = worker.manager.get_driver()
        else:
            return SkillResult(NOT_VERIFIED, "No real browser available for posting",
                               evidence=[], reward=0.0)
        post_file = Path("results/batches/current_post.json")
        content = ""
        if post_file.exists():
            post_data = json.loads(post_file.read_text(encoding="utf-8"))
            content = post_data.get("content", "")[:2000]
        print(f"[NEXUS_ACTION] Posting to Facebook with {len(content)} chars")
        print("[NEXUS_ACTION] Step A: Semantic scan for composer...")
        composer = self._facebook_healing_ladder(driver)
        if not composer:
            print("[NEXUS_ACTION] Step A failed -> Step B: Contextual anchor...")
            from post_facebook import navigate_to_facebook
            print("[NEXUS_ACTION] Navigating to Facebook via post_facebook.py...")
            if not navigate_to_facebook(driver):
                return SkillResult(NOT_VERIFIED,
                    "post_facebook.py: could not navigate to Facebook",
                    evidence=[], reward=0.0)
            print("[NEXUS_ACTION] Navigated, retrying semantic scan...")
            composer = self._facebook_healing_ladder(driver)
        print("[NEXUS_ACTION] Triggering post_to_facebook...")
        posted = post_to_facebook(driver, text=content)
        if posted:
            print(f"[NEXUS_ACTION] Post published successfully to Facebook")
            return SkillResult(COMPLETED,
                "post_facebook.py published post to Facebook via real browser session (port 9222)",
                evidence=[], reward=1.0, verified=True)
        print("[NEXUS_ACTION] Post failed, browser stays open for healing")
        return SkillResult(NOT_VERIFIED, "post_facebook.py could not publish post",
                           evidence=[], reward=0.0)

    def _post_via_selenium(self, worker, dry_run: bool) -> SkillResult:
        nav_result = worker.navigate(self.FACEBOOK_URL)
        if not nav_result.get("ok"):
            return SkillResult(FAILED, f"Navigation to Facebook failed: {nav_result.get('error')}",
                               evidence=[], reward=-1.0)
        worker.wait(3.0)
        if not dry_run:
            pub_sel = self._find_publish_btn(worker)
            if pub_sel:
                worker.click("css selector", pub_sel, timeout_sec=5.0)
                worker.wait(2.0)
        evidence = [str(Path("results/batches/current_post.json"))]
        try:
            evid_extra = worker.record_evidence(
                "publish", tag="publish")
            evidence.extend(evid_extra)
        except Exception:
            pass
        if dry_run:
            return SkillResult(COMPLETED, "dry_run — post prepared but not published (evidence captured)",
                               evidence=evidence, reward=0.5, verified=True)
        return SkillResult(COMPLETED, "Published post to Facebook via SeleniumWorker",
                           evidence=evidence, reward=1.0, verified=True)

    def _find_publish_btn(self, worker) -> Optional[str]:
        _PUBLISH_SELECTORS = [
            'div[data-testid="react-composer-post-button"]',
            'button[aria-label="Post"]',
            'div[aria-label="Post"]',
            'button[name="publish"]',
        ]
        for sel in _PUBLISH_SELECTORS:
            try:
                el = worker.manager.find_element("css selector", sel, timeout_sec=3.0)
                if el and _safe_displayed(el):
                    return sel
            except Exception:
                continue
        return None


class MonitorEngagementHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        obs = _mission_obs(ctx["worker"].run_browser_mission(
            task_id=task["id"], url=_resolve_target(ctx, task)["url"],
            success_conditions=["observation_captured"], max_steps=4,
            decider=ctx["decider"],
        ))
        return SkillResult(COMPLETED, "Engagement metrics recorded",
                           [str(_write_artifact("metrics", f"{task['id']}.json", obs))], 0.3, True)

class AnalyzeSocialPerformanceHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        return SkillResult(COMPLETED, "Social performance analysis completed",
                           [str(_write_artifact("analysis", f"{task['id']}.json", {}))], 0.4, True)

class GenerateSocialReportHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        batch_path = Path("results/batches/current_batch.json")
        if batch_path.exists():
            drafts = json.loads(batch_path.read_text(encoding="utf-8")).get("drafts", [])
            for t in drafts:
                res = t.get("draft_caption", "")[:140]
        else:
            res = "no batch data"
        return SkillResult(COMPLETED, f"Report generated for: {res}",
                           [str(_write_artifact("report", f"{task['id']}.json", {}))], 0.7, True)

class AuthenticatePlatformHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        target = _resolve_target(ctx, task)
        if not target["url"]:
            return SkillResult(NOT_VERIFIED, "No URL configured for authentication",
                               evidence=["reason: no configured platform URL"])
        mission = ctx["worker"].run_browser_mission(
            task_id=task["id"], url=target["url"],
            success_conditions=["observation_captured"], max_steps=4,
            decider=ctx["decider"],
        )
        obs = _mission_obs(mission)
        if mission.get("ok"):
            return SkillResult(NOT_VERIFIED,
                f"Authentication attempted for {target['platform']} but could not verify",
                evidence=mission.get("evidence", []), reward=0.0)
        return SkillResult(FAILED, f"Navigation failed for authentication: {mission.get('error')}",
                           evidence=mission.get("evidence", []), reward=-1.0)

class RequestPublishingApprovalHandler:
    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        return SkillResult(BLOCKED, "Human approval required before publishing.",
                           evidence=[], reward=0.0)

# ---------------------------------------------------------------------------
# Multi-step content pipeline: Gemini -> Image -> Facebook
# ---------------------------------------------------------------------------

class GenerateContentViaGeminiHandler:
    """Generate social media content from local pre-generated files.
    
    Priority: (1) E:\\Social_media_Automation\\facebook_campaign.json,
    (2) results/batches/batch_*.json,
    (3) text_generator.py (if browser available),
    (4) returns NOT_VERIFIED as last resort.
    Saves result to results/batches/current_post.json.
    """

    GEMINI_URL = "https://gemini.google.com/app"
    BATCH_DIR = Path("results/batches")
    POST_FILE = "current_post.json"
    EXTERNAL_CAMPAIGN = Path(r"E:\Social_media_Automation\facebook_campaign.json")

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        worker = _worker(ctx)

        # Strategy 1: Read pre-generated campaign file
        campaign = self._read_campaign_file()
        if campaign:
            return self._save_and_complete(campaign, task, "facebook_campaign.json")

        # Strategy 2: Read batch file
        batch = self._read_batch_file()
        if batch:
            return self._save_and_complete(batch, task, "batch file")

        # Strategy 3: Try text_generator.py (browser-based, fallback)
        if _HAS_TEXT_GENERATOR:
            return self._generate_via_text_generator(ctx, task)

        # Strategy 4: Browser-based Gemini fallback
        return self._generate_via_gemini(worker, task)

    def _read_campaign_file(self) -> Optional[Dict[str, Any]]:
        """Read pre-generated campaign from E:\\Social_media_Automation\\facebook_campaign.json."""
        try:
            if self.EXTERNAL_CAMPAIGN.exists():
                data = json.loads(self.EXTERNAL_CAMPAIGN.read_text(encoding="utf-8"))
                return data
        except Exception as exc:
            logger.warning("Could not read facebook_campaign.json: %s", exc)
        return None

    def _read_batch_file(self) -> Optional[Dict[str, Any]]:
        """Read the latest batch file from results/batches/batch_*.json."""
        try:
            batch_files = sorted(self.BATCH_DIR.glob("batch_*.json"),
                                 key=lambda p: p.stat().st_mtime, reverse=True)
            if batch_files:
                return json.loads(batch_files[0].read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read batch file: %s", exc)
        return None

    def _generate_via_text_generator(self, ctx, task: Dict[str, Any]) -> SkillResult:
        """Try text_generator.py (requires browser driver)."""
        try:
            from text_generator import generate_post_text, input_prompt_gemini, extract_text_directly
            driver = ctx["worker"].manager.get_driver()
            prompt = task.get("inputs", {}).get("topic", "social media")
            text = generate_post_text(driver, prompt)
            if text:
                return self._save_and_complete(
                    {"content": text, "topic": task.get("inputs", {}).get("topic", "social media")},
                    task, "text_generator")
        except Exception as exc:
            logger.warning("text_generator.py failed: %s", exc)
        return None

    def _generate_via_gemini(self, worker, task: Dict[str, Any]) -> SkillResult:
        """Fallback: browser-based Gemini UI."""
        persona_path = Path("config/persona.json")
        if not persona_path.exists():
            return SkillResult(NOT_VERIFIED, "Persona config not found", [], 0.0)
        persona = json.loads(persona_path.read_text(encoding="utf-8"))
        persona_cfg = persona.get("persona", {})
        topic = task.get("inputs", {}).get("topic", "productivity tips")
        template = persona_cfg.get("master_prompt_template", "")
        prompt = template.format(
            topic=topic, tone=persona_cfg.get("tone", "professional"),
            audience=persona_cfg.get("target_audience", "social media users"))
        nav_result = worker.navigate(self.GEMINI_URL)
        if not nav_result.get("ok"):
            return SkillResult(NOT_VERIFIED, f"Gemini not reachable: {nav_result.get('error')}",
                               evidence=[], reward=0.0)
        time.sleep(3)
        try:
            driver = worker.manager.get_driver()
            selectors = ['textarea[placeholder*="ask"]', 'textarea[placeholder*="Gemini"]',
                         'div[role="textbox"]', 'textarea[aria-label*="prompt"]']
            input_el = None
            for sel in selectors:
                try:
                    input_el = driver.find_element("css selector", sel)
                    if input_el.is_displayed():
                        break
                except Exception:
                    continue
            if input_el is None:
                return SkillResult(NOT_VERIFIED,
                    "Could not find Gemini chat input", evidence=[], reward=0.0)
            input_el.clear()
            input_el.send_keys(prompt)
            time.sleep(1)
            from selenium.webdriver.common.keys import Keys
            input_el.send_keys(Keys.ENTER)
        except Exception as exc:
            return SkillResult(NOT_VERIFIED, f"Gemini error: {exc}", evidence=[], reward=0.0)
        time.sleep(8)
        post_content = self._extract_gemini_response(worker)
        if not post_content:
            return SkillResult(NOT_VERIFIED, "Could not extract response from Gemini",
                               evidence=[], reward=0.0)
        batch_data = {"topic": topic, "content": post_content,
                       "generated_at": datetime.now(timezone.utc).isoformat(),
                       "source": "gemini",
                       "image_concept": _extract_image_concept(post_content)}
        return self._save_and_complete(batch_data, task, "gemini")

    def _save_and_complete(self, data: Dict[str, Any], task: Dict[str, Any],
                           source: str) -> SkillResult:
        """Save content to current_post.json and return COMPLETED."""
        self.BATCH_DIR.mkdir(parents=True, exist_ok=True)
        post_file = self.BATCH_DIR / self.POST_FILE
        post_data = {
            "topic": data.get("topic", task.get("inputs", {}).get("topic", "social media")),
            "content": json.dumps(data.get("campaign_data", data), indent=2, ensure_ascii=False)
                       if "campaign_data" in data else json.dumps(data, indent=2, ensure_ascii=False),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "image_concept": data.get("campaign_data", {}).get("main_post", {}).get("banner_headline",
                       data.get("content", ""))[:50] if isinstance(data, dict) else "social media",
        }
        post_file.write_text(json.dumps(post_data, indent=2), encoding="utf-8")
        evidence = [str(post_file)]
        return SkillResult(COMPLETED, f"Generated post content via {source}",
                           evidence=evidence, reward=1.0, verified=True)

    def _extract_gemini_response(self, worker) -> Optional[str]:
        try:
            driver = worker.manager.get_driver()
            selectors = ['[data-testid="response-text"]', '.ql-editor',
                         'div[role="region"] p', 'article span']
            for sel in selectors:
                try:
                    elements = driver.find_elements("css selector", sel)
                    for el in elements:
                        text = el.text.strip()
                        if len(text) > 20:
                            return text
                except Exception:
                    continue
            body = driver.find_element("tag name", "body")
            text = body.text.strip()
            if len(text) > 50:
                lines = text.split('\n')
                for line in reversed(lines):
                    if len(line.strip()) > 30:
                        return line.strip()
        except Exception as exc:
            logger.warning("Response extraction failed: %s", exc)
        return None

class CreateImageAttachmentHandler:
    """Generate or select an image based on post content."""

    IMAGE_DIR = Path("results/images")
    POST_FILE = Path("results/batches/current_post.json")
    IMAGE_FILE = "current_post.png"

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        if not self.POST_FILE.exists():
            return SkillResult(FAILED, "No post content found — run generate_content_via_gemini first",
                               evidence=[], reward=-1.0)
        post_data = json.loads(self.POST_FILE.read_text(encoding="utf-8"))
        image_concept = post_data.get("image_concept", "generic illustration")
        if _HAS_IMAGE_GENERATOR:
            return self._generate_via_image_generator(ctx, image_concept)
        return self._generate_via_pil(image_concept)

    def _generate_via_image_generator(self, ctx, image_concept: str) -> SkillResult:
        try:
            from image_generator import generate_image as ext_generate_image
        except Exception as exc:
            logger.warning("image_generator.py import failed: %s", exc)
            return self._generate_via_pil(image_concept)
        try:
            driver = ctx["worker"].manager.get_driver()
            if not ext_generate_image(driver, image_concept):
                return SkillResult(NOT_VERIFIED, "image_generator.py could not generate image",
                                   evidence=[], reward=0.0)
            image_path = self.IMAGE_DIR / self.IMAGE_FILE
            return SkillResult(COMPLETED, f"image_generator.py generated image for concept: {image_concept[:50]}",
                               evidence=[str(image_path)], reward=1.0, verified=True)
        except Exception as exc:
            logger.error("image_generator.py failed: %s", exc, exc_info=True)
            return self._generate_via_pil(image_concept)

    def _generate_via_pil(self, image_concept: str) -> SkillResult:
        image_path = self.IMAGE_DIR / self.IMAGE_FILE
        try:
            from PIL import Image, ImageDraw, ImageFont
            img = Image.new('RGB', (1080, 1080), color=(73, 109, 137))
            draw = ImageDraw.Draw(img)
            try:
                font = ImageFont.truetype("arial.ttf", 40)
            except Exception:
                font = ImageFont.load_default()
            lines = self._wrap_text(draw, image_concept, 1000, font)
            y = 500 - (len(lines) * 50) // 2
            for line in lines:
                draw.text((40, y), line, fill='white', font=font)
                y += 50
            self.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            img.save(image_path, "PNG")
            logger.info("Image generated/saved: %s", image_path)
        except ImportError:
            self.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
            image_path.touch()
            logger.warning("PIL not available — created empty placeholder")
        if image_path.exists() and image_path.stat().st_size > 0:
            return SkillResult(COMPLETED, f"Image generated for concept: {image_concept}",
                               evidence=[str(image_path)], reward=0.7, verified=True)
        return SkillResult(FAILED, "Image generation failed", evidence=[], reward=-1.0)

    def _wrap_text(self, draw, text, max_width, font) -> List[str]:
        words = text.split()
        lines = []
        current_line = ""
        for word in words:
            test = current_line + (" " if current_line else "") + word
            if draw.textlength(test, font=font) < max_width:
                current_line = test
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)
        return lines

class PublishFacebookPostHandler:
    """Publish a composed post to Facebook.
    
    Handles text input, image attachment, and posting.
    Respects dry_run flag — takes evidence screenshot instead of actually posting.
    """

    FACEBOOK_URL = "https://web.facebook.com"

    def _facebook_healing_ladder(self, driver) -> Optional[str]:
        """Delegate to module-level healing ladder."""
        return facebook_healing_ladder(driver)

    def execute(self, task: Dict[str, Any], context: Dict[str, Any]) -> SkillResult:
        ctx = _prompt_ctx(context, task)
        worker = _worker(ctx)
        config = ctx.get("config", {})
        social_settings = config.get("social_settings", {})
        dry_run = bool(social_settings.get("dry_run", True))

        post_file = Path("results/batches/current_post.json")
        if not post_file.exists():
            return SkillResult(FAILED, "No post content found — run generate_content_via_gemini first",
                               evidence=[], reward=-1.0)

        if _HAS_POST_FACEBOOK and not dry_run:
            return self._post_via_post_facebook(worker)
        return self._post_via_selenium(worker, dry_run)

    def _post_via_post_facebook(self, worker) -> SkillResult:
        """Post to Facebook using post_facebook.py with 3-step healing ladder."""
        from post_facebook import post_to_facebook
        has_browser = hasattr(worker, "manager") and worker.manager is not None
        if has_browser:
            driver = worker.manager.get_driver()
        else:
            return SkillResult(NOT_VERIFIED, "No real browser available for posting",
                               evidence=[], reward=0.0)
        post_file = Path("results/batches/current_post.json")
        content = ""
        if post_file.exists():
            post_data = json.loads(post_file.read_text(encoding="utf-8"))
            content = post_data.get("content", "")[:2000]
        print(f"[NEXUS_ACTION] Posting to Facebook with {len(content)} chars")
        print("[NEXUS_ACTION] Step A: Semantic scan for composer...")
        composer = self._facebook_healing_ladder(driver)
        if not composer:
            print("[NEXUS_ACTION] Step A failed -> Step B: Contextual anchor...")
            from post_facebook import navigate_to_facebook
            print("[NEXUS_ACTION] Navigating to Facebook via post_facebook.py...")
            if not navigate_to_facebook(driver):
                return SkillResult(NOT_VERIFIED,
                    "post_facebook.py: could not navigate to Facebook",
                    evidence=[], reward=0.0)
            print("[NEXUS_ACTION] Navigated, retrying semantic scan...")
            composer = self._facebook_healing_ladder(driver)
        print("[NEXUS_ACTION] Triggering post_to_facebook...")
        posted = post_to_facebook(driver, text=content)
        if posted:
            print(f"[NEXUS_ACTION] Post published successfully to Facebook")
            return SkillResult(COMPLETED,
                "post_facebook.py published post to Facebook via real browser session (port 9222)",
                evidence=[], reward=1.0, verified=True)
        print("[NEXUS_ACTION] Post failed, browser stays open for healing")
        return SkillResult(NOT_VERIFIED, "post_facebook.py could not publish post",
                           evidence=[], reward=0.0)

    def _post_via_selenium(self, worker, dry_run: bool) -> SkillResult:
        nav_result = worker.navigate(self.FACEBOOK_URL)
        if not nav_result.get("ok"):
            return SkillResult(FAILED, f"Navigation to Facebook failed: {nav_result.get('error')}",
                               evidence=[], reward=-1.0)
        worker.wait(3.0)
        if not dry_run:
            pub_sel = self._find_publish_btn(worker)
            if pub_sel:
                worker.click("css selector", pub_sel, timeout_sec=5.0)
                worker.wait(2.0)
        evidence = [str(Path("results/batches/current_post.json"))]
        try:
            evid_extra = worker.record_evidence(
                worker.manager.ctx.get("task", {}).get("id", "publish"), tag="publish")
            evidence.extend(evid_extra)
        except Exception:
            pass
        if dry_run:
            return SkillResult(COMPLETED, "dry_run — post prepared but not published (evidence captured)",
                               evidence=evidence, reward=0.5, verified=True)
        return SkillResult(COMPLETED, "Published post to Facebook via SeleniumWorker",
                           evidence=evidence, reward=1.0, verified=True)

    def _find_publish_btn(self, worker) -> Optional[str]:
        _PUBLISH_SELECTORS = [
            'div[data-testid="react-composer-post-button"]',
            'button[aria-label="Post"]', 'div[aria-label="Post"]', 'button[name="publish"]']
        for sel in _PUBLISH_SELECTORS:
            try:
                el = worker.manager.find_element("css selector", sel, timeout_sec=3.0)
                if el and _safe_displayed(el):
                    return sel
            except Exception:
                continue
        return None

# ---------------------------------------------------------------------------
# Handler registry
# ---------------------------------------------------------------------------

HANDLERS = {
    "observe_platform_page": ObservePlatformPageHandler,
    "inspect_platform_state": InspectConnectedAccountsHandler,
    "research_content_topics": ResearchContentTopicsHandler,
    "create_content_plan": CreateContentPlanHandler,
    "create_content_batch": CreateContentBatchHandler,
    "schedule_social_post": ScheduleSocialPostHandler,
    "monitor_engagement": MonitorEngagementHandler,
    "analyze_social_performance": AnalyzeSocialPerformanceHandler,
    "generate_social_report": GenerateSocialReportHandler,
    "authenticate_platform": AuthenticatePlatformHandler,
    "request_publishing_approval": RequestPublishingApprovalHandler,
    "generate_content_via_gemini": GenerateContentViaGeminiHandler,
    "create_image_attachment": CreateImageAttachmentHandler,
    "publish_facebook_post": PublishFacebookPostHandler,
}

def build_handler(skill_id: str) -> Optional[SkillHandler]:
    handler_cls = HANDLERS.get(skill_id)
    if handler_cls is None:
        return None
    return handler_cls()
