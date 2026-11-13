"""Real Selenium browser worker for BrowserClaw.

Production execution layer. Wraps the existing browser.chrome_manager.ChromeManager
singleton (attach-first on debugger port 9222, otherwise auto-launch the
configured real profile) and provides:

- real navigation and page observation (URL, title, readyState, visible text,
  element detection, aria detection, visibility, clickability, staleness,
  page-change fingerprint, scroll position)
- real Selenium interactions (click, type, scroll, wait, search, reacquire)
- real evidence capture (screenshots + observation JSON) under results/evidence/
- real success-condition evaluation against observed browser state

This module contains no mock, fake, or simulated browser behavior. When the
real browser cannot be reached, every method reports failure honestly.
"""

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("BrowserClaw.selenium_worker")

DEFAULT_EVIDENCE_DIR = Path("results/evidence")

_ALPHA_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ALPHA_LOWER = "abcdefghijklmnopqrstuvwxyz"

_BRAIN_ACTIONS = ("WAIT", "SEARCH_TEXT", "SEARCH_ARIA", "SCROLL", "REFIND_ELEMENT")


def _xpath_literal(value: str) -> str:
    """Return an XPath 1.0 string literal for an arbitrary Python string."""
    if "'" not in value:
        return f"'{value}'"
    if '"' not in value:
        return f'"{value}"'
    parts = value.split("'")
    joined = ', "\'", '.join(f"'{part}'" for part in parts)
    return f"concat({joined})"


def _contains_ci_xpath(expr: str, needle: str) -> str:
    """Case-insensitive XPath contains() over an arbitrary node expression."""
    lowered = needle.lower()
    return (f"//*[contains(translate({expr}, '{_ALPHA_UPPER}', '{_ALPHA_LOWER}'), "
            f"{_xpath_literal(lowered)})]")


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")


class SeleniumWorker:
    """Real-browser execution worker backed by ChromeManager (Selenium only)."""

    def __init__(self, manager=None, dry_run: bool = True,
                 evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
                 anchor_cache=None):
        self.dry_run = bool(dry_run)
        self.evidence_dir = Path(evidence_dir)
        self._manager = manager
        self._held_element: Any = None
        self._last_fingerprint: Optional[str] = None
        self._last_observation: Optional[Dict[str, Any]] = None
        self._attach_mode: str = "unknown"

        from .anchor_cache import UiAnchorCache, DEFAULT_CACHE_PATH
        if anchor_cache is not None:
            self.anchor_cache = anchor_cache
        elif Path(DEFAULT_CACHE_PATH).exists():
            self.anchor_cache = UiAnchorCache(DEFAULT_CACHE_PATH)
        else:
            self.anchor_cache = None

    # ------------------------------------------------------------------
    # Browser lifecycle (attach-first, then auto-launch — ChromeManager logic)
    # ------------------------------------------------------------------

    @property
    def manager(self):
        if self._manager is None:
            from browser.chrome_manager import ChromeManager
            self._manager = ChromeManager()
        return self._manager

    def ensure_browser(self) -> Dict[str, Any]:
        """Attach to port 9222 when open, otherwise auto-launch Chrome on it."""
        try:
            manager = self.manager
            if manager.is_running():
                return {"ok": True, "mode": self._attach_mode or "existing-session"}
            port_was_open = manager.is_debugger_port_open()
            launched = manager.launch()
            if not launched:
                error = manager.last_error or "ChromeManager.launch() returned False"
                logger.error("Browser launch/attach failed: %s", error)
                return {"ok": False, "error": error}
            mode = "attach:9222" if port_was_open else "launch:9222"
            self._attach_mode = mode
            logger.info("Browser ready via %s (profile=%s)", mode, manager.profile_path)
            return {"ok": True, "mode": mode, "profile": manager.profile_path}
        except Exception as exc:
            logger.error("ensure_browser failed: %s", exc, exc_info=True)
            return {"ok": False, "error": str(exc)}

    def is_running(self) -> bool:
        try:
            return bool(self.manager.is_running())
        except Exception:
            return False

    def close(self) -> None:
        """NO-OP: Browser stays permanently open on port 9222.
        
        Per directive: Never quit the browser on element errors or timeouts.
        """
        logger.info("Browser kept open on port 9222 (no quit)")

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def navigate(self, url: str) -> Dict[str, Any]:
        browser = self.ensure_browser()
        if not browser.get("ok"):
            return browser
        try:
            result = self.manager.get(url)
            if not result.get("ok"):
                return {"ok": False, "error": result.get("error", "navigation failed")}
            time.sleep(1.0)
            return {"ok": True, "url": self.manager.get_current_url()}
        except Exception as exc:
            logger.error("navigate(%s) failed: %s", url, exc, exc_info=True)
            return {"ok": False, "error": str(exc)}

    def wait(self, seconds: float = 1.0) -> Dict[str, Any]:
        bounded = max(0.0, min(float(seconds), 5.0))
        time.sleep(bounded)
        return {"ok": True, "waited_sec": bounded}

    def scroll(self, pixels: int = 400) -> Dict[str, Any]:
        try:
            self.manager.execute_js("window.scrollBy(0, arguments[0]);", int(pixels))
            return {"ok": True, "pixels": int(pixels)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Real observation
    # ------------------------------------------------------------------

    def observe(self, target_text: Optional[str] = None,
                aria_label: Optional[str] = None) -> Dict[str, Any]:
        """Observe the real page through Selenium. Never synthesizes data."""
        obs: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "url": None,
            "title": None,
            "ready_state": None,
            "element_count": 0,
            "text_length": 0,
            "visible_text": "",
            "scroll_position": 0.0,
            "target_text": target_text,
            "target_aria": aria_label,
            "text_matches": 0,
            "aria_matches": 0,
            "visible_matches": 0,
            "clickable_matches": 0,
            "element_type_match": 0.0,
            "text_similarity": 0.0,
            "aria_similarity": 0.0,
            "element_visible": 0.0,
            "not_clickable": 0.0,
            "stale_error": False,
            "page_changed": False,
            "page_loaded": False,
            "observation_error": None,
        }
        try:
            driver = self.manager.get_driver()
            try:
                obs["url"] = driver.current_url
            except Exception as exc:
                obs["observation_error"] = f"current_url failed: {exc}"
            try:
                obs["title"] = driver.title
            except Exception as exc:
                obs["observation_error"] = f"title failed: {exc}"

            ready = self.manager.execute_js("return document.readyState;") or ""
            obs["ready_state"] = str(ready)
            obs["page_loaded"] = obs["ready_state"] == "complete"

            ratio = self.manager.execute_js(
                "var d=document.documentElement;"
                "var max=(d.scrollHeight - window.innerHeight);"
                "return max > 0 ? Math.min(1, window.scrollY / max) : 0;"
            )
            try:
                obs["scroll_position"] = float(ratio or 0.0)
            except (TypeError, ValueError):
                obs["scroll_position"] = 0.0

            count = self.manager.execute_js(
                "return document.querySelectorAll('*').length;")
            try:
                obs["element_count"] = int(count or 0)
            except (TypeError, ValueError):
                obs["element_count"] = 0

            text = self.manager.execute_js(
                "var b=document.body; return b ? b.innerText : '';") or ""
            obs["text_length"] = len(text)
            obs["visible_text"] = str(text)[:4000]

            fingerprint_src = f"{obs['url']}|{obs['title']}|{obs['text_length']}|{obs['element_count']}"
            fingerprint = hashlib.md5(fingerprint_src.encode("utf-8", "ignore")).hexdigest()
            if self._last_fingerprint is not None and fingerprint != self._last_fingerprint:
                obs["page_changed"] = True
            self._last_fingerprint = fingerprint

            obs["stale_error"] = self._check_stale()

            if target_text:
                self._observe_text_target(obs, target_text)
            if aria_label:
                self._observe_aria_target(obs, aria_label)

        except Exception as exc:
            obs["observation_error"] = str(exc)
            logger.error("observe() failed: %s", exc, exc_info=True)

        self._last_observation = obs
        return obs

    def _check_stale(self) -> bool:
        if self._held_element is None:
            return False
        try:
            from selenium.common.exceptions import StaleElementReferenceException
        except ImportError:
            return False
        try:
            self._held_element.is_displayed()
            return False
        except StaleElementReferenceException:
            self._held_element = None
            return True
        except Exception:
            self._held_element = None
            return False

    def _observe_text_target(self, obs: Dict[str, Any], target_text: str) -> None:
        try:
            matches = self.manager.find_elements(
                "xpath", _contains_ci_xpath("text()", target_text))
        except Exception as exc:
            obs["observation_error"] = f"text search failed: {exc}"
            return
        obs["text_matches"] = len(matches)
        if matches:
            visible = [el for el in matches if _safe_displayed(el)]
            clickable = [el for el in visible if _safe_enabled(el)]
            obs["visible_matches"] = len(visible)
            obs["clickable_matches"] = len(clickable)
            obs["element_visible"] = 1.0 if visible else 0.0
            obs["not_clickable"] = 1.0 if (visible and not clickable) else 0.0
            obs["text_similarity"] = 1.0
            try:
                tag = (matches[0].tag_name or "").lower()
            except Exception:
                tag = ""
            obs["element_type_match"] = 1.0 if tag in ("a", "button", "input",
                                                        "textarea", "select", "label") else 0.0
            self._held_element = matches[0]
        else:
            if target_text.lower() in (obs.get("title") or "").lower():
                obs["text_similarity"] = 0.5

    def _observe_aria_target(self, obs: Dict[str, Any], aria_label: str) -> None:
        try:
            matches = self.manager.find_elements(
                "xpath", _contains_ci_xpath("@aria-label", aria_label))
        except Exception as exc:
            obs["observation_error"] = f"aria search failed: {exc}"
            return
        obs["aria_matches"] = len(matches)
        if matches:
            visible = [el for el in matches if _safe_displayed(el)]
            obs["aria_similarity"] = 1.0
            if visible:
                obs["element_visible"] = 1.0
            if self._held_element is None:
                self._held_element = matches[0]

    # ------------------------------------------------------------------
    # Real interactions
    # ------------------------------------------------------------------

    def search_text(self, needle: str) -> Dict[str, Any]:
        obs = self.observe(target_text=needle)
        return {"ok": obs["observation_error"] is None,
                "matches": obs["text_matches"], "visible": obs["visible_matches"],
                "error": obs["observation_error"]}

    def search_aria(self, needle: str) -> Dict[str, Any]:
        obs = self.observe(aria_label=needle)
        return {"ok": obs["observation_error"] is None,
                "matches": obs["aria_matches"], "error": obs["observation_error"]}

    def refind(self, target_text: Optional[str] = None,
               aria_label: Optional[str] = None) -> Dict[str, Any]:
        self._held_element = None
        obs = self.observe(target_text=target_text, aria_label=aria_label)
        return {"ok": obs["observation_error"] is None,
                "text_matches": obs["text_matches"],
                "aria_matches": obs["aria_matches"],
                "stale_cleared": True,
                "error": obs["observation_error"]}

    def click(self, by: str, value: str, timeout_sec: float = 10.0) -> Dict[str, Any]:
        browser = self.ensure_browser()
        if not browser.get("ok"):
            return browser
        return self.manager.click(by, value, timeout_sec=timeout_sec)

    def type_text(self, by: str, value: str, text: str) -> Dict[str, Any]:
        browser = self.ensure_browser()
        if not browser.get("ok"):
            return browser
        return self.manager.send_keys(by, value, text)

    # ------------------------------------------------------------------
    # Anchor-cache fast-path + self-healing fallback
    # ------------------------------------------------------------------

    def click_cached(self, platform: str, action: str,
                     timeout_sec: float = 10.0) -> Dict[str, Any]:
        """Try cached selector first; on miss/failure re-scan and save new anchor.

        Returns dict with keys: ok, source ("cached" | "healed" | "none"),
        selector, success_count.
        """
        result: Dict[str, Any] = {"ok": False, "source": "none",
                                  "selector": None, "success_count": 0}
        if self.anchor_cache is None:
            return result

        entry = self.anchor_cache.get(platform, action)
        if entry is not None and entry.get("selector"):
            by, value = entry.get("by", "css selector"), entry["selector"]
            logger.debug("Anchor cache HIT  %s/%s  selector=%s", platform, action, value)
            browser = self.ensure_browser()
            if not browser.get("ok"):
                return result
            ok = self.manager.click(by, value, timeout_sec=timeout_sec).get("ok", False)
            if ok:
                self.anchor_cache.hit(platform, action, value)
                result.update(ok=True, source="cached", selector=value,
                              success_count=self.anchor_cache.get(platform, action)["success_count"])
                return result
            else:
                logger.info("Anchor cache STALE %s/%s — triggering self-heal", platform, action)
                self.anchor_cache.miss(platform, action)

        # Self-healing: run recovery scan to rediscover target
        healed_ok, healed_selector, healed_by = self._self_heal_click(platform, action)
        if healed_ok and healed_selector:
            self.anchor_cache.replace(platform, action, healed_selector, healed_by)
            browser = self.ensure_browser()
            if browser.get("ok"):
                r = self.manager.click(healed_by, healed_selector, timeout_sec=timeout_sec)
                if r.get("ok"):
                    self.anchor_cache.hit(platform, action, healed_selector)
                    result.update(ok=True, source="healed", selector=healed_selector,
                                  success_count=self.anchor_cache.get(platform, action)["success_count"])
        return result

    def _self_heal_click(self, platform: str, action: str
                         ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Run the full recovery sequence to find a working selector for (platform, action)."""
        obs = self.observe()
        if obs.get("observation_error"):
            logger.warning("Self-heal blocked: observation error")
            return False, None, None

        title = (obs.get("title") or "").lower()
        text = (obs.get("visible_text") or "").lower()
        url = (obs.get("url") or "").lower()

        candidates: List[Tuple[str, str]] = []
        # Text-based candidates
        for needle in (action, f"{platform} {action}", f"post", "publish", "create"):
            found = self.search_text(needle)
            if found.get("visible", 0) > 0:
                candidates.append(("text", needle))
        # ARIA-based candidates
        for needle in (action, f"{platform} {action}", "post", "publish", "create"):
            found = self.search_aria(needle)
            if found.get("matches", 0) > 0:
                candidates.append(("aria", needle))

        for by, value in candidates:
            logger.debug("Self-heal probing candidate by=%s value=%s", by, value[:60])
            probe = self.click(by, value, timeout_sec=3.0)
            if probe.get("ok"):
                # Prefer CSS attribute selectors for persistence
                if by == "css selector" and value.startswith("["):
                    return True, value, "css selector"
                return True, value, by

        # Fallback: refind any clickable element
        r = self.refind()
        if r.get("ok") and self._held_element is not None:
            try:
                tag = self._held_element.tag_name
                selector = f"{tag}"
                if self._held_element.get_attribute("class"):
                    selector += f".{(self._held_element.get_attribute('class') or '')[:30]}"
                return True, selector, "css selector"
            except Exception:
                pass
        return False, None, None

    def execute_action(self, action_name: str,
                       context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Map a V0.6 action name to a real Selenium operation."""
        context = context or {}
        action = (action_name or "WAIT").upper()
        target_text = context.get("target_text")
        aria_label = context.get("aria_label")

        if action == "WAIT":
            result = self.wait(context.get("seconds", 1.0))
        elif action == "SEARCH_TEXT":
            if not target_text:
                return {"ok": False, "error": "SEARCH_TEXT requires target_text"}
            result = self.search_text(target_text)
        elif action == "SEARCH_ARIA":
            if not aria_label:
                if target_text:
                    aria_label = target_text
                else:
                    return {"ok": False, "error": "SEARCH_ARIA requires aria_label"}
            result = self.search_aria(aria_label)
        elif action == "SCROLL":
            result = self.scroll(int(context.get("pixels", 400)))
        elif action == "REFIND_ELEMENT":
            result = self.refind(target_text, aria_label)
        else:
            return {"ok": False, "error": f"unknown action: {action}"}
        result.setdefault("action", action)
        return result

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    def record_evidence(self, task_id: str, observation: Optional[Dict[str, Any]] = None,
                        tag: str = "obs") -> List[str]:
        """Save real screenshot + observation JSON. Returns saved file paths."""
        stamp = _now_stamp()
        target_dir = self.evidence_dir / str(task_id) / f"{stamp}_{tag}"
        paths: List[str] = []
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Cannot create evidence dir %s: %s", target_dir, exc)
            return paths

        obs = observation if observation is not None else self._last_observation
        if obs is not None:
            obs_path = target_dir / "observation.json"
            try:
                obs_path.write_text(json.dumps(obs, indent=2, default=str),
                                    encoding="utf-8")
                paths.append(str(obs_path))
            except OSError as exc:
                logger.error("Cannot write observation evidence: %s", exc)

        screenshot_path = target_dir / "page.png"
        shot = self.manager.take_screenshot(str(screenshot_path))
        if shot.get("ok") and shot.get("size_bytes", 0) > 0:
            paths.append(str(screenshot_path))
        else:
            logger.warning("Screenshot not captured: %s", shot.get("error"))
            note_path = target_dir / "screenshot_error.txt"
            try:
                note_path.write_text(str(shot.get("error", "unknown screenshot error")),
                                     encoding="utf-8")
                paths.append(str(note_path))
            except OSError:
                pass
        return paths

    # ------------------------------------------------------------------
    # Real verification
    # ------------------------------------------------------------------

    def evaluate_condition(self, condition: str,
                           observation: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        """Evaluate a success condition against real observed browser state.

        Supported vocabulary:
          page_loaded | observation_captured | evidence_saved |
          url_matches:<substr> | title_contains:<substr> |
          text_present:<substr> | aria_present:<substr> |
          text_matches>0 | aria_matches>0 | element_count>0 | not_login_wall
        Unsupported conditions return (False, reason) so callers can decide
        honestly rather than fabricating success.
        """
        obs = observation if observation is not None else self._last_observation
        if obs is None:
            return False, "no observation available"

        condition = (condition or "").strip()
        lowered = condition.lower()

        if lowered == "page_loaded":
            return bool(obs.get("page_loaded")), f"ready_state={obs.get('ready_state')}"
        if lowered == "observation_captured":
            captured = bool(obs.get("url") and obs.get("ready_state"))
            return captured, f"url={obs.get('url')} ready_state={obs.get('ready_state')}"
        if lowered == "evidence_saved":
            evidence = obs.get("_evidence") or []
            return bool(evidence), f"evidence_files={len(evidence)}"
        if lowered.startswith("url_matches:"):
            needle = condition.split(":", 1)[1].strip().lower()
            found = needle in (obs.get("url") or "").lower()
            return found, f"url={obs.get('url')} needle={needle}"
        if lowered.startswith("title_contains:"):
            needle = condition.split(":", 1)[1].strip().lower()
            found = needle in (obs.get("title") or "").lower()
            return found, f"title={obs.get('title')} needle={needle}"
        if lowered.startswith("text_present:"):
            needle = condition.split(":", 1)[1].strip().lower()
            found = needle in (obs.get("visible_text") or "").lower() or \
                needle in (obs.get("title") or "").lower()
            return found, f"text_length={obs.get('text_length')} needle={needle}"
        if lowered.startswith("aria_present:"):
            needle = condition.split(":", 1)[1].strip().lower()
            return obs.get("aria_matches", 0) > 0, f"aria_matches={obs.get('aria_matches')}"
        if lowered == "text_matches>0":
            return obs.get("text_matches", 0) > 0, f"text_matches={obs.get('text_matches')}"
        if lowered == "aria_matches>0":
            return obs.get("aria_matches", 0) > 0, f"aria_matches={obs.get('aria_matches')}"
        if lowered == "element_count>0":
            return obs.get("element_count", 0) > 0, f"element_count={obs.get('element_count')}"
        if lowered == "not_login_wall":
            wall, detail = detect_login_wall(obs)
            return (not wall), detail

        return False, f"unsupported condition (handler must verify honestly): {condition}"

    def verify(self, conditions: List[str],
               observation: Optional[Dict[str, Any]] = None) -> Tuple[bool, List[str]]:
        """Return (all_conditions_met, per-condition details)."""
        details: List[str] = []
        all_ok = True
        for condition in conditions or []:
            ok, detail = self.evaluate_condition(condition, observation)
            details.append(f"{condition}: {'ok' if ok else 'fail'} ({detail})")
            all_ok = all_ok and ok
        return all_ok, details

    # ------------------------------------------------------------------
    # Brain-driven observation mission
    # ------------------------------------------------------------------

    def run_browser_mission(self, task_id: str, url: str,
                            target_text: Optional[str] = None,
                            aria_label: Optional[str] = None,
                            success_conditions: Optional[List[str]] = None,
                            max_steps: int = 4, decider: Any = None) -> Dict[str, Any]:
        """Drive a real observation cycle: navigate -> observe -> brain decide
        -> real action -> re-observe -> verify -> record evidence.

        Returns a dict with real status only. `verified` is True only when the
        success conditions genuinely matched observed browser state.
        """
        result: Dict[str, Any] = {
            "ok": False, "verified": False, "blocked": False,
            "error": None, "reason": "", "observation": None,
            "evidence": [], "actions": [], "steps": 0,
        }

        nav = self.navigate(url)
        if not nav.get("ok"):
            result["error"] = nav.get("error", "navigation failed")
            result["reason"] = f"navigation failed: {result['error']}"
            logger.error("Mission %s could not reach %s: %s", task_id, url, result["error"])
            return result
        result["ok"] = True

        conditions = success_conditions or ["observation_captured"]
        context = {"target_text": target_text, "aria_label": aria_label}
        final_obs: Optional[Dict[str, Any]] = None
        evidence: List[str] = []

        steps = max(1, int(max_steps))
        for step in range(steps):
            obs = self.observe(target_text=target_text, aria_label=aria_label)
            final_obs = obs
            result["steps"] = step + 1
            if step == 0:
                evidence.extend(self.record_evidence(task_id, obs, tag="step0"))
            obs["_evidence"] = evidence

            verified, details = self.verify(conditions, obs)
            result["reason"] = " | ".join(details)
            if verified:
                result["verified"] = True
                break

            if obs.get("observation_error"):
                result["error"] = obs["observation_error"]

            decision_source = "manual"
            if decider is not None:
                try:
                    decision = decider.decide(obs)
                    action_name = decision.action_name
                    decision_source = decision.source
                    result["actions"].append({
                        "step": step, "action": action_name,
                        "source": decision_source,
                        "vector": [round(float(v), 4) for v in decision.vector],
                    })
                except Exception as exc:
                    logger.warning("Decider failed (%s) — using WAIT", exc)
                    action_name = "WAIT"
                    result["actions"].append({"step": step, "action": "WAIT",
                                              "source": f"decider-error:{exc}"})
            else:
                action_name = "WAIT"
                result["actions"].append({"step": step, "action": "WAIT",
                                          "source": decision_source})

            action_result = self.execute_action(action_name, context)
            logger.info("task=%s step=%d brain_action=%s (%s) ok=%s",
                        task_id, step, action_name, decision_source,
                        action_result.get("ok"))
            if not action_result.get("ok"):
                result["actions"][-1]["detail"] = action_result.get("error", "action failed")

            if step == steps - 1:
                final_obs = self.observe(target_text=target_text, aria_label=aria_label)
                evidence.extend(self.record_evidence(task_id, final_obs, tag="final"))
                final_obs["_evidence"] = evidence
                verified, details = self.verify(conditions, final_obs)
                result["reason"] = " | ".join(details)
                if verified:
                    result["verified"] = True

        if final_obs is None:
            final_obs = self.observe(target_text=target_text, aria_label=aria_label)
            evidence.extend(self.record_evidence(task_id, final_obs, tag="final"))
            final_obs["_evidence"] = evidence

        final_obs.pop("_evidence", None)
        result["observation"] = final_obs
        result["evidence"] = evidence

        if result["verified"]:
            result["reason"] = result["reason"] or "success conditions verified against real page"
        elif not evidence:
            result["error"] = result["error"] or "no evidence captured"
            result["reason"] = "no real evidence captured"
        return result


def _safe_displayed(element: Any) -> bool:
    try:
        return bool(element.is_displayed())
    except Exception:
        return False


def _safe_enabled(element: Any) -> bool:
    try:
        return bool(element.is_enabled())
    except Exception:
        return False


def detect_login_wall(observation: Dict[str, Any]) -> Tuple[bool, str]:
    """Heuristic detection of an authentication wall from a real observation."""
    url = (observation.get("url") or "").lower()
    title = (observation.get("title") or "").lower()
    text = (observation.get("visible_text") or "").lower()

    login_markers = ("login", "log-in", "signin", "sign-in", "authwall",
                     "authenticate", "sso")
    for marker in login_markers:
        if marker in url:
            return True, f"login marker '{marker}' in url={observation.get('url')}"
    title_markers = ("log in", "sign in", "login", "sign in to continue")
    for marker in title_markers:
        if marker in title:
            return True, f"login marker '{marker}' in title={observation.get('title')}"
    body_markers = ("log in to continue", "sign in to continue", "create an account",
                    "password", "forgot password")
    hits = [m for m in body_markers if m in text]
    if hits:
        return True, f"login markers in page text: {hits}"
    return False, "no login wall detected"
