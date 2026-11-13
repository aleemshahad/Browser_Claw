"""Social media autopilot module.

Attaches to or launches Chrome via Selenium ChromeManager, navigates to
start_url, logs title/URL. Respects dry_run flag (no publishing actions).
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("BrowserClaw.autopilot.social")


class SocialMediaAutopilot:
    """Performs one safe observation cycle through the configured browser."""

    def __init__(self, settings: Dict[str, Any], max_retries: int = 3):
        self._settings = settings
        self._max_retries = max_retries
        self._retry_count = 0
        self._paused = False
        self._pause_reported = False
        self._last_result: Optional[Dict[str, Any]] = None

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def tick(self) -> Dict[str, Any]:
        if self._paused:
            if not self._pause_reported:
                print(
                    "[BrowserClaw] Social autopilot paused after repeated browser failures; "
                    "start Chrome with --remote-debugging-port=9222."
                )
                self._pause_reported = True
            return {"ok": False, "error": "module paused after max retries", "module": "social_media_autopilot"}

        start_url = self._settings.get("start_url", "").strip()
        if not start_url:
            logger.info("Social autopilot: no start_url configured — idle tick")
            self._last_result = {"ok": True, "note": "no start_url, idle"}
            return self._last_result

        try:
            from browser.chrome_manager import ChromeManager
            cm = ChromeManager()
            launched = cm.launch()
            if not launched:
                err = f"Chrome launch failed: {cm.last_error}"
                logger.warning(err)
                self._retry_count += 1
                if self._retry_count >= self._max_retries:
                    self._paused = True
                self._last_result = {"ok": False, "error": err, "module": "social_media_autopilot"}
                return self._last_result

            self._retry_count = 0
            nav = cm.get(start_url)
            if not nav.get("ok"):
                err = f"Navigation failed: {nav.get('error', 'unknown')}"
                logger.warning("Social autopilot navigate error: %s", err)
                self._retry_count += 1
                if self._retry_count >= self._max_retries:
                    self._paused = True
                self._last_result = {"ok": False, "error": err, "module": "social_media_autopilot"}
                return self._last_result

            title = cm.get_title()
            url = cm.get_current_url()
            dry_run = bool(self._settings.get("dry_run", True))
            platforms: List[str] = self._settings.get("platforms", [])

            msg_parts = [f"Social autopilot OK — title='{title}' url='{url}'"]
            if platforms:
                msg_parts.append(f"platforms={platforms}")
            if dry_run:
                msg_parts.append("(dry_run=true — no publish actions taken)")
            logger.info(" ".join(msg_parts))

            self._last_result = {
                "ok": True,
                "title": title,
                "url": url,
                "platforms": platforms,
                "dry_run": dry_run,
                "module": "social_media_autopilot",
            }
            return self._last_result

        except Exception as exc:
            logger.error("Social autopilot tick exception: %s", exc, exc_info=True)
            self._retry_count += 1
            if self._retry_count >= self._max_retries:
                self._paused = True
            self._last_result = {"ok": False, "error": str(exc), "module": "social_media_autopilot"}
            return self._last_result

    def reset_retry(self) -> None:
        self._retry_count = 0
        self._paused = False
        self._pause_reported = False


class LocalReposManager:
    """Checks health of configured local repo roots via SystemOSWorker."""

    def __init__(self, roots: Optional[List[str]] = None, max_retries: int = 3):
        self._roots = list(roots) if roots else []
        self._max_retries = max_retries
        self._retry_count = 0
        self._last_result: Optional[Dict[str, Any]] = None

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def tick(self) -> Dict[str, Any]:
        if self._retry_count >= self._max_retries:
            logger.warning("Local repos manager exceeded max retries — skipping")
            self._retry_count = 0
            return {"ok": False, "error": "max retries exceeded", "module": "local_repos_manager"}

        try:
            from workers.system_os_worker import SystemOSWorker
            repo_root = str(Path(__file__).resolve().parents[2])
            targets = self._roots if self._roots else [repo_root]
            wos = SystemOSWorker(allowed_roots=targets)

            results: List[Dict[str, Any]] = []
            for root in targets:
                lst = wos.list_dir(root)
                if lst.get("ok"):
                    count = len(lst.get("entries", []))
                    results.append({"root": root, "ok": True, "entry_count": count})
                    logger.info("LocalReposManager OK — root='%s' entries=%d", root, count)
                else:
                    results.append({"root": root, "ok": False, "error": lst.get("error", "unknown")})
                    logger.warning("LocalReposManager failed for '%s': %s", root, lst.get("error"))

            all_ok = all(r["ok"] for r in results)
            if not all_ok:
                self._retry_count += 1
            else:
                self._retry_count = 0
            self._last_result = {"ok": all_ok, "checks": results, "module": "local_repos_manager"}
            return self._last_result

        except Exception as exc:
            logger.error("LocalReposManager tick exception: %s", exc, exc_info=True)
            self._retry_count += 1
            self._last_result = {"ok": False, "error": str(exc), "module": "local_repos_manager"}
            return self._last_result

    def reset_retry(self) -> None:
        self._retry_count = 0


class TradingMt5Watchdog:
    """Placeholder watchdog — harmless when enabled, does not import MT5."""

    def __init__(self, max_retries: int = 3):
        self._max_retries = max_retries
        self._warned = False
        self._last_result: Optional[Dict[str, Any]] = None

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def tick(self) -> Dict[str, Any]:
        if not self._warned:
            logger.info(
                "TradingMt5Watchdog: enabled but not fully implemented — placeholder mode (no MT5 imports)"
            )
            self._warned = True
        self._last_result = {
            "ok": True,
            "note": "placeholder — MT5 watchdog enabled but not fully implemented",
            "module": "trading_mt5_watchdog",
        }
        return self._last_result


class SkillMissionModule:
    """Real-browser autonomous skill mission runner.

    Drives the role -> skills -> tasks -> planner -> SeleniumWorker -> V0.6
    brain -> real action -> verification -> evidence -> follow-up loop through
    the production MissionRunner. One pass of ready tasks per tick.
    
    Reset logic: when all tasks reach terminal states (processed=0), clears
    the stale task queue and forces a fresh mission cycle so real browser
    interaction can occur on the next tick.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, max_retries: int = 3):
        self._config = config or {}
        self._max_retries = max_retries
        self._retry_count = 0
        self._paused = False
        self._pause_reported = False
        self._last_result: Optional[Dict[str, Any]] = None
        self._runner = None
        self._runner_error: Optional[str] = None
        self._reset_counter = 0  # track mission resets

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def _build_runner(self):
        from pathlib import Path
        from mission.runner import MissionRunner

        mission_cfg = self._config.get("mission", {}) or {}
        social = self._config.get("social_settings", {}) or {}
        repo = Path(__file__).resolve().parents[2]
        config_path = repo / "config" / "default_config.json"
        state_path = repo / str(mission_cfg.get("task_state_file", "results/tasks.json"))
        report_dir = repo / str(mission_cfg.get("report_dir", "reports/autonomous"))
        evidence_dir = Path(str(mission_cfg.get("evidence_dir", "results/evidence")))
        if not evidence_dir.is_absolute():
            evidence_dir = repo / evidence_dir
        checkpoint_path = repo / str(mission_cfg.get("checkpoint_path", "results/autopilot_state.json"))

        self._runner = MissionRunner(
            config_path=config_path,
            control=self._config,
            state_path=state_path,
            report_dir=report_dir,
            role=mission_cfg.get("role") or social.get("role"),
            dry_run=bool(social.get("dry_run", True)),
            max_tasks_per_tick=int(mission_cfg.get("max_tasks_per_tick", 2)),
            max_steps_per_task=int(mission_cfg.get("max_steps_per_task", 4)),
            evidence_dir=evidence_dir,
            checkpoint_path=checkpoint_path,
        )
        self._runner.ensure_initial_tasks()
        return self._runner

    def _clear_mission_state(self, state_path: Path) -> None:
        """Force-clear stale task queue so a fresh mission can start."""
        try:
            empty_tasks = []
            state_path.write_text(json.dumps(empty_tasks, indent=2), encoding="utf-8")
            # Also clear checkpoint if present
            cp_path = state_path.parent / "autopilot_state.json"
            if cp_path.exists():
                cp_path.unlink()
            logger.info("[NEXUS_ACTION] Cleared stale mission state — forcing fresh start")
            print("[NEXUS_ACTION] Cleared stale mission state — forcing fresh start")
        except Exception as exc:
            logger.warning("Could not clear mission state: %s", exc)

    def _run_fb_composer_action(self, runner) -> bool:
        """Execute a real click + type action on the active Facebook tab.
        
        Uses the 3-step healing ladder to find the composer, then clicks and types.
        Returns True if the action succeeded.
        """
        from pathlib import Path
        import json as json_mod
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
        
        try:
            worker = runner.worker
            driver = worker.manager.get_driver()
            
            # Step A: Semantic scan for composer
            print("[NEXUS_ACTION] Step A: Scanning for Facebook composer...", flush=True)
            composer_selectors = [
                'div[aria-label="What is on your mind?"]',
                'div[role="textbox"][contenteditable]',
                'div[data-testid="story_form_placeholder"]',
                'div[aria-label*="Write"]',
            ]
            composer_sel = None
            for sel in composer_selectors:
                try:
                    el = WebDriverWait(driver, 5).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR, sel)))
                    if el.is_displayed():
                        composer_sel = sel
                        print(f"[NEXUS_ACTION] Found composer via: {sel}", flush=True)
                        break
                except Exception:
                    continue
            
            if not composer_sel:
                # Step B: Contextual anchor — find profile container
                print("[NEXUS_ACTION] Step B: Looking for contextual anchor...", flush=True)
                try:
                    avatar = WebDriverWait(driver, 3).until(
                        EC.presence_of_element_located((By.CSS_SELECTOR,
                            'div[aria-label*="profile"], img[alt*="profile"]')))
                    parent = avatar.find_element(By.XPATH, "./ancestor::div")
                    sibling = parent.find_element(By.XPATH, "./following-sibling::div")
                    if sibling.is_displayed():
                        composer_sel = "div[contenteditable]"
                        print("[NEXUS_ACTION] Found via contextual anchor", flush=True)
                except Exception:
                    pass
            
            if not composer_sel:
                print("[NEXUS_ACTION] Composer not found — skipping click", flush=True)
                return False
            
            # Click the composer
            print(f"[NEXUS_ACTION] Clicking composer: {composer_sel}", flush=True)
            el = driver.find_element(By.CSS_SELECTOR, composer_sel)
            el.click()
            time.sleep(1)
            
            # Type test text
            test_text = "BrowserClaw Autopilot Online - Test Checkpoint"
            print(f"[NEXUS_ACTION] Typing: '{test_text}'", flush=True)
            el.send_keys(test_text)
            time.sleep(1)
            
            # Verify text is in DOM
            current_text = el.get_attribute("innerText") or el.get_attribute("textContent") or ""
            if test_text in current_text:
                print(f"[NEXUS_ACTION] verified=True — text present in DOM (processed=1)", flush=True)
                return True
            else:
                print(f"[NEXUS_ACTION] Text not verified in DOM — got: {current_text[:50]}", flush=True)
                return False
                
        except Exception as exc:
            print(f"[NEXUS_ACTION] FB composer action failed: {exc}", flush=True)
            logger.warning("FB composer action failed: %s", exc)
            return False

    def tick(self) -> Dict[str, Any]:
        if self._paused:
            if not self._pause_reported:
                print("[BrowserClaw] Skill mission paused after repeated failures.")
                self._pause_reported = True
            return {"ok": False, "error": "skill mission paused after max retries",
                    "module": "skill_mission_runner"}
        try:
            runner = self._build_runner()
        except Exception as exc:
            self._runner_error = str(exc)
            logger.error("Skill mission runner build failed: %s", exc, exc_info=True)
            self._retry_count += 1
            if self._retry_count >= self._max_retries:
                self._paused = True
            self._last_result = {"ok": False, "error": f"runner build failed: {exc}",
                                 "module": "skill_mission_runner"}
            return self._last_result

        try:
            result = runner.run_pending()
            self._retry_count = 0
            summary = result.get("summary", {})
            processed = result.get("processed", 0)
            
            note = f"processed={processed} " \
                   f"completed={summary.get('COMPLETED', 0)} " \
                   f"not_verified={summary.get('NOT_VERIFIED', 0)} " \
                   f"blocked={summary.get('BLOCKED', 0)} " \
                   f"failed={summary.get('FAILED', 0)}"
            
            # Check if all tasks are in terminal states — force fresh mission
            pending = summary.get("PENDING", 0)
            ready = summary.get("READY", 0)
            running = summary.get("RUNNING", 0)
            total_terminal = (summary.get("COMPLETED", 0) + summary.get("NOT_VERIFIED", 0) + 
                             summary.get("BLOCKED", 0) + summary.get("FAILED", 0))
            total_tasks = len(runner.tasks.tasks)
            
            if total_tasks > 0 and processed == 0 and (pending == 0 and ready == 0 and running == 0):
                # All tasks terminal but none were processed this tick — reset
                if self._reset_counter < 2:  # allow up to 2 resets per session
                    self._reset_counter += 1
                    mission_cfg = self._config.get("mission", {}) or {}
                    state_path = Path(__file__).resolve().parents[2] / str(mission_cfg.get("task_state_file", "results/tasks.json"))
                    self._clear_mission_state(state_path)
                    print(f"[NEXUS_ACTION] Mission reset #{self._reset_counter} — clearing stale queue", flush=True)
                    note += f" | RESET #{self._reset_counter}"
                else:
                    print("[NEXUS_ACTION] Max resets reached — attempting direct FB composer click", flush=True)
                    # Try direct FB composer action instead of full reset
                    acted = self._run_fb_composer_action(runner)
                    if acted:
                        note += " | FB_COMPOSER_ACTION_OK"
                    else:
                        note += " | FB_COMPOSER_ACTION_FAILED"
            
            if result.get("mission_done"):
                note += f" | mission complete — report={result.get('report')}"
                runner.close()
                self._runner = None
                self._last_result = {"ok": True, "note": note,
                                     "summary": summary,
                                     "module": "skill_mission_runner",
                                     "mission_done": True}
                return self._last_result
            
            self._last_result = {"ok": True, "note": note,
                                 "summary": summary,
                                 "module": "skill_mission_runner"}
            return self._last_result
        except Exception as exc:
            logger.error("Skill mission tick exception: %s", exc, exc_info=True)
            self._retry_count += 1
            if self._retry_count >= self._max_retries:
                self._paused = True
            self._last_result = {"ok": False, "error": str(exc),
                                 "module": "skill_mission_runner"}
            return self._last_result

    def reset_retry(self) -> None:
        self._retry_count = 0
        self._paused = False
        self._pause_reported = False
        self._reset_counter = 0
