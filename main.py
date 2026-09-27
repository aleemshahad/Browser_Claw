"""NEXUS v09 — autonomous multi-platform posting loop.

One cycle:
  1. Read control config (dry_run gate + loop settings)
  2. Gemini drafts a fresh 1-2 sentence idea (falls back to the saved caption)
  3. For every target platform: make sure a tab exists, open its composer,
     type the idea, verify the text, then publish (unless dry_run)
  4. Record the result so the bandit can learn from it next cycle

A platform that fails does not stop the cycle: the penalty is recorded and the
run moves to the next platform, which is what makes the loop self-improving.
"""

import asyncio
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.platform_specs import fit_text
from browser.cdp_engine import (
    CDPEngine,
    close_tab,
    find_page_target,
    list_page_targets,
    open_tab,
)

logger = logging.getLogger("nexus.main")

BASE = Path(__file__).resolve().parent
RESULTS_FILE = BASE / "results" / "v09_cycle_results.json"
ACTIVITY_FILE = BASE / "data" / "activity_history.json"
STRATEGY_FILE = BASE / "config" / "strategy.json"
FLOW_FILE = BASE / "config" / "flows.json"
BANNER_FILE = BASE / "data" / "current_cycle_banner.png"
GEMINI_URL_HINT = "gemini.google.com"
# The 2-tab memory rule: one permanent Gemini tab plus one reused social tab.
MAX_TABS = 2


def load_control(path: str) -> Dict[str, Any]:
    """Read nexus_control.json with a safe default shape.

    `utf-8-sig` rather than `utf-8`: on Windows a config saved from Notepad or
    written by PowerShell's `Set-Content -Encoding UTF8` carries a BOM, and
    plain `utf-8` turns that into a JSONDecodeError. The whole control file
    would then read as missing and the cycle would refuse to start.
    """
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except Exception as exc:
        logger.warning("Could not read control file %s: %s", path, exc)
        return {}


def load_flows() -> Dict[str, Dict[str, Any]]:
    """Load the declarative platform mission registry."""
    try:
        data = json.loads(FLOW_FILE.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.error("Could not read flow registry %s: %s", FLOW_FILE, exc)
        return {}


def flow_for(platform: str) -> Dict[str, Any]:
    return load_flows().get(str(platform).lower(), {})


def flow_url_hint(platform: str) -> str:
    from urllib.parse import urlparse

    return urlparse(str(flow_for(platform).get("url", ""))).netloc.replace("www.", "")


def resolve_platforms(control: Dict[str, Any]) -> List[str]:
    """Resolve targets from flows.json, optionally narrowing them safely."""
    flow_names = list(load_flows())
    configured = (control.get("social_settings", {}) or {}).get("platforms")
    if isinstance(configured, list) and configured:
        allowed = {str(p).lower() for p in configured}
        return [name for name in flow_names if name in allowed and flow_for(name).get("flow")]
    return [name for name in flow_names if flow_for(name).get("flow")]


async def tab_is_alive(target: Optional[Dict[str, Any]], timeout: float = 8.0
                       ) -> bool:
    """Cheap liveness probe for a page tab.

    A social SPA left on a heavy page can wedge its main thread so completely
    that every `Runtime.evaluate` times out forever. `eval_js` swallows the
    timeout and hands back None, so a trivial `1+1` returning anything other
    than 2 is the signal that the tab needs replacing rather than reusing.
    """
    if not target or not target.get("ws_url"):
        return False
    engine = CDPEngine()
    try:
        if not await engine.connect(target=target):
            return False
        result = await engine.eval_js("1+1", timeout_sec=timeout)
        return result == 2
    except Exception:
        return False
    finally:
        try:
            await engine.close()
        except Exception:
            pass


async def open_fresh_social_tab(platform: str, dead_target: Optional[Dict[str, Any]]
                               ) -> Optional[Dict[str, Any]]:
    """Close a dead social tab and open a clean one on `platform`.

    A wedged SPA tab cannot be recovered by navigating away from it: its main
    thread is already dead, so `Page.navigate` and every `Runtime.evaluate`
    time out forever. Replacing the target is the only way back.
    """
    if dead_target and dead_target.get("id"):
        close_tab(dead_target["id"])
    url = flow_for(platform).get("url", "")
    logger.info("STAGE 1: opening a fresh social tab on %s", url)
    if not open_tab(url):
        return None
    hint = flow_url_hint(platform)
    for _ in range(12):
        await asyncio.sleep(2.0)
        target = find_page_target(hint)
        if target and await tab_is_alive(target):
            return target
    return None


async def enforce_two_tabs(platforms: List[str]) -> Dict[str, Any]:
    """STAGE 1: keep exactly two tabs — Gemini plus one reusable social tab.

    On a 4GB machine every extra tab is real RAM, so the carousel never opens a
    third tab: platform switching happens with Page.navigate inside Tab 2. Any
    surplus tab is closed here rather than accumulating over cycles.
    """
    pages = list_page_targets()
    gemini = find_page_target(GEMINI_URL_HINT)
    social_hint = flow_url_hint(platforms[0]) if platforms else None
    social = None
    for name in platforms:
        social = find_page_target(flow_url_hint(name))
        if social:
            social_hint = flow_url_hint(name)
            break

    if not gemini:
        logger.info("STAGE 1: opening the Gemini tab")
        open_tab("https://gemini.google.com/app")
        for _ in range(8):
            await asyncio.sleep(2.0)
            gemini = find_page_target(GEMINI_URL_HINT)
            if gemini:
                break

    if not social and platforms:
        logger.info("STAGE 1: opening the reusable social tab")
        open_tab(flow_for(platforms[0]).get("url", ""))
        for _ in range(8):
            await asyncio.sleep(2.0)
            for name in platforms:
                social = find_page_target(flow_url_hint(name))
                if social:
                    break
            if social:
                break
    elif social and not await tab_is_alive(social):
        # Never reuse a wedged tab: every later CDP call would just burn its
        # full timeout and the whole cycle would crawl.
        logger.warning(
            "STAGE 1: social tab is unresponsive, replacing it with a fresh one"
        )
        social = await open_fresh_social_tab(platforms[0], social) if platforms else None

    keep_ids = {t.get("id") for t in (gemini, social) if t}
    pages = list_page_targets()
    if len(pages) > MAX_TABS:
        surplus = [t for t in pages if t.get("id") not in keep_ids]
        logger.warning(
            "STAGE 1: %d tabs open, closing %d to honour the 2-tab rule",
            len(pages), len(surplus),
        )
        for t in surplus:
            close_tab(t.get("id", ""))
        pages = list_page_targets()

    logger.info(
        "STAGE 1 tabs: open=%d gemini=%s social=%s",
        len(pages), "yes" if gemini else "no", "yes" if social else "no",
    )
    return {"pages": pages, "gemini": gemini, "social": social}


async def stage2_gemini_caption(prompt: str) -> Dict[str, Any]:
    """STAGE 2: draft the idea via the Gemini bridge (never hangs)."""
    from bridge.gemini_session import draft_caption

    logger.info("STAGE 2: requesting a fresh idea from Gemini ...")
    result = await draft_caption(prompt)
    caption = str(result.get("caption", "")).strip()
    logger.info(
        "STAGE 2: idea ready source=%s chars=%d",
        result.get("source"),
        len(caption),
    )
    return result


async def stage2_gemini_banner() -> str:
    """STAGE 2: generate the one image shared by every platform this cycle.

    Returns a usable banner path, or "" for TEXT-ONLY mode. It does not raise
    and does not return None: the caller decides what a missing banner means,
    and a Gemini outage must never remove platforms from the cycle.
    """
    from bridge.gemini_session import generate_cycle_banner

    logger.info("STAGE 2: requesting the shared cycle banner from Gemini ...")
    try:
        path = await generate_cycle_banner()
    except Exception as exc:
        logger.warning("STAGE 2: banner generation raised (%s) — degrading", exc)
        from bridge.gemini_session import fallback_banner_path

        path = fallback_banner_path()
    path = str(path or "").strip()
    if path:
        logger.info("STAGE 2: shared banner ready at %s", path)
    else:
        logger.warning(
            "STAGE 2: no banner available — running this cycle TEXT-ONLY. "
            "Publishing continues without artwork."
        )
    return path


def build_contract(caption: str, dry_run: bool, platform: str,
                   comment: str = "", banner_path: str = "") -> Any:
    """Translate one declarative flow into generic supervised actions."""
    from schema.contracts import ActionContract, AtomicStep
    from bridge.gemini_session import DEFAULT_COMMENT
    from core.semantic_finder import COMPOSER_SELECTOR

    text = fit_text(caption, platform)
    comment = str(comment or "").strip() or DEFAULT_COMMENT
    mission = flow_for(platform).get("flow", [])
    if not mission:
        raise ValueError(f"No declarative flow registered for {platform}")
    required = [
        "DRAFT_CONTENT", "ENSURE_COMPOSER", "TYPE_CAPTION",
        "PUBLISH_POST", "FIRST_COMMENT",
    ]
    if mission != required:
        raise ValueError(
            f"Flow for {platform} must exactly match the supported intent sequence"
        )

    steps = []
    for intent in mission:
        if intent == "DRAFT_CONTENT":
            continue
        if intent == "ENSURE_COMPOSER":
            action, payload, assertion = "ENSURE_COMPOSER", {"clear": True, "platform": platform}, "EXISTS"
        elif intent == "TYPE_CAPTION":
            action, payload, assertion = "TYPE", {"text": text, "human_delay_ms": 35}, "VALUE_CONTAINS"
        elif intent == "PUBLISH_POST":
            if dry_run:
                continue
            # Artwork is optional. With no banner the contract simply omits the
            # attach step and posts text only, rather than refusing to run.
            if banner_path:
                steps.append(AtomicStep(step_id=len(steps) + 1, action="ATTACH_BANNER", locators=[], payload={"platform": platform, "path": banner_path}, assertion="VERIFIED"))
            else:
                logger.info(
                    "[%s] TEXT-ONLY contract: no banner to attach", platform
                )
            action, payload, assertion = "POST", {"platform": platform}, "VERIFIED"
        elif intent == "FIRST_COMMENT":
            if dry_run:
                continue
            steps.extend([
                AtomicStep(step_id=len(steps) + 1, action="WAIT", locators=[], payload={"seconds": random.randint(8, 15)}, assertion=None),
                AtomicStep(step_id=len(steps) + 1, action="CAPTURE_POST_URL", locators=[], payload={"platform": platform, "text": text}, assertion="VERIFIED"),
            ])
            action, payload, assertion = "POST_COMMENT", {"platform": platform, "text": comment}, "VERIFIED"
        else:
            raise ValueError(f"Unsupported flow intent {intent!r} for {platform}")
        steps.append(AtomicStep(step_id=len(steps) + 1, action=action, locators=[{"type": "css", "value": COMPOSER_SELECTOR}] if action == "TYPE" else [], payload=payload, assertion=assertion))

    return ActionContract(
        contract_id=f"v09-{platform}-pipeline",
        target_platform=platform,
        steps=steps,
        max_retries=2,
    )


async def prepare_platform(engine: CDPEngine, platform: str) -> None:
    """Put the tab on its canonical compose surface and let it settle.

    Whichever page a tab was left on can be a heavy, fully-hydrated view whose
    main thread never goes idle, which starves `Runtime.evaluate`. Navigating to
    the canonical feed and waiting for readiness keeps each cycle predictable.
    """
    url = str(flow_for(platform).get("url", ""))
    try:
        url = await engine.get_page_url()
    except Exception:
        url = ""
    # Compare the DOMAIN, not the full URL. Facebook redirects www -> web, so
    # a prefix match re-navigated an already-correct tab on every visit, which
    # threw away the composer and made the freshly published post scroll away.
    hint = flow_url_hint(platform).lower()
    on_platform = hint in url.lower()
    # A previous run can strand the tab on Facebook's full-page composer route,
    # which renders no dialog and no editor, so every later trigger click is a
    # no-op and the composer lookups all fail. Go back to the feed.
    if on_platform and platform == "facebook" and "/post/create" in url.lower():
        logger.info("[facebook] recovering from stranded %s", url)
        on_platform = False
    if not on_platform:
        logger.info("[%s] navigating to %s", platform, url)
        if not await engine.navigate(url):
            logger.error(
                "[%s] navigation to %s never loaded — the tab is unusable",
                platform, url,
            )
            return False
    for _ in range(5):
        await asyncio.sleep(1.5)
        state = await engine.eval_js("document.readyState", timeout_sec=15.0)
        if state in ("interactive", "complete"):
            break
    # The social tab is the background tab (Tab 1 is Gemini). A hidden document
    # still accepts clicks but Facebook will not mount its composer until the
    # tab is actually visible, so bring it forward before any trigger click.
    try:
        await engine.session._send_cmd("Page.bringToFront", {})
    except Exception:
        pass
    # Pre-flight: clear any stray overlay (the notification tray in particular
    # stays open across a tab switch and can swallow the composer click).
    try:
        await engine.eval_js(
            "(() => { document.querySelectorAll('[role=\"dialog\"]')"
            ".forEach(d => d.remove()); return true; })()",
            timeout_sec=15.0,
        )
        await asyncio.sleep(0.5)
    except Exception:
        pass
    # Wait for real feed content. Right after `readyState` completes the body is
    # still empty, and a click dispatched into that window lands on nothing.
    loaded = False
    for _ in range(8):
        length = await engine.eval_js(
            "(document.body && document.body.innerText || '').length", timeout_sec=15.0
        )
        if isinstance(length, int) and length > 400:
            loaded = True
            break
        await asyncio.sleep(1.5)
    if not loaded:
        logger.error("[%s] page never rendered any content", platform)
        return False
    # Return to the top of the feed without reloading. A navigation here would
    # be a full refresh: it would discard the SPA state and, on a page where we
    # have just published, scroll our own post out of reach. Scrolling keeps the
    # session intact and puts the composer back in view.
    try:
        await engine.eval_js(
            "(() => { window.scrollTo(0, 0); "
            "const sc = document.scrollingElement; if (sc) sc.scrollTop = 0; return true; })()",
            timeout_sec=15.0,
        )
    except Exception:
        pass
    await asyncio.sleep(1.5)
    return True


async def visit_platform(platform: str, caption: str, dry_run: bool,
                         comment: str = "", banner_path: str = "",
                         social: Optional[Dict[str, Any]] = None
                         ) -> Dict[str, Any]:
    """Run the contract against the single reusable social tab.

    `social` is the Tab 2 target captured once per cycle. Matching by
    `url_contains` would break after the first platform, because the tab is
    then still showing the PREVIOUS site; attaching by target id keeps the
    two-tab rule intact and lets `prepare_platform` navigate it across sites.
    """
    from agent.bandit_supervisor import BanditSupervisor

    engine = CDPEngine()
    attached = False
    if social and social.get("ws_url"):
        attached = await engine.connect(target=social)
    if not attached:
        attached = await engine.connect(url_contains=flow_url_hint(platform))
    if not attached:
        logger.error("[%s] could not attach to the social tab", platform)
        return {"platform": platform, "passed": False, "reason": "no tab"}

    # Mid-cycle health gate. A heavy SPA can wedge the tab part-way through a
    # cycle; every later call would then burn its full timeout, so replace the
    # target now and carry on with the same platform.
    try:
        alive = await engine.eval_js("1+1", timeout_sec=10.0) == 2
    except Exception:
        alive = False
    if not alive:
        logger.warning(
            "[%s] social tab stopped responding mid-cycle, replacing it", platform
        )
        try:
            await engine.close()
        except Exception:
            pass
        social = await open_fresh_social_tab(platform, social)
        if not social:
            logger.error("[%s] could not open a replacement tab", platform)
            return {"platform": platform, "passed": False, "reason": "wedged tab"}
        engine = CDPEngine()
        if not await engine.connect(target=social):
            logger.error("[%s] could not attach to the replacement tab", platform)
            return {"platform": platform, "passed": False, "reason": "no tab"}

    try:
        ready = await prepare_platform(engine, platform)
        if not ready:
            # Navigation wedged the renderer. A fresh target is the only cure,
            # so rebuild the tab and retry this platform once before giving up.
            logger.warning(
                "[%s] page unusable, rebuilding the social tab and retrying once",
                platform,
            )
            try:
                await engine.close()
            except Exception:
                pass
            social = await open_fresh_social_tab(platform, social)
            if not social:
                return {"platform": platform, "passed": False,
                        "reason": "page never loaded", "social": social}
            engine = CDPEngine()
            if not await engine.connect(target=social):
                return {"platform": platform, "passed": False,
                        "reason": "no tab", "social": social}
            ready = await prepare_platform(engine, platform)
            if not ready:
                return {"platform": platform, "passed": False,
                        "reason": "page never loaded", "social": social}
        contract = build_contract(caption, dry_run, platform, comment, banner_path)
        logger.info(
            "[%s] STAGE 3: contract %s steps=%d dry_run=%s",
            platform,
            contract.contract_id,
            len(contract.steps),
            dry_run,
        )
        supervisor = BanditSupervisor(engine, contract)
        result = await supervisor.supervise()
        passed = bool(result["all_passed"])

        if passed and not dry_run:
            logger.info("[NEXUS Live] %s published successfully!", platform)
        elif passed:
            logger.info(
                "[NEXUS Safety] dry_run is TRUE. %s draft verified, not published.",
                platform,
            )
        else:
            logger.error(
                "[%s] FAILED reward=%.1f — recorded for the bandit to learn from",
                platform,
                result.get("total_reward", 0.0),
            )

        return {
            "platform": platform,
            "passed": passed,
            "reward": result.get("total_reward", 0.0),
            "social": social,
        }
    except Exception as exc:
        logger.exception("[%s] crashed: %s", platform, exc)
        return {"platform": platform, "passed": False, "reason": str(exc),
                "social": social}
    finally:
        try:
            from core.sentinel import SentinelWatchdog

            status = await SentinelWatchdog(engine).tick()
            if status.get("modal_detected"):
                logger.info("[%s] Sentinel intercepted a popup", platform)
        except Exception:
            pass
        try:
            await engine.close()
        except Exception:
            pass


def record_cycle(outcomes: List[Dict[str, Any]]) -> None:
    """Persist this cycle so progress and failures survive across runs."""
    try:
        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        history: List[Dict[str, Any]] = []
        if RESULTS_FILE.exists():
            try:
                history = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history.append({"ts": int(time.time()), "outcomes": outcomes})
        RESULTS_FILE.write_text(
            json.dumps(history[-100:], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not record cycle results: %s", exc)


def log_activity(entry: Dict[str, Any]) -> None:
    """Append one platform visit to data/activity_history.json."""
    try:
        ACTIVITY_FILE.parent.mkdir(parents=True, exist_ok=True)
        history: List[Dict[str, Any]] = []
        if ACTIVITY_FILE.exists():
            try:
                history = json.loads(ACTIVITY_FILE.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history.append(entry)
        ACTIVITY_FILE.write_text(
            json.dumps(history[-300:], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        logger.warning("Could not write activity history: %s", exc)


async def run_cycle(control: Dict[str, Any]) -> int:
    """One full pass: per platform, draft fresh content then post + first-comment."""
    from bridge.gemini_session import build_prompt

    # Chrome can be closed or restarted underneath us. Bailing out cleanly here
    # is far better than letting every CDP call retry a dead endpoint and bury
    # the log in identical connection errors.
    if not list_page_targets():
        logger.error("STAGE 0: no Chrome on the debugger port — skipping this cycle")
        return 1

    social = control.get("social_settings", {}) or {}
    dry_run = bool(social.get("dry_run", True))
    platforms = resolve_platforms(control)
    runtime = control.get("runtime", {}) or {}
    cooldown = float(runtime.get("post_cooldown_seconds", 20))
    short_cooldown = float(runtime.get("platform_cooldown_seconds", 8))
    logger.info(
        "=== CYCLE start platforms=%s dry_run=%s cooldown=%ss ===",
        platforms, dry_run, cooldown,
    )

    tabs = await enforce_two_tabs(platforms)
    if not tabs.get("gemini"):
        logger.error("STAGE 1: no Gemini tab and could not open one")
        return 1
    if not tabs.get("social"):
        logger.error("STAGE 1: no reusable social tab and could not open one")
        return 1

    # Artwork is optional. A Gemini outage, an HTTP 500 on the blob store, or a
    # missing default banner all resolve to "" here and the cycle proceeds
    # text-only. Aborting the whole cycle over an image would be a strictly
    # worse failure than posting without one.
    banner_path = await stage2_gemini_banner()
    banner_mode = "banner" if banner_path else "text-only"
    logger.info("STAGE 2: artwork mode = %s", banner_mode)

    # Output A (post body) and Output B (first-comment CTA) are drafted FRESH
    # for every platform below, per the blueprint: switch to Tab 1, get a new
    # idea, come back. A single shared caption would put identical copy on
    # Facebook, X and LinkedIn in one cycle.
    outcomes: List[Dict[str, Any]] = []
    result: Dict[str, Any] = {}
    caption = ""
    comment = ""
    # Advances every draft so each one asks Gemini for a different angle.
    variant = 0
    for index, name in enumerate(platforms):
        result = await stage2_gemini_caption(
            build_prompt(platform=name, variant=variant)
        )
        variant += 1
        caption = str(
            result.get("post") or result.get("caption") or ""
        ).strip()
        comment = str(result.get("comment", "")).strip()
        # Same copy twice in one cycle reads as spam and is worse than a skip.
        # A draft that failed and fell back to the saved post will collide with
        # the platform that just published it.
        if caption and any(
            caption == str(o.get("post") or "").strip() for o in outcomes
        ):
            logger.warning(
                "STAGE 2: %s draft duplicates an earlier post this cycle — "
                "skipping rather than repeating it", name,
            )
            outcomes.append({
                "platform": name, "passed": False, "reward": 0.0,
                "post": caption, "comment": comment,
                "source": result.get("source"),
                "reason": "duplicate of an earlier post in this cycle",
                "ts": int(time.time()),
            })
            continue
        if not caption:
            logger.error(
                "STAGE 2: no idea for %s (Gemini and fallback both empty)", name
            )
            outcome = {
                "platform": name, "passed": 0, "reward": 0.0,
                "post": "", "comment": "", "source": None,
                "steps": [], "ts": int(time.time()),
            }
            log_activity(outcome)
            outcomes.append(outcome)
            continue
        outcome = await visit_platform(name, caption, dry_run, comment, banner_path,
                                       social=tabs.get("social"))
        # Carry a replacement tab forward: a mid-cycle recovery opened a new
        # target, and the next platform must reuse that one rather than the
        # dead original.
        if outcome.get("social"):
            tabs["social"] = outcome["social"]
        outcome.pop("social", None)
        outcome["post"] = fit_text(caption, name)
        outcome["comment"] = comment
        outcome["source"] = result.get("source")
        outcome["artwork"] = banner_mode
        outcome["ts"] = int(time.time())
        log_activity(outcome)
        outcomes.append(outcome)
        if index < len(platforms) - 1:
            logger.info("cooldown %ss before the next platform", short_cooldown)
            await asyncio.sleep(short_cooldown)

    record_cycle(outcomes)
    passed = sum(1 for o in outcomes if o.get("passed"))
    logger.info(
        "=== CYCLE done passed=%d/%d source=%s ===",
        passed, len(outcomes), result.get("source"),
    )
    return 0 if passed else 1


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="main.py",
        description="NEXUS v09 autonomous multi-platform posting loop",
    )
    ap.add_argument("--control", default=str(BASE / "nexus_control.json"))
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    control = load_control(args.control)
    if not control:
        logger.error("Control config missing or unreadable: %s", args.control)
        return 1

    runtime = control.get("runtime", {}) or {}
    loop_flag = bool(runtime.get("loop", False))
    tick = float(runtime.get("tick_seconds", 60))

    try:
        if not loop_flag:
            return asyncio.run(run_cycle(control))

        logger.info("runtime.loop is true — continuous worker, tick=%ss", tick)
        while True:
            try:
                code = asyncio.run(run_cycle(control))
            except Exception as exc:
                logger.error("Cycle crashed, continuing: %s", exc)
                code = 1
            if code != 0:
                logger.warning("Cycle finished with failures; retrying after %ss", tick)
            time.sleep(tick)
    except KeyboardInterrupt:
        logger.info("Interrupted — stopping the loop")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
