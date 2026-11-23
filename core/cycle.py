"""BrowserClaw v09 — autonomous multi-platform posting loop.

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
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.platform_specs import fit_text
from agent.task_manager import TaskManager
from core.browser import (
    CDPEngine,
    close_tab,
    find_page_target,
    list_page_targets,
    open_tab,
)
from core import diagnostics
from core.circuit_breaker import CircuitBreaker, CircuitOpen
from core.job_state import JobStore, default_state_path as job_state_path
from core.mission_state import MissionState
from core.policy import (
    DEFAULT_APPROVALS_PATH,
    DEFAULT_KILL_SWITCH_PATH,
    KillSwitch,
    PolicyViolation,
    REASON_DRY_RUN,
    policy_from_control,
    summarise,
)

logger = logging.getLogger("BrowserClaw.main")

BASE = Path(__file__).resolve().parents[1]
# The one control file the default path reads. Named here because an operator
# being told "policy denied this" needs to be told exactly which file to edit.
CONTROL_FILE = BASE / "browserclaw_control.json"
RESULTS_FILE = BASE / "results" / "v09_cycle_results.json"
# Shared task ledger. Matches core/control_loader.py's "task_state_file", so the
# v09 cycle and the role-driven runtime read and write one set of task records.
TASKS_FILE = BASE / "results" / "tasks.json"
# Step flags and artifacts for the shared cycle. Distinct from the task ledger
# above: that records which platform tasks are done, this records which STEPS of
# the current cycle already produced output, so a step is never re-run just
# because the cycle restarted.
STATE_FILE = BASE / "results" / "mission_state.json"
# Job-level durable state machine (PENDING->RUNNING->VERIFYING->COMPLETED plus
# RETRY_WAIT/FAILED/UNKNOWN/PAUSED). Distinct from the step flags above: those
# are booleans for one mission, this is the ordered lifecycle of each job with
# crash recovery and UNKNOWN reconciliation for non-idempotent actions.
JOB_STATE_FILE = job_state_path(BASE)
# Where the breaker persists strikes, so a restart cannot launder a condition
# that has already failed three times.
BREAKER_FILE = BASE / "results" / "circuit_breaker.json"
ACTIVITY_FILE = BASE / "data" / "activity_history.json"
# The operator's emergency stop. Deliberately NOT under results/: nothing in this
# repo cleans that directory, so a stop signal stored there could be swept away by
# housekeeping at exactly the moment it is needed. Deleting this one file is the
# only thing that re-enables consequential actions.
KILL_SWITCH_FILE = DEFAULT_KILL_SWITCH_PATH
# A human's approval for one specific step, recorded out of band so it survives a
# config rewrite, a checkpoint restore, or a git checkout.
APPROVALS_FILE = DEFAULT_APPROVALS_PATH
STRATEGY_FILE = BASE / "config" / "strategy.json"
FLOW_FILE = BASE / "config" / "flows.json"
BANNER_FILE = BASE / "data" / "current_cycle_banner.png"
GEMINI_URL_HINT = "gemini.google.com"
# The 2-tab memory rule: one permanent Gemini tab plus one reused social tab.
MAX_TABS = 2


def load_control(path: str) -> Dict[str, Any]:
    """Read browserclaw_control.json with a safe default shape.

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
    """Load the declarative platform mission registry.

    A hand-written selector anywhere in the registry is a startup error, not a
    warning. The whole point of the state-driven architecture is that the user
    never opens DevTools, so a flow containing `div[role='textbox']` is either a
    leftover from the old format or a misunderstanding that would reintroduce
    exactly the brittleness this design removed.
    """
    from core.intents import assert_selector_free

    try:
        data = json.loads(FLOW_FILE.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        logger.error("Could not read flow registry %s: %s", FLOW_FILE, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    try:
        assert_selector_free(data)
    except Exception as exc:
        logger.error("%s", exc)
        return {}
    return {
        name: spec for name, spec in data.items()
        if not str(name).startswith("_") and isinstance(spec, dict)
    }


def platform_flows() -> Dict[str, Dict[str, Any]]:
    """Registry entries that are publish targets, excluding phase blocks.

    `daily_prep` generates the shared banner once per cycle and carries no URL.
    Resolving it as a platform handed an empty host to the tab manager, which
    then tried to open a tab for a page that does not exist — so the cycle died
    before publishing anything at all.
    """
    from core.intents import is_phase

    return {
        name: spec for name, spec in load_flows().items()
        if not is_phase(name, spec)
    }


def flow_for(platform: str) -> Dict[str, Any]:
    return load_flows().get(str(platform).lower(), {})


def flow_url_hint(platform: str) -> str:
    from urllib.parse import urlparse

    return urlparse(str(flow_for(platform).get("url", ""))).netloc.replace("www.", "")


def resolve_platforms(control: Dict[str, Any]) -> List[str]:
    """Resolve targets from flows.json, optionally narrowing them safely."""
    platforms = platform_flows()
    flow_names = list(platforms)
    configured = (control.get("social_settings", {}) or {}).get("platforms")
    if isinstance(configured, list) and configured:
        allowed = {str(p).lower() for p in configured}
        return [name for name in flow_names if name in allowed]
    return flow_names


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
        await asyncio.to_thread(close_tab, dead_target["id"])
    url = flow_for(platform).get("url", "")
    logger.info("STAGE 1: opening a fresh social tab on %s", url)
    opened = await asyncio.to_thread(open_tab, url)
    if not opened:
        return None
    hint = flow_url_hint(platform)
    for _ in range(12):
        await asyncio.sleep(2.0)
        target = await asyncio.to_thread(find_page_target, hint)
        if target and await tab_is_alive(target):
            return target
    # The tab exists but its URL never matched the hint within the window.
    # Trust the id we were handed only if it is actually responsive.
    if opened.get("ws_url") and await tab_is_alive(opened):
        return opened
    return None


async def enforce_two_tabs(platforms: List[str]) -> Dict[str, Any]:
    """STAGE 1: keep exactly two tabs — Gemini plus one reusable social tab.

    On a 4GB machine every extra tab is real RAM, so the carousel never opens a
    third tab: platform switching happens with Page.navigate inside Tab 2. Any
    surplus tab is closed here rather than accumulating over cycles.
    """
    pages = await asyncio.to_thread(list_page_targets)
    gemini = await asyncio.to_thread(find_page_target, GEMINI_URL_HINT)
    # Ids of tabs this function opened or confirmed, so the 2-tab cleaner
    # never closes a tab we just opened while its URL has not settled yet
    # (a Google sign-in redirect, a slow load, or a discovery timeout).
    keep_ids: set = {gemini.get("id")} if gemini and gemini.get("id") else set()
    social_hint = flow_url_hint(platforms[0]) if platforms else None
    social = None
    for name in platforms:
        social = await asyncio.to_thread(find_page_target, flow_url_hint(name))
        if social:
            keep_ids.add(social.get("id"))
            social_hint = flow_url_hint(name)
            break

    if not gemini:
        logger.info("STAGE 1: opening the Gemini tab")
        opened = await asyncio.to_thread(open_tab, "https://gemini.google.com/app")
        if opened and opened.get("id"):
            keep_ids.add(opened["id"])
        for _ in range(8):
            await asyncio.sleep(2.0)
            gemini = await asyncio.to_thread(find_page_target, GEMINI_URL_HINT)
            if gemini:
                break
        if not gemini and opened:
            logger.warning(
                "STAGE 1: Gemini tab not on gemini.google.com yet; "
                "tracking it by id so the cleaner keeps it"
            )
            gemini = opened

    if not social and platforms:
        logger.info("STAGE 1: opening the reusable social tab")
        opened = await asyncio.to_thread(
            open_tab, flow_for(platforms[0]).get("url", ""))
        if opened and opened.get("id"):
            keep_ids.add(opened["id"])
        for _ in range(8):
            await asyncio.sleep(2.0)
            for name in platforms:
                social = await asyncio.to_thread(
                    find_page_target, flow_url_hint(name))
                if social:
                    break
            if social:
                break
        if not social and opened:
            social = opened
    elif social and not await tab_is_alive(social):
        # Never reuse a wedged tab: every later CDP call would just burn its
        # full timeout and the whole cycle would crawl.
        logger.warning(
            "STAGE 1: social tab is unresponsive, replacing it with a fresh one"
        )
        social = await open_fresh_social_tab(platforms[0], social) if platforms else None
        if social and social.get("id"):
            keep_ids.add(social["id"])

    for t in (gemini, social):
        if t and t.get("id"):
            keep_ids.add(t["id"])
    pages = await asyncio.to_thread(list_page_targets)
    if len(pages) > MAX_TABS:
        surplus = [t for t in pages if t.get("id") not in keep_ids]
        logger.warning(
            "STAGE 1: %d tabs open, closing %d to honour the 2-tab rule",
            len(pages), len(surplus),
        )
        for t in surplus:
            await asyncio.to_thread(close_tab, t.get("id", ""))
        pages = await asyncio.to_thread(list_page_targets)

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


def daily_prep_output() -> str:
    """Where the `daily_prep` phase says the shared banner should land.

    The registry already declares this (`CAPTURE_MEDIA.save_as`), and the
    platform flows reference the same path. Reading it from here instead of
    hardcoding it keeps the config truthful: whatever the registry names is the
    file the banner phase writes and the platforms attach.
    """
    from core.intents import mission_of

    spec = load_flows().get("daily_prep")
    if not isinstance(spec, dict):
        return ""
    try:
        intents = mission_of(spec)
    except Exception as exc:
        logger.warning("Could not read daily_prep steps: %s", exc)
        return ""
    for intent in intents:
        if intent.name == "CAPTURE_BANNER":
            target = str(intent.params.get("save_as") or "").strip()
            if target:
                return str((BASE / target) if not Path(target).is_absolute()
                            else Path(target))
    return ""


async def stage2_gemini_banner(state=None) -> str:
    """STAGE 2: generate the one image shared by every platform this cycle.

    Returns a usable banner path, or "" for TEXT-ONLY mode. It does not raise
    and does not return None: the caller decides what a missing banner means,
    and a Gemini outage must never remove platforms from the cycle.
    """
    from bridge.gemini_session import (
        BANNER_RENDER_CEILING_SEC,
        generate_cycle_banner,
    )

    logger.info("STAGE 2: requesting the shared cycle banner from Gemini "
                "(hard cap %ss, optional) ...", BANNER_RENDER_CEILING_SEC)

    # Resume instead of regenerating. This is the state-amnesia guard: a cycle
    # that restarts after a partial failure must not paste a second image prompt
    # over a banner it already has. `recoverable_image_path` re-checks the file,
    # so a flag can only skip generation while the artifact is genuinely there.
    if state is not None:
        existing = state.recoverable_image_path()
        if existing:
            logger.info(
                "STAGE 2: reusing the banner this mission already produced "
                "(%s) - not prompting Gemini again", existing,
            )
            _record_image_artifact(state, existing, source="resumed")
            return existing

    try:
        # Artwork is optional, so this call is wrapped twice over: it can raise,
        # and it can return nothing. Neither outcome is allowed to remove a
        # platform from the cycle.
        path = await generate_cycle_banner()
    except Exception as exc:
        # Deliberately NOT falling back to a stock image here. Substituting a
        # saved default on every failed render would post the identical picture
        # again on every cycle, which is the repeated-content problem this loop
        # is supposed to avoid. No image is strictly better than the wrong image.
        logger.warning("STAGE 2: banner generation raised (%s) — degrading", exc)
        path = ""
    path = str(path or "").strip()
    # Land the bytes at the path the registry promised the platforms, so the
    # flows' `file:` reference resolves on the very next step.
    declared = daily_prep_output()
    if path and declared:
        try:
            Path(declared).parent.mkdir(parents=True, exist_ok=True)
            Path(declared).write_bytes(Path(path).read_bytes())
            logger.info("STAGE 2: banner stored at declared path %s", declared)
            path = declared
        except Exception as exc:
            logger.warning("STAGE 2: could not write %s (%s) — using %s",
                           declared, exc, path)
    if not Path(path).is_file():
        if path:
            logger.warning("STAGE 2: banner path %s is not a real file", path)
        path = ""
    if path:
        logger.info("STAGE 2: shared banner ready at %s", path)
        if state is not None:
            _record_image_artifact(state, path, source="generated")
    else:
        # The single log line for every non-fatal artwork outcome. Mission
        # continuity matters more than a picture, so the drafted caption ships.
        logger.warning(
            "[WARN] Banner skipped or timed out. "
            "Falling back to text-only mission."
        )
    return path


def build_contract(caption: str, dry_run: bool, platform: str,
                   comment: str = "", banner_path: str = "") -> Any:
    """Compile a user's high-level flow into verifiable engine steps.

    The flow states what should happen; this decides which engine action proves
    it. Nothing here inspects the DOM or invents a selector, and a flow of any
    valid length now compiles — the old version demanded one exact five-intent
    sequence and refused everything else, which made the "declarative" registry
    declarative in name only.
    """
    from schema.contracts import ActionContract, AtomicStep
    from bridge.gemini_session import DEFAULT_COMMENT
    from core.intents import (
        describe,
        mission_of,
        require_post_monted,
        split_mission,
    )

    text = fit_text(caption, platform)
    comment = str(comment or "").strip() or DEFAULT_COMMENT
    spec = flow_for(platform)
    if not spec:
        raise ValueError(f"No declarative flow registered for {platform}")

    intents = mission_of(spec)
    require_post_monted(intents)
    _artwork, platform_intents = split_mission(intents)
    logger.info("[%s] flow: %s", platform, describe(platform_intents))

    steps: List[Any] = []

    def add(action: str, payload: Dict[str, Any], assertion: Optional[str],
            timeout_sec: float = 5.0, condition: Optional[str] = None) -> None:
        steps.append(AtomicStep(
            step_id=len(steps) + 1,
            action=action,
            condition=condition,
            locators=[],
            payload=payload,
            assertion=assertion,
            timeout_sec=timeout_sec,
        ))

    for intent in platform_intents:
        if intent.is_wait:
            # The step IS the proof: a WAIT_UNTIL has no side effect to assert
            # separately, because it only returns once the state is observed true.
            add("WAIT_UNTIL",
                payload={"args": _wait_args(intent, text)},
                assertion="VERIFIED",
                timeout_sec=float(intent.timeout_sec or 30.0),
                condition=intent.condition)

        elif intent.name == "OPEN_COMPOSER":
            add("ENSURE_COMPOSER", {"clear": True, "platform": platform}, "EXISTS")

        elif intent.name == "TYPE_CAPTION":
            add("TYPE", {"text": text, "human_delay_ms": 35}, "VALUE_CONTAINS")

        elif intent.name == "ATTACH_MEDIA":
            if dry_run:
                continue
            # The flow may name its own file (`file: data/today_banner.png`).
            # That takes precedence over the cycle banner, so one registry can
            # point different platforms at different artwork without a code
            # change. Falls back to the banner the cycle actually generated.
            #
            # The existence check is not belt-and-braces: a flow can name a file
            # that no phase in the cycle ever produces, and handing that path to
            # CDP would fail deep inside the file-input call with an error that
            # says nothing about a mistyped filename. Verifying here turns that
            # into one honest log line and a working text-only post.
            chosen, source = _resolve_attach_path(intent, banner_path, platform)
            if chosen:
                add("ATTACH_BANNER",
                    {"platform": platform, "path": chosen}, "VERIFIED")
                if source == "flow":
                    logger.info("[%s] attaching flow-declared artwork %s",
                                platform, chosen)
            else:
                # Artwork is optional. With no banner the contract simply omits
                # the attach step and posts text only, rather than refusing to run.
                logger.info("[%s] TEXT-ONLY contract: no banner to attach", platform)

        elif intent.name == "SUBMIT_POST":
            if dry_run:
                continue
            add("POST", {"platform": platform}, "VERIFIED")

        elif intent.name == "POST_FIRST_COMMENT":
            if dry_run:
                continue
            add("CAPTURE_POST_URL", {"platform": platform, "text": text}, "VERIFIED")
            add("POST_COMMENT", {"platform": platform, "text": comment}, "VERIFIED")

        else:
            # split_mission only lets platform-phase intents through, and the
            # remaining artwork intents are executed on the Gemini tab.
            logger.debug("[%s] artwork intent %s handled outside the contract",
                         platform, intent.name)

    return ActionContract(
        contract_id=f"v09-{platform}-pipeline",
        target_platform=platform,
        steps=steps,
        max_retries=2,
    )


def _resolve_attach_path(intent: Any, banner_path: str, platform: str = "") -> tuple:
    """Pick the artwork to attach: the flow's own file, else the cycle banner.

    Returns (path, source) where source is "flow" or "cycle", or ("", "") when
    neither exists — in which case the caller omits the step and posts text.
    """
    declared = str(intent.param("file", "") or "").strip()
    if declared:
        candidate = Path(declared)
        if not candidate.is_absolute():
            candidate = BASE / declared
        if candidate.is_file():
            return str(candidate), "flow"
        cycle = str(banner_path or "").strip()
        # Only worth complaining when there IS something to substitute. In a
        # text-only cycle the caller already knows there is no artwork, and
        # repeating the missing-file warning per platform is pure noise.
        if cycle and Path(cycle).is_file():
            logger.warning(
                "[%s] flow declares artwork %s but that file does not exist; "
                "using the cycle banner instead. Either create it, or point the "
                "flow at the file the banner phase actually writes.",
                platform or "?", declared,
            )
    cycle = str(banner_path or "").strip()
    if cycle and Path(cycle).is_file():
        return cycle, "cycle"
    return "", ""


def _wait_args(intent: Any, text: str) -> Dict[str, Any]:
    """Build the probe arguments a condition needs."""
    from core.conditions import canonical_condition_name

    if canonical_condition_name(intent.condition) == "POST_MOUNTED":
        return {"text": text}
    return {}


async def prepare_platform(engine: CDPEngine, platform: str) -> None:
    """Put the tab on its canonical compose surface and let it settle.

    Whichever page a tab was left on can be a heavy, fully-hydrated view whose
    main thread never goes idle, which starves `Runtime.evaluate`. Navigating to
    the canonical feed and waiting for readiness keeps each cycle predictable.
    """
    target_url = str(flow_for(platform).get("url", ""))
    try:
        current_url = await engine.get_page_url()
    except Exception:
        current_url = ""
    # Compare the DOMAIN, not the full URL. Facebook redirects www -> web, so
    # a prefix match re-navigated an already-correct tab on every visit, which
    # threw away the composer and made the freshly published post scroll away.
    hint = flow_url_hint(platform).lower()
    on_platform = hint in current_url.lower()
    # A previous run can strand the tab on Facebook's full-page composer route,
    # which renders no dialog and no editor, so every later trigger click is a
    # no-op and the composer lookups all fail. Go back to the feed.
    if on_platform and platform == "facebook" and "/post/create" in current_url.lower():
        logger.info("[facebook] recovering from stranded %s", current_url)
        on_platform = False
    if not on_platform:
        # Navigate to the FLOW's url, never to whatever the tab happens to be
        # showing. Overwriting the target with the current page url turns this
        # into a no-op: every platform then ran its contract against whatever
        # the previous platform had left behind, which is how a "linkedin" step
        # ended up clicking around on facebook.com.
        logger.info("[%s] navigating to %s (was %s)", platform, target_url, current_url)
        if not await engine.navigate(target_url):
            logger.error(
                "[%s] navigation to %s never loaded — the tab is unusable",
                platform, target_url,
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
    #
    # Dialogs are NOT removed unconditionally: Facebook's composer wrapper is
    # itself a div[role="dialog"], so a blanket purge deletes the very editor we
    # are about to type into. This mirrors the guard core/sentinel.py applies
    # before dismissing a dialog, so both paths agree on what is a real modal.
    try:
        await engine.eval_js(
            "(() => { "
            "const editor = \"div[role='textbox'][contenteditable='true'], "
            "div[contenteditable='true']\"; "
            "document.querySelectorAll('[role=\"dialog\"]').forEach(d => { "
            "  if (d.querySelector(editor)) return; "
            "  d.remove(); }); return true; })()",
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
                         social: Optional[Dict[str, Any]] = None,
                         policy: Any = None
                         ) -> Dict[str, Any]:
    """Run the contract against the single reusable social tab.

    `social` is the Tab 2 target captured once per cycle. Matching by
    `url_contains` would break after the first platform, because the tab is
    then still showing the PREVIOUS site; attaching by target id keeps the
    two-tab rule intact and lets `prepare_platform` navigate it across sites.

    `policy` is the resolved action policy for the run. It is threaded in rather
    than constructed here so that one policy object, and therefore one audit
    trail and one spending allowance, covers every platform in a cycle instead of
    being rebuilt per platform.
    """
    from agent.bandit_supervisor import BanditSupervisor
    from core.policy import PolicyViolation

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
        supervisor = BanditSupervisor(engine, contract, policy=policy)
        result = await supervisor.supervise()
        passed = bool(result["all_passed"])

        if result.get("paused"):
            # A paused contract is neither a success nor a page failure. It is a
            # person being asked to look at something, so it is reported in those
            # terms and carries the reason through to the ledger. Swallowing this
            # into a generic "not verified" is what made an approval requirement
            # indistinguishable from a broken selector.
            logger.error(
                "[%s] PAUSED_FOR_HUMAN at step %s (%s): %s",
                platform,
                result.get("halt_step"),
                result.get("halt_action"),
                result.get("halt_detail") or result.get("halt_reason"),
            )
            return {
                "platform": platform,
                "passed": False,
                "paused": True,
                "reason": "paused_for_human",
                "detail": (f"{result.get('halt_reason')}: "
                           f"{result.get('halt_detail')}"),
                "reward": result.get("total_reward", 0.0),
                "policy_audit": result.get("policy_audit", []),
                "social": social,
            }

        if passed and not dry_run:
            logger.info("[BrowserClaw Live] %s published successfully!", platform)
        elif passed:
            logger.info(
                "[BrowserClaw Safety] dry_run is TRUE. %s draft verified, not published.",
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
            "paused": False,
            "reason": "" if passed else "not verified",
            "reward": result.get("total_reward", 0.0),
            "policy_audit": result.get("policy_audit", []),
            "social": social,
        }
    except PolicyViolation:
        # Re-raised rather than reported as a platform failure. A policy denial
        # is not this platform's problem to retry: it applies to every platform
        # in the run, so letting the cycle continue would fail all of them
        # identically, spend strikes on the circuit breaker, and bury the actual
        # cause under N copies of the same message.
        raise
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


def last_cycle_reason() -> str:
    """The most specific reason the newest recorded cycle produced.

    The halt banner quotes this instead of "not verified" because an operator
    reading a stopped worker needs the actual cause, and the newest cycle
    record is the only place that cause was ever written down.
    """
    try:
        if not RESULTS_FILE.exists():
            return "not verified"
        history = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        if not history:
            return "not verified"
        outcomes = history[-1].get("outcomes") or []
        reasons = [
            str(o.get("reason") or "").strip()
            for o in outcomes if o.get("reason")
        ]
        if not reasons:
            return "not verified"
        return "; ".join(reasons[:3])
    except (OSError, ValueError, IndexError):
        return "not verified"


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


def _record_image_artifact(state, path: str, source: str = "") -> bool:
    """Persist the banner artifact on the mission state, best effort.

    Never raises: losing the tracker is bad, but aborting a cycle that already
    has usable artwork over a bookkeeping write would be worse.
    """
    try:
        recorded = state.mark_image_ready(path, source=source)
        if recorded:
            logger.info(
                "STAGE 2: image artifact recorded (%s, %s bytes)",
                state.get_artifact("image_source", source),
                state.get_artifact("image_bytes", 0),
            )
        return recorded
    except Exception as exc:
        diagnostics.log_failure(
            logger, "Could not record the image artifact on mission state",
            exc, context="mission_state",
        )
        return False


def role_for_control(control: Dict[str, Any]) -> str:
    """Return the workflow role key that governs this run.

    This is a *workflow* role, not a persona label. An explicit `policy.role`
    wins because that is the field a policy decision is made about. When it is
    absent we fall back to the registry's default workflow role, NOT to the
    persona's descriptive string: a persona title like "Growth & Automation
    Lead" would resolve to the strategy role and quietly forbid the very
    publishing this loop exists to do. The persona string stays an audit label
    only; it carries no authority over what the run may act on.
    """
    explicit = ((control.get("policy") or {}).get("role") or "").strip()
    if explicit:
        return explicit
    try:
        from core.workflow_registry import WorkflowRegistry

        return WorkflowRegistry().default_role
    except Exception:
        return "social_media_manager"


# Role-level action names (registry vocabulary) translated to executor action
# names (policy vocabulary) where they name the same real-world effect. A role
# that forbids "PUBLISH" must block the executor's "POST"; the two spellings
# otherwise never meet and the blocklist silently does nothing.
_ROLE_ACTION_SYNONYMS = {
    "PUBLISH": "POST",
    "SCHEDULE": "POST",
}


def _role_forbidden_actions(registry, role_key: str) -> frozenset:
    """The executor actions this role is barred from, translated to policy names.

    Only registry names that map to a real executor action matter here; names
    like CONTACT_LEAD or COLLECT belong to other workflows and never appear in
    a publish contract, so they pass through harmlessly.
    """
    wf = registry.workflow_for(role_key)
    if wf is None:
        return frozenset()
    names = set()
    for action in wf.forbidden_actions:
        upper = action.strip().upper()
        names.add(_ROLE_ACTION_SYNONYMS.get(upper, upper))
    return frozenset(names)


def load_role_identity() -> tuple:
    """Read the agent's role and objective from the strategy/persona configs.

    The role is not decoration: it is stamped onto every task record so a run
    can be audited afterwards ("which role published this?").

    Precedence is persona > strategy > built-in default. `persona.json` is the
    human-editable, per-operator file and it wins for BOTH fields. Previously
    persona overrode the role but could never set the objective: the line read
    `objective or persona_objective`, and since strategy.json always supplies an
    objective that branch was unreachable, so a persona objective was silently
    discarded.
    """
    role = "Growth & Automation Lead for BrowserClaw Automation"
    objective = ""

    strategy_path = BASE / "config" / "strategy.json"
    if strategy_path.is_file():
        try:
            data = json.loads(strategy_path.read_text(encoding="utf-8-sig"))
            directives = data.get("agent_directives", {}) or {}
            role = str(directives.get("role") or role).strip() or role
            objective = str(directives.get("objective") or objective).strip()
        except Exception as exc:
            logger.warning("Could not read strategy.json: %s", exc)

    persona_path = BASE / "config" / "persona.json"
    if persona_path.is_file():
        try:
            data = json.loads(persona_path.read_text(encoding="utf-8-sig"))
            persona = data.get("persona", data) or {}
            role = str(persona.get("role") or role).strip() or role
            persona_objective = str(persona.get("objective") or "").strip()
            if persona_objective:
                objective = persona_objective
        except Exception as exc:
            logger.warning("Could not read persona.json: %s", exc)

    return role, objective


def plan_platform_tasks(platforms: List[str], role: str, objective: str,
                        mission_id: str) -> List[Dict[str, Any]]:
    """Bind each platform in flows.json to one persisted, trackable task.

    The id is derived from the platform, not a random uuid, so a task keeps its
    identity across cycles and can be found again by name.
    """
    tasks = []
    for priority, name in enumerate(platforms):
        tasks.append({
            "id": f"publish-{name}",
            "mission_id": mission_id,
            "title": f"Publish to {name}",
            "description": (
                f"Open the {name} composer over CDP, type the drafted caption, "
                f"publish, then land the first comment."
            ),
            "objective": objective,
            "priority": 100 - priority,
            "status": "READY",
            "max_retries": 1,
        })
    return tasks


def recover_interrupted_jobs() -> Dict[str, Any]:
    """Supervisor startup: reconcile any job a crash left mid-flight.

    A job that was RUNNING or VERIFYING when the process died is parked into
    RETRY_WAIT, or UNKNOWN when its in-flight step could have caused an
    irreversible external effect (so it is never blindly re-run). Called once
    before the first cycle. Never raises -- a recovery problem must not stop
    the worker from starting.
    """
    try:
        store = JobStore(JOB_STATE_FILE, owner_token="main-supervisor")
        recovered = store.recover_interrupted()
        store.prune(keep=50)
        total = len(recovered.get("unknown", [])) + len(
            recovered.get("retry_wait", []))
        if total:
            logger.warning(
                "Recovered %d interrupted job(s) on startup: %d UNKNOWN "
                "(reconcile before retry), %d RETRY_WAIT",
                total, len(recovered.get("unknown", [])),
                len(recovered.get("retry_wait", [])),
            )
        return recovered
    except Exception as exc:
        logger.warning("Startup job recovery skipped: %s", exc)
        return {}


async def run_cycle(control: Dict[str, Any]) -> int:
    """One full pass: per platform, draft fresh content then post + first-comment.

    Bounded on purpose. Every individual CDP call has its own timeout, but a sum
    of unbounded calls is still an unbounded cycle, and `runtime.loop` would
    then re-enter it forever. The watchdog below is the last line of defence
    against a hang that no single timeout covers.
    """
    runtime = (control.get("runtime", {}) or {})
    budget = float(runtime.get("cycle_timeout_seconds", 600))
    mission_id = resolve_mission_id(runtime)

    # Durable job record for this cycle, so a crash mid-cycle is recoverable
    # on the next start instead of silently re-running a publish.
    job = None
    try:
        store = JobStore(JOB_STATE_FILE, owner_token="main-supervisor")
        job = store.create(
            "cycle",
            job_id=f"cycle-{mission_id}-{int(time.time())}",
            step="cycle",
            next_action="run cycle",
        )
        store.mark_running(job.id, step="cycle", next_action="execute cycle")
    except Exception as exc:
        logger.warning("Could not record cycle job (continuing): %s", exc)
        store = None

    try:
        code = await asyncio.wait_for(
            _run_cycle(control,
                       state=MissionState(STATE_FILE, mission_id),
                       breaker=CircuitBreaker(BREAKER_FILE)),
            timeout=budget,
        )
    except asyncio.TimeoutError:
        logger.error(
            "STAGE 9: cycle exceeded its %ss budget — aborting this pass so the "
            "worker can report and continue", budget,
        )
        _close_cycle_job(store, job, 1, "cycle exceeded its time budget")
        return 1
    except CircuitOpen as exc:
        # The run is over by decision, not by accident. Returned as a distinct
        # code so the loop below can tell "this failed, try later" from "stop".
        logger.error("Circuit breaker refused to start a cycle: %s", exc)
        _close_cycle_job(store, job, 2, f"circuit open: {exc}")
        return 2
    except PolicyViolation as exc:
        # Policy, not breakage. Returning 2 stops the worker instead of letting
        # it burn a strike every tick against a condition no amount of retrying
        # can clear.
        logger.error("POLICY HALT: %s", exc)
        logger.error(
            "No further action will be taken. To publish deliberately, set "
            "policy.allow_live_actions and policy.allow_publish to true in "
            "%s, then approve the step with:\n"
            "    python main.py --approve POST --step <id> --target <platform> "
            "--content-hash <hash> --approver <name>",
            CONTROL_FILE,
        )
        _close_cycle_job(store, job, 2, f"policy halt: {exc}")
        return 2

    _close_cycle_job(store, job, code, "" if code == 0 else "cycle reported failure")
    return code


def _close_cycle_job(store: Optional[JobStore], job: Any, code: int,
                     error: str) -> None:
    """Move the cycle job to a terminal-ish state matching the cycle's outcome.

    code 0 -> COMPLETED. A publish that ran but could not be verified lands in
    UNKNOWN rather than COMPLETED, so the next start reconciles instead of
    assuming success. Anything else -> RETRY_WAIT if attempts remain, else
    FAILED. Never raises: bookkeeping must not mask the cycle's real result.
    """
    if store is None or job is None:
        return
    try:
        current = store.get(job.id)
        if current is None or current.status in ("COMPLETED", "FAILED", "CANCELLED"):
            return
        if code == 0:
            if current.status == "VERIFYING":
                store.mark_unknown(job.id,
                                   reason="cycle ended during verification",
                                   next_action="reconcile outcome next start")
            else:
                store.mark_completed(job.id)
        else:
            if store.can_retry(job.id):
                store.mark_retry_wait(job.id, error=error or "cycle failed")
            else:
                store.mark_failed(job.id, error=error or "cycle failed")
    except Exception as exc:
        logger.debug("Could not close cycle job %s: %s",
                     getattr(job, "id", "?"), exc)


async def _run_cycle(control: Dict[str, Any], state=None, breaker=None) -> int:
    from bridge.gemini_session import build_prompt

    runtime = control.get("runtime", {}) or {}
    mission_id = resolve_mission_id(runtime)

    # A breaker latched from a previous process is respected before anything
    # touches a browser. Without this a restart would present a clean slate and
    # the loop would resume the exact behaviour that was already stopped.
    if breaker is None:
        breaker = CircuitBreaker(BREAKER_FILE)
    breaker.guard("cycle")

    state = state if state is not None else MissionState(STATE_FILE, mission_id)

    # Chrome can be closed or restarted underneath us. Bailing out cleanly here
    # is far better than letting every CDP call retry a dead endpoint and bury
    # the log in identical connection errors.
    if not list_page_targets():
        logger.error("STAGE 0: no Chrome on the debugger port — skipping this cycle")
        return 1

    social = control.get("social_settings", {}) or {}
    dry_run = bool(social.get("dry_run", True))
    platforms = resolve_platforms(control)

    # Resolved once per cycle, before a single browser call, so that a config
    # error stops the run at the cheapest possible moment instead of after two
    # tabs are open and a caption has been drafted. One object per cycle also
    # means one audit trail and one spending allowance for every platform,
    # rather than a fresh budget each time a platform is visited.
    try:
        policy = policy_from_control(
            control,
            kill_switch_path=KILL_SWITCH_FILE,
            approvals_path=APPROVALS_FILE,
        )
    except ValueError as exc:
        logger.error("STAGE 0: %s", exc)
        return 1
    # Resolve the workflow role before any browser work, and refuse to act for a
    # role the registry does not know. This is the "unknown or ambiguous roles
    # must not execute browser actions automatically" rule, enforced at the
    # point where it matters. A resolved role also contributes its blocklist to
    # the policy, which is what keeps a strategy role from publishing even with
    # every global switch open.
    try:
        from core.workflow_registry import WorkflowRegistry, RegistryError

        registry = WorkflowRegistry()
    except RegistryError as exc:
        logger.error("STAGE 0: workflow registry unavailable: %s", exc)
        logger.error("No browser action will be taken until config/workflows.json "
                     "loads. Fix the file, then restart.")
        return 2

    requested_role = role_for_control(control)
    resolution = registry.resolve(requested_role)
    if not resolution.may_act:
        logger.error(
            "STAGE 0: role %r is %s (%s). No browser action will be taken. "
            "Register it in config/workflows.json or set policy.role to a known "
            "role.",
            requested_role, resolution.status, resolution.detail,
        )
        if resolution.status == "AMBIGUOUS" and resolution.candidates:
            logger.error("  candidates: %s", ", ".join(resolution.candidates))
        return 2

    policy.role = resolution.role_key
    policy.forbidden_actions = _role_forbidden_actions(registry, resolution.role_key)
    logger.info("STAGE 0: workflow role %r resolved to %s", requested_role,
                resolution.role_key)
    logger.info("STAGE 0: policy %s", summarise(policy))
    if policy.kill_switch is not None and policy.kill_switch.engaged:
        logger.error(
            "STAGE 0: KILL SWITCH is engaged (%s). No browser action will be "
            "taken. Delete that file to resume.", KILL_SWITCH_FILE,
        )
        return 2

    runtime = control.get("runtime", {}) or {}
    cooldown = float(runtime.get("post_cooldown_seconds", 20))
    short_cooldown = float(runtime.get("platform_cooldown_seconds", 8))
    logger.info(
        "=== CYCLE start platforms=%s dry_run=%s cooldown=%ss ===",
        platforms, dry_run, cooldown,
    )

    # Role identity + per-platform task records. This is what turns the loop
    # from "do the same thing every 60s" into "work a task list": each platform
    # is a named task that is marked DONE when it publishes.
    role, objective = load_role_identity()
    logger.info("[BrowserClaw] role=%s", role)
    if objective:
        logger.info("[BrowserClaw] objective=%s", objective)

    if not platforms:
        logger.error("STAGE 0: flows.json registered no platforms — nothing to do")
        return 1

    manager = TaskManager(TASKS_FILE)
    manager.ensure_tasks(plan_platform_tasks(platforms, role, objective, mission_id),
                         role, mission_id)
    pending = [n for n in platforms
               if (manager._task_by_id(f"publish-{n}", mission_id) or {}).get(
                   "status") != "COMPLETED"]
    if not pending:
        # Standby: today's mission is already satisfied. Re-posting identical
        # copy on a 60s timer is spam and gets the account restricted, so the
        # correct autonomous action is to stop, not to try harder.
        logger.info(
            "[BrowserClaw] Today's platform tasks completed successfully. "
            "Standby mode active."
        )
        return 0
    if len(pending) != len(platforms):
        logger.info("[BrowserClaw] resuming: %s still open (%s already COMPLETED)",
                    pending, [p for p in platforms if p not in pending])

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
    banner_path = await stage2_gemini_banner(state)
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
    for index, name in enumerate(pending):
        # Checked BEFORE drafting a caption. A latched breaker must cost zero
        # Gemini calls, not one wasted prompt per platform per cycle: the whole
        # point of the breaker is that the condition survives a restart, and a
        # post-hoc check would still spend a prompt discovering what it already
        # knew. The task stays OPEN so a re-arm resumes it.
        if breaker.is_tripped(f"platform:{name}"):
            logger.error(
                "[%s] SKIPPED: circuit breaker is latched open for this "
                "platform. Run `python main.py --rearm` after fixing the cause.",
                name,
            )
            task = manager._task_by_id(f"publish-{name}", mission_id)
            if task:
                manager.mark_not_verified(
                    task, "circuit breaker latched for this platform",
                )
            continue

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
            task = manager._task_by_id(f"publish-{name}", mission_id)
            if task:
                manager.mark_not_verified(
                    task, "draft duplicated an earlier post this cycle",
                )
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
            task = manager._task_by_id(f"publish-{name}", mission_id)
            if task:
                manager.fail(task, "no caption drafted")
            continue
        outcome = await visit_platform(name, caption, dry_run, comment, banner_path,
                                       social=tabs.get("social"),
                                       policy=policy)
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

        # Task identity: a platform is DONE only when the page itself confirmed
        # the post AND the first comment. Anything else stays open so the next
        # cycle retries it instead of silently moving on.
        task = manager._task_by_id(f"publish-{name}", mission_id)
        if task:
            if outcome.get("passed"):
                manager.complete(
                    task,
                    result=f"published to {name} with first comment",
                    evidence=outcome.get("evidence", []),
                    reward=float(outcome.get("reward") or 1.0),
                )
                logger.info("[BrowserClaw] task publish-%s marked COMPLETED", name)
            else:
                reason = str(outcome.get("reason") or "not verified")
                manager.mark_not_verified(task, reason)
                logger.warning(
                    "[BrowserClaw] task publish-%s stays OPEN: %s", name, reason,
                )

        # Per-platform strikes. A platform that fails three cycles in a row is
        # not flaky, and continuing to spend real publishes on it is the loop
        # this breaker exists to stop. A success clears the count, so ordinary
        # intermittent failure is never punished.
        if outcome.get("passed"):
            breaker.record_success(f"platform:{name}")
        else:
            escalation = breaker.record_failure(
                f"platform:{name}",
                reason=str(outcome.get("reason") or "not verified"),
            )
            if escalation:
                # Latched. Stop this cycle immediately rather than spending the
                # remaining platforms on a run that is already decided.
                logger.error(
                    "HALTING cycle: %s tripped the circuit breaker. "
                    "Remaining platforms are not attempted this cycle.",
                    name,
                )
                record_cycle(outcomes)
                return 2

        if index < len(pending) - 1:
            logger.info("cooldown %ss before the next platform", short_cooldown)
            await asyncio.sleep(short_cooldown)

    record_cycle(outcomes)
    passed = sum(1 for o in outcomes if o.get("passed"))
    logger.info(
        "=== CYCLE done passed=%d/%d source=%s ===",
        passed, len(outcomes), result.get("source"),
    )
    # Whole-cycle strike. Counted only when nothing worked, so a partially
    # successful cycle does not accumulate strikes towards a stop.
    if passed:
        breaker.record_success("cycle")
    else:
        first_reason = next(
            (str(o.get("reason") or "not verified") for o in outcomes
             if not o.get("passed")),
            "no platform published",
        )
        escalation = breaker.record_failure("cycle", reason=first_reason)
        if escalation:
            logger.error(
                "HALT: %s", escalation.get("escalation", "circuit breaker open"),
            )
            return 2
    still_open = [n for n in platforms
                  if (manager._task_by_id(f"publish-{n}", mission_id) or {}).get("status")
                  != "COMPLETED"]
    if not still_open:
        logger.info(
            "[BrowserClaw] Today's platform tasks completed successfully. "
            "Standby mode active."
        )
    else:
        logger.info("[BrowserClaw] still open next cycle: %s", still_open)
    return 0 if passed else 1


def run_config_check(control_path: str) -> int:
    """Run a full configuration validation without touching the browser.

    Returns 0 on success, non-zero on any validation failure. Prints a summary
    of what was checked and the final verdict.
    """
    from core.workflow_registry import WorkflowRegistry, RegistryError
    from core.policy import policy_from_control, PolicyViolation
    import json

    logger.info("=== BrowserClaw CONFIG CHECK ===")

    # 1. Load and parse the control file
    try:
        control = json.loads(Path(control_path).read_text(encoding="utf-8-sig"))
    except Exception as exc:
        logger.error("CONTROL FILE: cannot read %s: %s", control_path, exc)
        return 1
    logger.info("CONTROL FILE: loaded %s", control_path)

    # 2. Build the workflow registry (validates config/workflows.json)
    try:
        registry = WorkflowRegistry()
    except Exception as exc:
        logger.error("WORKFLOW REGISTRY: %s", exc)
        return 1
    logger.info("WORKFLOW REGISTRY: loaded, roles=%s", registry.known_roles())

    # 3. Resolve the workflow role
    requested_role = role_for_control(control)
    resolution = WorkflowRegistry().resolve(requested_role)
    if not resolution.may_act:
        logger.error(
            "ROLE RESOLUTION: %r -> %s (%s). No browser action permitted.",
            requested_role, resolution.status, resolution.detail,
        )
        if resolution.candidates:
            logger.error("  candidates: %s", ", ".join(resolution.candidates))
        return 1
    logger.info("ROLE RESOLUTION: %r -> %s (%s)", requested_role, resolution.role_key, resolution.status)

    # 4. Build the policy and check it
    try:
        policy = policy_from_control(
            control,
            kill_switch_path=KILL_SWITCH_FILE,
            approvals_path=APPROVALS_FILE,
        )
    except ValueError as exc:
        logger.error("POLICY BUILD: %s", exc)
        return 1

    # Check role gate
    registry = WorkflowRegistry()
    policy.role = resolution.role_key
    from main import _role_forbidden_actions
    policy.forbidden_actions = _role_forbidden_actions(WorkflowRegistry(), resolution.role_key)

    # 4. Dry-run the policy decision for the most consequential action
    from core.policy import CONSEQUENTIAL
    test_action = "POST"
    decision = policy.decide(test_action, step_id=0, target="check")
    logger.info(
        "POLICY CHECK: action=%s risk=%s decision=%s reason=%s",
        test_action, "CONSEQUENTIAL", decision.decision, decision.reason
    )
    failures = 0
    if decision.denied and decision.reason != REASON_DRY_RUN:
        logger.error("POLICY: %s denied -> %s", test_action, decision.reason)
        failures += 1

    # 6. Check that the kill switch is not engaged
    from core.policy import KillSwitch
    switch = KillSwitch(KILL_SWITCH_FILE)
    if switch.engaged:
        logger.error("KILL SWITCH: ENGAGED (file %s exists)", KILL_SWITCH_FILE)
        return 1
    logger.info("KILL SWITCH: not engaged")

    # 7. Validate config files parse
    for name in ("browserclaw_control.json", "config/flows.json",
                 "config/persona.json", "config/strategy.json",
                 "config/default_config.json"):
        p = BASE / name
        try:
            json.loads(p.read_text(encoding="utf-8-sig"))
            logger.info("CONFIG PARSE: %s ok", name)
        except Exception as exc:
            logger.error("CONFIG PARSE: %s failed: %s", name, exc)
            failures += 1

    # 8. Check config/workflows.json has no dead handoffs
    from core.workflow_registry import WorkflowRegistry as WR
    reg = WorkflowRegistry()
    for key, wf in reg.workflows.items():
        if wf.handoff_to and wf.handoff_to not in reg.workflows:
            logger.error("HANDOFF: %s -> %s (target not registered)", key, wf.handoff_to)
            failures += 1

    if failures:
        logger.error("=== CONFIG CHECK: FAILED (%d issue(s)) ===", failures)
        return 1
    logger.info("=== CONFIG CHECK: ALL PASSED ===")
    return 0


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(
        prog="browserclaw",
        description="BrowserClaw v09 autonomous multi-platform posting loop",
    )
    ap.add_argument("--control", default=str(BASE / "browserclaw_control.json"))
    ap.add_argument(
        "--rearm", action="store_true",
        help="Clear latched circuit-breaker strikes so the worker may run again",
    )
    ap.add_argument(
        "--approve", metavar="ACTION", default=None,
        help=(
            "Approve one consequential step (e.g. POST). Combine with "
            "--step, --target and --approver. Single-use and content-bound."
        ),
    )
    ap.add_argument(
        "--revoke", metavar="ACTION", default=None,
        help="Withdraw a recorded approval",
    )
    ap.add_argument(
        "--step", type=int, default=None,
        help="Contract step id that --approve/--revoke applies to",
    )
    ap.add_argument(
        "--target", default="",
        help="Target platform the approval is bound to (e.g. facebook)",
    )
    ap.add_argument(
        "--content-hash", default="",
        help="Fingerprint printed with the NEEDS_APPROVAL warning",
    )
    ap.add_argument(
        "--ttl", type=float, default=0.0,
        help="Optional approval lifetime in seconds",
    )
    ap.add_argument(
        "--approver", default="operator",
        help="Who is authorising the action; recorded in the approval",
    )
    ap.add_argument(
        "--note", default="",
        help="Free-text reason stored alongside an approval",
    )
    ap.add_argument(
        "--kill-switch", action="store_true",
        help=(
            "Stop every consequential action immediately, including from a "
            f"running loop. Creates {KILL_SWITCH_FILE.name}."
        ),
    )
    ap.add_argument(
        "--release-kill-switch", action="store_true",
        help=f"Delete {KILL_SWITCH_FILE.name} so consequential actions may run again",
    )
    ap.add_argument(
        "--check", action="store_true",
        help=(
            "Validate configuration and policy without touching the browser. "
            "Checks: configs parse, policy resolves, workflow role resolves, "
            "required inputs present, policy role gate passes, no dead handoffs. "
            "Exits 0 on success, non-zero on any failure."
        ),
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    # --check: validate config and policy, then exit. No browser touched.
    if args.check:
        return run_config_check(args.control)

    # Operator controls are handled before the config is read. Each one is a
    # statement about permission or safety, and none of them should depend on a
    # config file being valid -- least of all the kill switch, which has to work
    # when the configuration is exactly what is broken.
    if args.kill_switch:
        return engage_kill_switch(args.note)
    if args.release_kill_switch:
        return release_kill_switch()
    if args.approve:
        return approve_action(args.approve, args.step, args.approver, args.note,
                              args.target, args.content_hash, args.ttl)
    if args.revoke:
        return release_action(args.revoke, args.step, args.target)

    # Handled before the config is even read: re-arming is about the breaker's
    # persisted state, and it must work even when the config file is the thing
    # that is broken.
    if args.rearm:
        return rearm_circuit_breaker()

    control = load_control(args.control)
    if not control:
        logger.error("Control config missing or unreadable: %s", args.control)
        return 1

    runtime = control.get("runtime", {}) or {}

    # Master switch. Honoured here rather than only in the Control Panel so that
    # "disable automation" is a property of the config file, not of whichever UI
    # happened to be open. Defaults to enabled when the key is absent.
    if not runtime.get("enabled", True):
        logger.info(
            "[BrowserClaw] runtime.enabled is false - automation is disabled. "
            "No browser action taken."
        )
        return 0

    # Supervisor startup: reconcile jobs a previous crash left mid-flight
    # BEFORE any cycle runs, so an interrupted publish is never blindly
    # repeated. Recovery is read-mostly and never raises.
    recover_interrupted_jobs()

    loop_flag = bool(runtime.get("loop", False))
    tick = float(runtime.get("tick_seconds", 60))
    # Standby once the day's tasks are done. A continuous worker that keeps
    # republishing on a timer is the exact "dumb procedural loop" failure this
    # mode exists to stop.
    standby = bool(runtime.get("standby_when_complete", True))

    # Consecutive cycle failures tolerated before the run stops for good. This
    # is the loop-level backstop: a platform-level breaker stops one platform,
    # this stops the worker. Three consecutive whole-cycle failures means the
    # condition is structural, and the old behaviour - log, sleep, repeat -
    # meant that case never terminated.
    max_cycle_failures = _clamp_cycle_failure_limit(
        runtime.get("max_cycle_failures", 3)
    )
    consecutive_failures = 0

    # Taken once, before any cycle runs, so the halt has something real to
    # revert to. Recaptured on every success, so "last stable" means the most
    # recent state that demonstrably worked rather than the state at boot.
    stable_checkpoint = capture_stable_checkpoint()

    try:
        if not loop_flag:
            return asyncio.run(run_cycle(control))

        logger.info("runtime.loop is true — continuous worker, tick=%ss", tick)
        while True:
            try:
                code = asyncio.run(run_cycle(control))
            except CircuitOpen as exc:
                # Latched. Re-running would be the loop this exists to prevent.
                logger.error("CIRCUIT BREAKER OPEN — stopping the worker: %s", exc)
                return 2
            except Exception as exc:
                # One concise line, not a traceback: this fires every tick in the
                # failure case, and a raw traceback here is what made the old
                # loop unreadable exactly when it mattered most.
                diagnostics.log_failure(
                    logger, "Cycle crashed; counting it as a failed cycle",
                    exc, context="cycle",
                )
                code = 1
            if code == 2:
                logger.error(
                    "CIRCUIT BREAKER OPEN — the worker will not run another "
                    "cycle. Re-arm deliberately with: python main.py --rearm",
                )
                return 2
            if code == 0 and standby:
                # run_cycle returns 0 with every task COMPLETED. Keep the
                # process alive for inspection but stop spending cycles.
                logger.info(
                    "[BrowserClaw] Today's platform tasks completed successfully. "
                    "Standby mode active — no further cycles this session."
                )
                return 0
            if code == 0:
                consecutive_failures = 0
                # The last known-good point moves forward with each success.
                stable_checkpoint = capture_stable_checkpoint()
            else:
                consecutive_failures += 1
                if consecutive_failures >= max_cycle_failures:
                    _escalate_and_halt(control, consecutive_failures,
                                       max_cycle_failures, stable_checkpoint)
                    return 2
                logger.warning(
                    "Cycle failed (%d/%d before the run halts); retrying in %ss",
                    consecutive_failures, max_cycle_failures, tick,
                )
            time.sleep(tick)
    except KeyboardInterrupt:
        logger.info("Interrupted — stopping the loop")
        return 0


def resolve_mission_id(runtime: Dict[str, Any]) -> str:
    """One mission id per UTC day, unless an operator pinned one.

    The mission id is the reset key for everything that must not leak across
    days: the mission-state tracker, the task ledger, and the banner. A fixed id
    meant a banner generated on day one was still "already done" on day seven,
    so nothing was ever regenerated and no platform was ever re-attempted.

    Explicitly configured ids are honoured verbatim, because an operator who
    pinned one wants a named campaign, not a daily cycle.
    """
    configured = str(runtime.get("mission_id") or "").strip()
    if configured:
        return configured
    return f"daily-social-cycle-{datetime.now(timezone.utc):%Y-%m-%d}"


def _clamp_cycle_failure_limit(value: Any) -> int:
    """Hold the halt threshold to 1..3 consecutive cycles.

    The brief is three, and the persistent breaker already enforces three, so an
    unvalidated config value must not be able to raise the loop-level limit past
    it. A config that asked for 10 would otherwise reintroduce exactly the slow
    retry loop the guard exists to remove. Lowering it is honoured; a missing or
    nonsensical value falls back to three.
    """
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return 3
    if limit < 1:
        logger.warning(
            "runtime.max_cycle_failures=%r is below 1; using 3", value,
        )
        return 3
    if limit > 3:
        logger.warning(
            "runtime.max_cycle_failures=%d exceeds the hard ceiling of 3; "
            "clamped to 3", limit,
        )
    return min(limit, 3)


def _stable_config_files() -> List[Path]:
    """The mutable state a run may rewrite, in the order it matters.

    Only configuration is snapshotted. `results/tasks.json` and the mission
    state are deliberately NOT reverted: a `COMPLETED` platform task is a
    fact about a real post that already exists, and restoring the ledger would
    make the next run publish the same thing twice. Rolling back the ledger is
    the one "recovery" that causes the incident it is meant to prevent.
    """
    return [
        BASE / "browserclaw_control.json",
        BASE / "config" / "flows.json",
        BASE / "config" / "strategy.json",
        BASE / "config" / "persona.json",
    ]


def capture_stable_checkpoint() -> Dict[str, str]:
    """Snapshot config before a failing streak can rewrite it.

    Returns a map of path -> backup file. Failures are tolerated and reported
    rather than raised: an unavailable backup must not stop the run, because the
    run is what creates the situation the backup would be needed for.
    """
    backups: Dict[str, str] = {}
    for path in _stable_config_files():
        if not path.exists():
            continue
        backup = path.with_suffix(path.suffix + ".checkpoint")
        try:
            shutil.copy2(path, backup)
            backups[str(path)] = str(backup)
        except OSError as exc:
            logger.warning("Could not checkpoint %s: %s", path.name, exc)
    return backups


def restore_stable_checkpoint(backups: Dict[str, str]) -> int:
    """Put the snapshotted config back. Returns how many files were restored."""
    restored = 0
    for original, backup in (backups or {}).items():
        src = Path(backup)
        if not src.exists():
            continue
        try:
            shutil.copy2(src, Path(original))
            restored += 1
            logger.warning("Reverted %s to its pre-run checkpoint",
                           Path(original).name)
        except OSError as exc:
            logger.error("Could not revert %s: %s -- inspect it by hand",
                         original, exc)
    return restored


def _escalate_and_halt(control: Dict[str, Any], failures: int, limit: int,
                       backups: Optional[Dict[str, str]] = None) -> None:
    """Record the hard stop and revert to the last stable checkpoint.

    Deliberately verbose: this is the last thing the operator reads, so it names
    the cause, the threshold, what was preserved, what was reverted, and how to
    resume. A loop that stops without saying why looks identical to a crash.
    """
    runtime = control.get("runtime", {}) or {}
    mission_id = resolve_mission_id(runtime)
    reason = last_cycle_reason()

    restored = restore_stable_checkpoint(backups or {})

    # Persist the halt. Without this the guard only binds the current process:
    # the operator restarts the worker, the in-memory counter is gone, and the
    # exact loop that was just stopped begins again from zero. `force_trip`
    # rather than `record_failure`, because the threshold was already reached by
    # the loop's own tally -- one more strike here would leave it at 1/3.
    CircuitBreaker(BREAKER_FILE).force_trip(
        "worker",
        reason=f"{failures} consecutive failed cycles (limit {limit}): {reason}",
    )

    logger.error(
        "\n"
        "==================== CIRCUIT BREAKER: HALT ====================\n"
        "The worker is stopping after %d consecutive failed cycles "
        "(limit %d).\n"
        "Last reason: %s\n"
        "Automatic retrying is disabled. Continuing would repeat the same\n"
        "failure indefinitely, which is the behaviour this guard exists "
        "to stop.\n"
        "\n"
        "Mission: %s\n"
        "Config reverted to the pre-run checkpoint: %s\n"
        "Open tasks in %s are NOT reverted -- a COMPLETED task is a real\n"
        "published post, and undoing it would republish it. They stay open\n"
        "and retryable.\n"
        "Generated artifacts recorded in %s are preserved.\n"
        "\n"
        "The halt is persisted, so a restart will also stay stopped.\n"
        "To resume after fixing the cause, re-arm explicitly:\n"
        "    python main.py --rearm\n"
        "==============================================================",
        failures, limit, reason, mission_id,
        f"{restored} file(s)" if restored else "no snapshot available",
        TASKS_FILE, STATE_FILE,
    )


def rearm_circuit_breaker() -> int:
    """Operator action: clear latched strikes so the worker may run again.

    Deliberately a separate, explicit command. A breaker that re-armed itself
    would be a breaker with a very slow retry loop, and the whole value of the
    guard is that stopping requires a decision by someone.
    """
    breaker = CircuitBreaker(BREAKER_FILE)
    status = breaker.status()
    if not status["open"] and not status["strikes"]:
        logger.info("No circuit breaker strikes recorded; nothing to re-arm")
        return 0
    breaker.close()
    logger.warning(
        "Circuit breaker re-armed. Strikes and the open flag are cleared, so "
        "the worker will try again."
    )
    return 0


def approve_action(action: str, step_id: Optional[int], approver: str,
                   note: str = "", target: str = "",
                   content_hash: str = "", ttl: float = 0.0) -> int:
    """Operator action: authorise exactly one consequential step.

    Separate from `--rearm` on purpose. Re-arming says "the thing that broke is
    fixed"; approving says "I have looked at this specific publish and want it".
    Collapsing them would let a fix for one failure silently authorise the next
    publish.
    """
    policy = policy_from_control(
        {}, kill_switch_path=KILL_SWITCH_FILE, approvals_path=APPROVALS_FILE)
    key = policy.approve(action, step_id=step_id, approver=approver, note=note,
                         target=target, content_hash=content_hash, ttl_sec=ttl)
    logger.warning(
        "Approved %s by %s. This authorises that one step only; it does not "
        "approve the next one, and it is recorded in %s.",
        key, approver, APPROVALS_FILE,
    )
    return 0


def release_action(action: str, step_id: Optional[int], target: str = "") -> int:
    """Operator action: withdraw a recorded approval."""
    policy = policy_from_control(
        {}, kill_switch_path=KILL_SWITCH_FILE, approvals_path=APPROVALS_FILE)
    if policy.revoke(action, step_id, target=target):
        return 0
    logger.error("No approval recorded for %s (step %s); nothing to revoke.",
                 action, step_id)
    return 1


def engage_kill_switch(note: str = "") -> int:
    """Operator action: stop every consequential action, now.

    File-backed on purpose, so it also stops a run started by somebody else and
    survives a restart. This is the control to reach for when something is going
    wrong that policy did not anticipate.
    """
    switch = KillSwitch(KILL_SWITCH_FILE)
    switch.engage()
    logger.error(
        "Kill switch engaged. No consequential action will run, including from "
        "an already-running loop. To resume: python main.py --release-kill-switch"
    )
    return 0


def release_kill_switch() -> int:
    switch = KillSwitch(KILL_SWITCH_FILE)
    if not switch.release():
        logger.info("No kill switch file present at %s; nothing to release.",
                    KILL_SWITCH_FILE)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
