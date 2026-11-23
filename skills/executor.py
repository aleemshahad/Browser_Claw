"""Playbook executor.

Contract-mode playbooks (social posting) compile to the existing verified
ActionContract + BanditSupervisor path, so policy gates, retries and post
verification remain in one place. Direct-mode playbooks (Maps, Gemini UI) use
the same CDP primitives with pre-mapped selectors.

The executor NEVER logs in. It attaches to a session the operator already has.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlparse

from core import environment
from core.browser import CDPEngine, list_page_targets, open_tab
from core.policy import policy_from_control
from schema.contracts import ActionContract, AtomicStep
from skills.playbook import Playbook, PlaybookStep

logger = logging.getLogger("BrowserClaw.skills.executor")

BASE = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE / "results" / "skills"


def _control() -> Dict[str, Any]:
    try:
        return json.loads((BASE / "browserclaw_control.json").read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


_SAFE_SKILL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _artifact_path(skill_id: str, filename: str) -> Path:
    if not _SAFE_SKILL_ID.fullmatch(str(skill_id or "")):
        raise ValueError(f"unsafe skill_id for artifact path: {skill_id!r}")
    root = RESULTS_DIR.resolve()
    target = (root / str(skill_id).replace(".", "_") / Path(filename).name).resolve()
    if target.parent != root and root not in target.parents:
        raise ValueError("artifact path escapes results directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def compile_contract(playbook: Playbook, context: Dict[str, Any]) -> ActionContract:
    """Turn a contract-mode playbook into verified atomic steps."""
    if playbook.mode != "contract":
        raise ValueError(f"{playbook.skill_id} is not a contract playbook")
    from agent.platform_specs import fit_text
    from bridge.gemini_session import DEFAULT_COMMENT

    caption = fit_text(str(context.get("caption", "") or "").strip(),
                       playbook.platform)
    if not caption:
        raise ValueError("caption is required for posting playbooks")
    dry_run = bool(context.get("dry_run", True))
    image_path = str(context.get("image_path", "") or "")
    comment = str(context.get("comment", "") or "").strip() or DEFAULT_COMMENT
    steps: List[AtomicStep] = []

    for playbook_step in playbook.steps:
        name = playbook_step.intent or playbook_step.action
        if name == "WAIT_UNTIL":
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="WAIT_UNTIL",
                condition=playbook_step.condition or "COMPOSER_READY",
                payload={"args": {"text": caption} if playbook_step.condition == "POST_MOUNTED" else {}},
                assertion="VERIFIED",
                timeout_sec=playbook_step.timeout_sec,
            ))
        elif name == "OPEN_COMPOSER":
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="ENSURE_COMPOSER",
                payload={"clear": True, "platform": playbook.platform},
                assertion="EXISTS",
            ))
        elif name == "TYPE_CAPTION":
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="TYPE",
                payload={"text": caption, "human_delay_ms": 35},
                assertion="VALUE_CONTAINS",
            ))
        elif name == "ATTACH_MEDIA":
            if dry_run or not image_path or not Path(image_path).is_file():
                continue
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="ATTACH_BANNER",
                payload={"platform": playbook.platform, "path": image_path},
                assertion="VERIFIED",
            ))
        elif name == "SUBMIT_POST":
            if dry_run:
                continue
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="POST",
                payload={"platform": playbook.platform}, assertion="VERIFIED",
            ))
        elif name == "POST_FIRST_COMMENT":
            if dry_run or not comment:
                continue
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="CAPTURE_POST_URL",
                payload={"platform": playbook.platform, "text": caption},
                assertion="VERIFIED",
            ))
            steps.append(AtomicStep(
                step_id=len(steps) + 1, action="POST_COMMENT",
                payload={"platform": playbook.platform, "text": comment},
                assertion="VERIFIED",
            ))
        else:
            logger.debug("Skipping playbook step %s in contract mode", name)

    if any(s.action == "POST" for s in steps):
        if not any(s.action == "WAIT_UNTIL" and s.condition == "POST_MOUNTED"
                   for s in steps):
            raise ValueError(
                "A publishing playbook must include WAIT_UNTIL POST_MOUNTED"
            )
    raw_id = f"skill-{playbook.skill_id}".replace(".", "-")
    if len(raw_id) > 64:
        digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:8]
        raw_id = raw_id[:55] + "-" + digest
    return ActionContract(
        contract_id=raw_id,
        target_platform=playbook.platform,
        steps=steps,
        max_retries=2,
    )


def _normal_host(value: str) -> str:
    """Normalise one hostname for exact comparison; never remove inner 'www.'."""
    try:
        host = (urlparse(value).hostname or "").lower().rstrip(".")
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def _tab_matches(target: Dict[str, Any], host: str) -> bool:
    if not host:
        return False
    try:
        parsed = urlparse(str(target.get("url", "")))
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    return _normal_host(parsed.geturl()) == host


async def _attach(playbook: Playbook) -> Optional[CDPEngine]:
    """Attach to an existing tab for this platform, or open one if absent."""
    host = _normal_host(playbook.url)
    targets = [t for t in await asyncio.to_thread(list_page_targets)
               if t.get("ws_url")]
    match = next((t for t in targets if _tab_matches(t, host)), None)
    if match is None and playbook.url:
        await asyncio.to_thread(open_tab, playbook.url)
        targets = [t for t in await asyncio.to_thread(list_page_targets)
               if t.get("ws_url")]
        match = next((t for t in targets if _tab_matches(t, host)), None)
    engine = CDPEngine()
    if match is not None:
        return engine if await engine.connect(target=match) else None
    return engine if await engine.connect() else None


def _resolve_value(step: PlaybookStep, context: Dict[str, Any]) -> str:
    if step.text_key:
        return str(context.get(step.text_key, "") or "")
    return step.value


async def _wait(engine: CDPEngine, step: PlaybookStep, context: Dict[str, Any]) -> bool:
    deadline = asyncio.get_running_loop().time() + step.timeout_sec
    js = step.js.strip()
    selector = next(iter(playbook_selectors(step)), "")
    while True:
        try:
            if js:
                probe = await engine.eval_js(js, timeout_sec=5.0)
                if bool(probe):
                    return True
            elif selector and await engine.wait_for_selector(selector, timeout_sec=1.0):
                return True
            elif step.condition:
                result = await engine.wait_until(
                    step.condition, timeout_sec=min(2.0, max(0.5, step.timeout_sec))
                )
                if isinstance(result, dict) and result.get("satisfied"):
                    return True
        except Exception as exc:
            logger.debug("Wait probe failed for %s: %s", step.action, exc)
        if asyncio.get_running_loop().time() >= deadline:
            return False
        await asyncio.sleep(0.5)


def playbook_selectors(step: PlaybookStep):
    result = []
    if step.selector:
        result.append(step.selector)
    result.extend(s for s in step.fallback_selectors if s)
    return result


async def _execute_direct(engine: CDPEngine, playbook: Playbook,
                          context: Dict[str, Any]) -> Dict[str, Any]:
    """Run deterministic CDP steps. No LLM is involved in this path."""
    results: List[Dict[str, Any]] = []
    artifacts: Dict[str, str] = {}
    for step in playbook.steps:
        ok = False
        detail = ""
        try:
            if step.action == "NAVIGATE":
                url = step.value or playbook.url
                if "{query}" in url:
                    url = url.replace(
                        "{query}", quote(str(context.get("query", "") or ""))
                    )
                ok = await engine.navigate(url)
                detail = url
            elif step.action == "WAIT_UNTIL":
                ok = await _wait(engine, step, context)
            elif step.action == "VERIFY":
                probe = await engine.eval_js(step.js, timeout_sec=10.0) if step.js else True
                ok = bool(probe)
            elif step.action == "CLICK":
                for selector in playbook_selectors(step):
                    if await engine.click(selector):
                        ok = True
                        detail = selector
                        break
                if not ok and _resolve_value(step, context):
                    ok = await engine.click_text(_resolve_value(step, context))
            elif step.action == "TYPE":
                text = _resolve_value(step, context)
                for selector in playbook_selectors(step):
                    if await engine.type_text(selector, text):
                        ok = True
                        detail = selector
                        break
            elif step.action == "EXTRACT":
                value = await engine.eval_js(step.js, timeout_sec=15.0) if step.js else ""
                if step.text_key:
                    context[step.text_key] = value
                if str(step.text_key).endswith((".json", ".txt", ".md")):
                    path = _artifact_path(playbook.skill_id, str(step.text_key))
                    payload = json.dumps(value, indent=2, ensure_ascii=False) \
                        if not isinstance(value, str) else value
                    path.write_text(payload, encoding="utf-8")
                    artifacts[str(step.text_key)] = str(path)
                ok = bool(value)
            elif step.action == "SCREENSHOT":
                filename = str(step.text_key or "screenshot.png")
                path = _artifact_path(playbook.skill_id, filename)
                ok = bool(await engine.capture_bbox_screenshot(str(path)))
                artifacts[filename] = str(path)
        except Exception as exc:
            detail = str(exc)[:180]
            logger.warning("[%s] step %s failed: %s", playbook.skill_id,
                           step.action, exc)
        results.append({"action": step.action, "ok": ok, "detail": detail})
        if not ok and step.critical:
            return {
                "ok": False, "status": "FAILED", "mode": "direct",
                "skill_id": playbook.skill_id, "steps": results,
                "artifacts": artifacts,
                "message": f"Step {step.action} failed: {detail or 'no state proof'}",
                "context": context,
            }
    return {
        "ok": True, "status": "COMPLETED", "mode": "direct",
        "skill_id": playbook.skill_id, "steps": results,
        "artifacts": artifacts, "message": "Playbook completed with verified steps.",
        "context": context,
    }


async def execute(playbook: Playbook, context: Optional[Dict[str, Any]] = None,
                  *, ensure_session: bool = True) -> Dict[str, Any]:
    """Execute a playbook against the current manual-login browser session."""
    playbook.validate()
    ctx: Dict[str, Any] = dict(context or {})
    if ensure_session:
        probe = environment.cdp_status()
        if not probe["reachable"]:
            status = environment.ensure_session(launch_on_desktop=False)
            return {
                "ok": False, "status": "NO_SESSION", "mode": playbook.mode,
                "skill_id": playbook.skill_id, "steps": [], "artifacts": {},
                "message": status.message,
                "guidance": status.guidance,
                "context": ctx,
            }
    engine = await _attach(playbook)
    if engine is None:
        return {
            "ok": False, "status": "CDP_ATTACH_FAILED", "mode": playbook.mode,
            "skill_id": playbook.skill_id, "steps": [], "artifacts": {},
            "message": "Could not attach CDP to a browser tab.",
            "guidance": environment.remote_guidance(),
            "context": ctx,
        }
    try:
        if playbook.mode == "direct":
            return await _execute_direct(engine, playbook, ctx)
        control = _control()
        control_dry = bool((control.get("social_settings", {}) or {}).get("dry_run", True))
        # Dry-run is monotonic: a control file that asks for it cannot be
        # overridden by a caller defaulting a context flag to False.
        dry_run = control_dry or bool(ctx.get("dry_run", False))
        ctx["dry_run"] = dry_run
        contract = compile_contract(playbook, ctx)
        from agent.bandit_supervisor import BanditSupervisor
        from core.policy import DEFAULT_APPROVALS_PATH, DEFAULT_KILL_SWITCH_PATH

        policy = policy_from_control(
            control, kill_switch_path=DEFAULT_KILL_SWITCH_PATH,
            approvals_path=DEFAULT_APPROVALS_PATH)
        supervisor = BanditSupervisor(engine, contract, policy=policy)
        report = await supervisor.supervise()
        return {
            "ok": bool(report.get("all_passed")),
            "status": report.get("status", "FAILED"),
            "mode": "contract",
            "skill_id": playbook.skill_id,
            "steps": report.get("results", []),
            "artifacts": {},
            "message": report.get("halt_reason", "") or report.get("status", ""),
            "context": ctx,
        }
    finally:
        try:
            await engine.close()
        except Exception:
            pass
