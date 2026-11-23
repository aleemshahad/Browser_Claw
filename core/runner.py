"""Cached-selector-only platform executor.

`python -m core.runner` is the deliberately boring counterpart to the
BanditSupervisor.  It executes a platform flow using ONLY selectors that the
audit already persisted to config/ui_anchors_cache.json.  It never runs the
local explorer, never probes the DOM for alternatives, and never opens a new
browser tab: it attaches to an existing page tab (preferring one already on
the target platform), navigates that one tab if it must, and fails loudly
when a cached anchor no longer resolves instead of hunting for a replacement.

Modes::

    python -m core.runner --list
        Show cached anchors and platform status. No browser attached.

    python -m core.runner --platform facebook
        Verify: resolve every cached anchor on the live page. Read-only.

    python -m core.runner --platform facebook --type "hello"
        Open the cached composer trigger, wait for the cached textbox,
        type text. Reversible; gated by policy like everywhere else.

    python -m core.runner --platform facebook --type "hi" --media path.png
        Also assign a file to the cached media input.

    python -m core.runner --platform facebook --type "hi" --publish
        Additionally click the cached submit button. CONSEQUENTIAL: refused
        unless browserclaw_control.json policy allows it and an approval exists.

Exit codes: 0 ok, 2 no reusable tab, 3 session not authenticated,
4 policy denied, 5 required cached anchor missing.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.browser import CDPEngine, list_page_targets
from core.audit import (
    ALIAS_INTENTS,
    ANCHOR_INTENTS,
    PLATFORMS,
    PLATFORM_SPECS,
    STATUS_PATH,
    build_auth_probe_js,
    load_status,
)
from core.knowledge.anchors import AnchorCache, DEFAULT_CACHE_PATH

logger = logging.getLogger("BrowserClaw.runner")

EXIT_OK = 0
EXIT_NO_TAB = 2
EXIT_NOT_AUTHENTICATED = 3
EXIT_POLICY_DENIED = 4
EXIT_ANCHOR_MISSING = 5

# Platform name -> registrable domain, derived from the shared PLATFORMS map.
DOMAINS: Dict[str, str] = {
    name: url.split("/")[2] for name, url in PLATFORMS.items()
}


def build_selector_probe_js(selector: str, require_visible: bool) -> str:
    """Return JS that reports whether one cached selector resolves.

    Evaluates to {found, visible, label}.  Exceptions inside querySelector
    (a selector built from a stale aria-label can become invalid CSS) are
    reported as not-found rather than raised.
    """
    vis = "true" if not require_visible else "(r.width >= 2 && r.height >= 2)"
    return (
        "(() => { "
        "let el = null; "
        "try { el = document.querySelector(" + json.dumps(selector) + "); } "
        "catch (e) { return {found: false}; } "
        "if (!el) return {found: false}; "
        "const r = el.getBoundingClientRect(); "
        "return {found: true, visible: " + vis + ", "
        "        label: ((el.innerText || el.getAttribute('aria-label') || '')"
        ".replace(/\\s+/g, ' ').trim().slice(0, 60))}; "
        "})()"
    )


def load_cached_anchors(cache: AnchorCache,
                        platform: str) -> Dict[str, Optional[str]]:
    """Resolve every audit anchor role from the cache for `platform`.

    Primary intents are tried first (TEXTBOX, PUBLISH_BUTTON) and the
    audit-specific alias intents (TEXT_INPUT, SUBMIT_BUTTON) are the
    fallback, so a cache written by any audit version still resolves.
    """
    anchors: Dict[str, Optional[str]] = {}
    for role, intent in ANCHOR_INTENTS.items():
        selector = cache.best_selector(intent, platform)
        if not selector:
            selector = cache.best_selector(ALIAS_INTENTS.get(role, ""),
                                           platform)
        anchors[role] = selector
    return anchors


def attach_tab(platform: str) -> Optional[Dict[str, Any]]:
    """Return an existing page tab to drive. Never opens a new tab.

    Preference order: a tab already on the platform domain (the reusable
    social tab), then any non-Gemini, non-chrome:// page tab, then nothing.
    """
    domain = DOMAINS.get(platform, "")
    targets = [t for t in list_page_targets() if t.get("ws_url")]
    for t in targets:
        if domain and domain in str(t.get("url", "")):
            return t
    for t in targets:
        url = str(t.get("url", "")).lower()
        if "gemini.google.com" in url or url.startswith("chrome"):
            continue
        return t
    return None


class CachedRunner:
    """Executes one platform flow from cached anchors on one existing tab."""

    def __init__(self, cdp: CDPEngine, cache: AnchorCache,
                 platform: str):
        self.cdp = cdp
        self.cache = cache
        self.platform = platform
        self.steps: List[Dict[str, Any]] = []

    def _step(self, name: str, ok: bool, detail: str = "") -> bool:
        self.steps.append({"step": name, "ok": ok, "detail": detail})
        logger.info("runner %s: %s %s", name, "OK" if ok else "FAIL", detail)
        return ok

    async def _probe_auth(self) -> str:
        result = await self.cdp.eval_js(
            build_auth_probe_js(self.platform), timeout_sec=10.0)
        if not isinstance(result, dict):
            return "UNKNOWN"
        return str(result.get("status", "UNKNOWN"))

    async def _probe_role(self, role: str, selector: str) -> Dict[str, Any]:
        # File inputs are legitimately hidden; everything else must be
        # visible to count as resolvable.
        require_visible = role != "media_upload_btn"
        probe = await self.cdp.eval_js(
            build_selector_probe_js(selector, require_visible),
            timeout_sec=8.0)
        if not isinstance(probe, dict):
            probe = {"found": False}
        return {
            "cached": True,
            "selector": selector,
            "found": bool(probe.get("found")),
            "visible": bool(probe.get("visible")),
            "label": probe.get("label", ""),
        }

    async def verify(self, anchors: Dict[str, Optional[str]]) -> Dict[str, Any]:
        """Resolve every cached anchor on the live page.

        At-rest first. text_input and submit_button only exist inside the
        open composer on most platforms, so when the at-rest pass misses
        text_input but the cached trigger resolves, the trigger is clicked
        (cached selector, not exploration), the composer-scoped roles are
        re-probed, and Escape closes the composer again. Nothing is typed.
        """
        report: Dict[str, Any] = {}
        for role, selector in anchors.items():
            if not selector:
                report[role] = {"cached": False, "found": False}
                continue
            report[role] = await self._probe_role(role, selector)
            self._step(f"verify:{role}", report[role]["found"],
                       selector[:80])
        missing = [r for r, v in report.items()
                   if v.get("cached") and not v.get("found")]
        if "text_input" in missing and anchors.get("post_box_trigger"):
            await self._verify_with_composer(anchors, report)
        return report

    async def _verify_with_composer(self, anchors: Dict[str, Optional[str]],
                                    report: Dict[str, Any]) -> None:
        trigger = anchors["post_box_trigger"]
        if not await self.cdp.click(trigger):
            self._step("verify:composer_open", False, trigger[:80])
            return
        textbox = anchors.get("text_input") or ""
        opened = False
        for _ in range(8):
            await asyncio.sleep(1.0)
            probe = await self._probe_role("text_input", textbox)
            if probe["found"]:
                opened = True
                report["text_input"] = probe
                break
        self._step("verify:composer_open", opened, trigger[:80])
        if opened:
            for role in ("media_upload_btn", "submit_button"):
                selector = anchors.get(role) or ""
                if selector and not report[role]["found"]:
                    report[role] = await self._probe_role(role, selector)
                    self._step(f"verify:{role}", report[role]["found"],
                               selector[:80])
        try:
            await self.cdp.press_key("Escape")
        except Exception as exc:
            logger.warning("could not close composer with Escape: %s", exc)

    async def run_flow(self, anchors: Dict[str, Optional[str]],
                       text: str = "", media: str = "",
                       publish: bool = False,
                       policy: Any = None) -> Dict[str, Any]:
        """Open the cached composer, type, optionally attach and publish."""
        trigger = anchors.get("post_box_trigger") or ""
        textbox = anchors.get("text_input") or ""
        if not trigger or not textbox:
            self._step("anchors", False,
                       "post_box_trigger/text_input missing from cache")
            return {"ok": False, "reason": "anchor_missing"}

        if not await self.cdp.click(trigger):
            self._step("open_composer", False, trigger[:80])
            return {"ok": False, "reason": "composer_trigger_failed"}
        if not await self.cdp.wait_for_selector(textbox, timeout_sec=10.0):
            self._step("composer_ready", False, textbox[:80])
            return {"ok": False, "reason": "textbox_not_ready"}
        self._step("open_composer", True, trigger[:80])

        if text:
            if not await self.cdp.type_text(textbox, text):
                self._step("type", False, textbox[:80])
                return {"ok": False, "reason": "type_failed"}
            self._step("type", True, f"{len(text)} chars")

        if media:
            upload = anchors.get("media_upload_btn") or ""
            if not upload:
                self._step("attach", False, "media_upload_btn missing")
                return {"ok": False, "reason": "media_anchor_missing"}
            ok = await self.cdp.set_file_input_files(upload, [media])
            self._step("attach", bool(ok), media)
            if not ok:
                return {"ok": False, "reason": "attach_failed"}

        if not publish:
            return {"ok": True}

        decision = None
        if policy is not None and not policy.dry_run:
            from core.policy import action_fingerprint
            decision = policy.decide(
                "POST", step_id=1, target=platform,
                content_hash=action_fingerprint({"text": text, "media": media}))
        if decision is None or decision.decision != "ALLOW":
            reason = decision.reason if decision else "no policy supplied"
            self._step("publish", False, f"policy: {reason}")
            return {"ok": False, "reason": f"policy_denied:{reason}"}
        submit = anchors.get("submit_button") or ""
        if not submit:
            self._step("publish", False, "submit_button missing")
            return {"ok": False, "reason": "submit_anchor_missing"}
        ok = await self.cdp.click(submit)
        self._step("publish", bool(ok), submit[:80])
        return {"ok": bool(ok)}


async def run(platform: str, text: str = "", media: str = "",
              publish: bool = False, list_only: bool = False,
              cache_path: Path = DEFAULT_CACHE_PATH,
              status_path: Path = STATUS_PATH) -> Dict[str, Any]:
    """Driver used by main(). Returns the structured result."""
    cache = AnchorCache(Path(cache_path))
    anchors = load_cached_anchors(cache, platform)
    status = load_status(Path(status_path))
    platform_status = status.get(platform) or {}

    if list_only:
        return {
            "mode": "list",
            "platform": platform,
            "auth_status": platform_status.get("auth_status", "UNKNOWN"),
            "anchors": {r: {"selector": s} for r, s in anchors.items()},
            "ok": True,
        }

    if platform not in PLATFORMS:
        return {"mode": "verify", "platform": platform, "ok": False,
                "reason": f"unknown platform {platform!r}"}

    target = attach_tab(platform)
    if target is None:
        logger.error("No reusable page tab for %s; the runner never opens "
                     "tabs — run the audit or main.py once first", platform)
        return {"mode": "verify", "platform": platform, "ok": False,
                "reason": "no_reusable_tab"}

    cdp = CDPEngine()
    if not await cdp.connect(target=target):
        return {"mode": "verify", "platform": platform, "ok": False,
                "reason": "cdp_attach_failed"}
    try:
        # Navigate the reused tab when it is not already on the platform.
        domain = DOMAINS[platform]
        url = await cdp.get_page_url()
        if domain not in str(url):
            if not await cdp.navigate(PLATFORMS[platform], wait_sec=2.0,
                                      load_timeout=45.0):
                return {"mode": "verify", "platform": platform, "ok": False,
                        "reason": "navigation_failed"}
            # Give the SPA a beat to hydrate header chrome (search box)
            # before any anchor is resolved.
            await asyncio.sleep(1.5)
        auth = await cdp.eval_js(build_auth_probe_js(platform),
                                 timeout_sec=10.0)
        auth_status = (auth or {}).get("status", "UNKNOWN") \
            if isinstance(auth, dict) else "UNKNOWN"
        if auth_status != "AUTHENTICATED":
            logger.error("%s session is %s — run: python -m core.audit",
                         platform, auth_status)
            return {"mode": "verify", "platform": platform, "ok": False,
                    "reason": f"not_authenticated:{auth_status}"}

        runner = CachedRunner(cdp, cache, platform)
        if text or media or publish:
            policy = None
            if publish:
                from core.control_loader import load_browserclaw_control
                from core.policy import (
                    DEFAULT_APPROVALS_PATH, DEFAULT_KILL_SWITCH_PATH,
                    policy_from_control,
                )
                try:
                    control = load_browserclaw_control()
                except ValueError as exc:
                    self._step("publish", False, f"control file: {exc}")
                    return {"ok": False, "reason": "policy_denied:control_unreadable"}
                if bool((control.get("social_settings", {}) or {}).get("dry_run", True)):
                    self._step("publish", False, "control file dry_run=true")
                    return {"ok": False, "reason": "policy_denied:dry_run"}
                policy = policy_from_control(
                    control, kill_switch_path=DEFAULT_KILL_SWITCH_PATH,
                    approvals_path=DEFAULT_APPROVALS_PATH)
            flow_ok = await runner.run_flow(
                anchors, text=text, media=media, publish=publish,
                policy=policy)
            return {
                "mode": "publish" if publish else "type",
                "platform": platform,
                "ok": bool(flow_ok.get("ok")),
                "reason": flow_ok.get("reason", ""),
                "steps": runner.steps,
            }
        report = await runner.verify(anchors)
        missing = [r for r, v in report.items()
                   if v.get("cached") and not v.get("found")]
        return {
            "mode": "verify",
            "platform": platform,
            "ok": not missing,
            "anchors": report,
            "missing": missing,
            "steps": runner.steps,
        }
    finally:
        await cdp.close()


def _exit_code(result: Dict[str, Any]) -> int:
    if result.get("ok"):
        return EXIT_OK
    reason = str(result.get("reason", ""))
    if reason == "no_reusable_tab":
        return EXIT_NO_TAB
    if reason.startswith("not_authenticated"):
        return EXIT_NOT_AUTHENTICATED
    if reason.startswith("policy_denied"):
        return EXIT_POLICY_DENIED
    if "anchor" in reason:
        return EXIT_ANCHOR_MISSING
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m core.runner",
        description="Execute a platform flow from cached anchors only. "
                    "No exploration, no new tabs.")
    parser.add_argument("--platform", default="facebook",
                        choices=sorted(PLATFORMS.keys()))
    parser.add_argument("--list", action="store_true",
                        help="Show cached anchors and status; no browser")
    parser.add_argument("--type", default="", dest="text",
                        help="Text to type into the cached composer")
    parser.add_argument("--media", default="",
                        help="Image path to assign to the cached file input")
    parser.add_argument("--publish", action="store_true",
                        help="Click the cached submit button (policy-gated)")
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--status-path", default=str(STATUS_PATH))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    result = asyncio.run(run(
        platform=args.platform, text=args.text, media=args.media,
        publish=args.publish, list_only=args.list,
        cache_path=Path(args.cache_path),
        status_path=Path(args.status_path),
    ))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return _exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
