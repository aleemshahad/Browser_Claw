"""NEXUS — Multi-Platform Social UI Exploration & Reward Training loop.

ATTACHES TO THE EXISTING CHROME ON PORT 9222 (via ChromeManager attach-first),
then for each platform in facebook / x / linkedin:

    navigate -> observe -> scan compose anchors (SeleniumWorker +
    element_detector) -> trial actions (scroll into view / focus / hover /
    click) -> verify composer modal opened -> RewardEngine reward ->
    persist (state, action, reward, next_state) tuples to
    results/decisions/*.jsonl + experience memory -> persist discovered
    selectors / ARIA / relative coordinate maps into
    results/discovered_ui_anchors.json.

Rewards follow the directive:
  +1.0  valid composer/modal successfully detected and opened (TERMINAL)
  -0.2  stale element, timeout, or unclickable target

NON-DESTRUCTIVE ONLY: the agent never types text and never submits /
schedules a post. It opens the composer, records anchors, then closes the
modal with Escape. Clicking is restricted to compose TRIGGER / EDITOR
targets; publish / schedule candidates are discovered and cached but flagged
`no_click: true`.

Run:
    python scripts/social_ui_explorer.py              # one pass, all platforms
    python scripts/social_ui_explorer.py --passes 5
    python scripts/social_ui_explorer.py --platforms facebook x
"""

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from v07.browser.adapter import ActionContext, ActionResult, BrowserState
from v07.brain.state_encoder import StateEncoder
from v07.browser.element_detector import ElementDetector, ElementEvidence
from v07.environment.reward_engine import RewardEngine
from v07.environment.transition import Transition
from v07.memory.decision_log import DecisionLog
from v07.memory.experience import Experience
from v07.memory.replay_memory import ReplayMemory

PLATFORMS: Dict[str, Dict[str, Any]] = {
    "facebook": {
        "url": "https://web.facebook.com",
        "triggers": ["what's on your mind", "start a post", "create post",
                     "create a post", "write something", "write a post"],
    },
    "x": {
        "url": "https://x.com",
        "triggers": ["start a post", "start a new post", "what's happening",
                     "post something", "create post", "write a post", "new post"],
    },
    "linkedin": {
        "url": "https://www.linkedin.com/feed/",
        "triggers": ["start a post", "post something", "share an update",
                     "create a post", "write something"],
    },
}

PUBLISH_WORDS = ("post", "publish", "schedule", "send", "share now",
                 "post now", "tweet", "create")
SCHEDULE_WORDS = ("schedule", "calendar", "later", "timing")
MEDIA_WORDS = ("photo", "video", "image", "media", "camera", "gallery",
               "attachment")
MODAL_ARIA = ("write something", "what's happening", "what's on your mind",
              "share an update", "create post", "start a post")
LOGIN_MARKERS = ("log in", "sign in", "create an account", "password",
                 "forgot password")

ACTION_NAMES = {0: "WAIT", 1: "SEARCH_TRIGGER", 2: "SCROLL_INTO_VIEW",
                3: "FOCUS", 4: "CLICK_OPEN", 5: "HOVER"}

DIRECTIVE_REWARD = {"composer_opened": 1.0, "failed": -0.2}

# ---------------------------------------------------------------------------
# Embedded scan: finds compose-relevant anchors (selector + coords) in one JS
# pass. Trigger keywords are injected per platform.
# ---------------------------------------------------------------------------

_SCAN_TEMPLATE = r"""
var MIN_TXT = __TRIGGERS__;
var PUB_W = ["post","publish","schedule","send","share now","post now","tweet","create"];
var SCH_W = ["schedule","calendar","later","timing"];
var MED_W = ["photo","video","image","media","camera","gallery","attachment"];
function cls(el){ return (el.className && typeof el.className==="string")
    ? el.className.split(/\s+/) : []; }
var sel = 'button,a,input,select,textarea,[role="button"],[role="tab"],'+
          '[role="textbox"],[role="menuitem"],[contenteditable="true"],'+
          '[contenteditable="True"],[data-testid]';
var els = document.querySelectorAll(sel);
var vw = window.innerWidth, vh = window.innerHeight;
var out = [], seen = new Set();
for (var i=0; i<els.length; i++) {
  var el = els[i];
  if (seen.has(el)) continue; seen.add(el);
  var text = (el.innerText || el.value || "").replace(/\s+/g," ").trim();
  var aria = (el.getAttribute("aria-label")||"").replace(/\s+/g," ").trim();
  var ph = (el.getAttribute("placeholder")||"").trim();
  var name = (el.getAttribute("name")||"").trim();
  var tid = (el.getAttribute("data-testid")||"").trim();
  var title = (el.getAttribute("title")||"").trim();
  var tag = (el.tagName||"").toLowerCase();
  var dt = ((el.getAttribute("aria-label")||"")+" "+(el.getAttribute("name")||"")+" "+
            (el.getAttribute("data-testid")||"")+" "+(el.getAttribute("placeholder")||"")+" "+
            (el.getAttribute("title")||"")+" "+(el.innerText||"")).toLowerCase();
  var ce = (el.getAttribute("contenteditable")||"").toLowerCase();
  var isEditor = (tag==="textarea") || ce==="true";
  if (dt.indexOf("profile")!==-1 && dt.indexOf("post")===-1) continue;
  if (!text && !aria && !ph && !name && !tid && !title && !isEditor) continue;
  var trig = false;
  if (MIN_TXT && MIN_TXT.length) {
    for (var t=0; t<MIN_TXT.length; t++) { if (dt.indexOf(MIN_TXT[t])!==-1){ trig=true; break; } }
  }
  var pub=false, sch=false, med=false;
  for (var q=0;q<PUB_W.length;q++){ if (dt.indexOf(PUB_W[q])!==-1){pub=true;break;} }
  for (var q2=0;q2<SCH_W.length;q2++){ if (dt.indexOf(SCH_W[q2])!==-1){sch=true;break;} }
  for (var q3=0;q3<MED_W.length;q3++){ if (dt.indexOf(MED_W[q3])!==-1){med=true;break;} }
  var rect = el.getBoundingClientRect();
  var cs = el.ownerDocument.defaultView.getComputedStyle(el);
  var shown = rect.width>0 && rect.height>0 && cs.display!=="none" && cs.visibility!=="hidden";
  var inside = rect.top>=0 && rect.left>=0 && rect.bottom<=vh && rect.right<=vw;
  var blocked = false;
  if (shown && inside) {
    var cx = rect.left + Math.max(1, rect.width/2);
    var cy = rect.top + Math.max(1, rect.height/2);
    var topEl = el.ownerDocument.elementFromPoint(cx, cy);
    if (topEl && topEl!==el && !el.contains(topEl)) blocked = true;
  }
  var visible = shown && inside && !blocked;
  var clickable = shown && cs.pointerEvents!=="none" &&
                  el.getAttribute("aria-disabled")!=="true" &&
                  el.disabled!==true && !blocked;
  var role = el.getAttribute("role")||"";
  var tagOut = isEditor ? (tag==="textarea" ? "textarea" : "editor") : tag;
  var elSel = null, hit = false;
  var attrs = ["aria-label","data-testid","name","placeholder","id","title"];
  for (var k=0; k<attrs.length; k++) {
    var av = el.getAttribute(attrs[k]);
    if (av && /^[A-Za-z0-9 _\-.:'"]+$/.test(av)) {
      elSel = "["+attrs[k]+"=\""+av.replace(/["\\]/g,"\\$&")+"\"]";
      hit = true; break;
    }
  }
  if (!hit && cls(el).length>0) elSel = tagOut+"."+cls(el).slice(0,2).join(".");
  out.push({
    tag: tagOut, role: role, text: text.substring(0,120), aria: aria.substring(0,120),
    placeholder: ph.substring(0,80), name: name.substring(0,80),
    testid: tid.substring(0,80),
    visible: visible, clickable: clickable, blocked: blocked, inView: inside,
    isEditor: isEditor, isTrigger: trig, isPublish: pub, isSchedule: sch, isMedia: med,
    x: Math.round(rect.left + rect.width/2), y: Math.round(rect.top + rect.height/2),
    relX: vw>0 ? +((rect.left+rect.width/2)/vw).toFixed(4) : 0,
    relY: vh>0 ? +((rect.top+rect.height/2)/vh).toFixed(4) : 0,
    w: Math.round(rect.width), h: Math.round(rect.height),
    selector: elSel
  });
}
return {count: out.length, vw: vw, vh: vh, candidates: out};
"""

MODAL_JS = r"""
var hits = [];
var dlg = document.querySelectorAll('[role="dialog"],[role="alertdialog"],[aria-modal="true"]');
for (var i=0;i<dlg.length;i++){
  var d = dlg[i];
  hits.push({kind:"dialog", text:(d.innerText||"").replace(/\s+/g," ").substring(0,200)});
}
var ae = document.activeElement;
if (ae){
  var tag = (ae.tagName||"").toLowerCase();
  if (tag==="textarea"){ hits.push({kind:"focused-textarea", text:(ae.value||"").substring(0,80)}); }
  else if ((ae.getAttribute("contenteditable")||"").toLowerCase()==="true"){
    hits.push({kind:"focused-editor", text:(ae.innerText||"").substring(0,80)});
  } else if ((ae.getAttribute("role")||"")==="textbox"){
    hits.push({kind:"focused-role-textbox", text:(ae.getAttribute("aria-label")||"").substring(0,80)});
  }
}
return hits;
"""

MAX_COUNT = 20
MAX_RETRIES = 10
MAX_TIME = 60.0
MAX_CONSEC = 8


# ---------------------------------------------------------------------------
# Selenium bridge for ElementDetector (run_js/ele protocol adapted to Selenium)
# ---------------------------------------------------------------------------

class SelPageBridge:
    """Duck-type the DrissionPage page object enough for ElementDetector.

    ElementDetector.scan() only needs page.run_js(js) -> dict. pin/ele are
    not exercised by this explorer (staleness is measured from coordinates).
    """

    def __init__(self, worker):
        self._worker = worker

    def run_js(self, js: str):
        return self._worker.manager.execute_js(js)

    def ele(self, _selector, _index=None):
        return None

    def eles(self, *_args, **_kwargs):
        return []


# ---------------------------------------------------------------------------
# JSON/persistence safety
# ---------------------------------------------------------------------------

def _json(obj: Any) -> Any:
    def _c(v):
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, bytes):
            return v.decode("utf-8", "replace")
        raise TypeError(f"not JSON serializable: {type(v)}")
    return json.loads(json.dumps(obj, default=_c))


def _load_json(path: Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


# ---------------------------------------------------------------------------
# Reward engine helper — runs the auditable engine, then applies the
# directive's exact reward scale (+1.0 open / -0.2 fail) as an override
# that keeps the breakdown summing to the recorded reward.
# ---------------------------------------------------------------------------

def _compute_reward(engine: RewardEngine, step: int, state, action_index: int,
                    exec_status: ActionResult, goal_met: bool,
                    next_state, reason: str, evidence: dict) -> Transition:
    transition = Transition(
        step=step,
        state=state,
        action_index=action_index,
        action_name=ACTION_NAMES.get(action_index, "UNKNOWN"),
        q_values={},
        reward=0.0,
        next_state=next_state,
        terminal=True,
        success=bool(goal_met),
        evidence={"execution_status": exec_status.name,
                  "execution_message": str(reason),
                  "goal_reason": str(reason)},
    )
    verification = VerificationResult(
        status=(VerificationStatus.GOAL_ACHIEVED if goal_met
                else VerificationStatus.GOAL_NOT_ACHIEVED),
        goal_met=goal_met,
        details={"reason": str(reason)},
    )
    engine.compute(transition, verification, is_terminal=True,
                   task_success=goal_met, step_number=step, max_steps=step)
    engine_value = float(transition.reward)

    if goal_met:
        directive = DIRECTIVE_REWARD["composer_opened"]
        breakdown = {"step_penalty": 0.0, "task_complete": directive}
    else:
        directive = DIRECTIVE_REWARD["failed"]
        breakdown = {"step_penalty": 0.0, "failed": directive}

    transition.reward = directive
    transition.reward_breakdown = breakdown
    engine.total_reward += directive - engine_value
    transition.evidence.update(evidence)
    return transition


from v07.browser.adapter import VerificationResult, VerificationStatus  # noqa: E402


# ---------------------------------------------------------------------------
# Element / anchor helpers
# ---------------------------------------------------------------------------

def _element_at(driver, anchor: Optional[dict]):
    if not anchor:
        return None
    try:
        return driver.execute_script(
            "return document.elementFromPoint(arguments[0], arguments[1]);",
            int(anchor.get("x", 0)), int(anchor.get("y", 0)))
    except Exception:
        return None


def _scroll_into_view(driver, element) -> bool:
    try:
        driver.execute_script(
            "arguments[0].scrollIntoView({block:'center',inline:'center'});"
            "window.scrollBy(0,-80);", element)
        return True
    except Exception:
        return False


def _hover_js(driver, element) -> bool:
    try:
        driver.execute_script(
            "var el=arguments[0];"
            "['pointerover','pointerenter','mouseover','mouseenter'].forEach("
            "function(t){el.dispatchEvent(new MouseEvent(t,{bubbles:true,cancelable:true,view:window}));});",
            element)
        return True
    except Exception:
        return False


def _focus_js(driver, element) -> bool:
    try:
        driver.execute_script("arguments[0].focus(); return true;", element)
        return True
    except Exception:
        return False


def _click_js(driver, element) -> bool:
    try:
        driver.execute_script("arguments[0].click();", element)
        return True
    except Exception:
        return False


def _detect_modal(driver, platform: str) -> Tuple[bool, Dict[str, str]]:
    hits = driver.execute_script(MODAL_JS) or []
    result: Dict[str, str] = {}
    for h in hits:
        result[str(h.get("kind"))] = str(h.get("text", ""))
    if result:
        return True, result
    try:
        text = driver.execute_script("var b=document.body;return b?b.innerText:'';") or ""
    except Exception:
        text = ""
    low = text.lower()
    for marker in MODAL_ARIA:
        if marker in low:
            return True, {"text-match": marker}
    return False, {}


def _close_modal_esc(driver) -> bool:
    try:
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.keys import Keys
        ActionChains(driver).send_keys(Keys.ESCAPE).perform()
        return True
    except Exception:
        return False


def _flatten(c: dict) -> dict:
    d = dict(c or {})
    for key in ("selector", "tag", "role", "testid", "placeholder", "name",
                "aria", "text"):
        d.setdefault(key, "")
    for key in ("isPublish", "isSchedule", "isMedia", "isTrigger", "isEditor",
                "visible", "clickable", "blocked", "inView"):
        d[key] = bool(d.get(key))
    for key in ("x", "y", "w", "h"):
        d[key] = int(d.get(key) or 0)
    for key in ("relX", "relY"):
        try:
            d[key] = float(d.get(key) or 0.0)
        except (TypeError, ValueError):
            d[key] = 0.0
    return d


def _pick_target(cands: List[dict]) -> Optional[dict]:
    """Choose a compose TRIGGER/EDITOR candidate. Never returns publish/schedule."""
    triggers = [c for c in cands if c["isTrigger"] and not c["isPublish"]
                and not c["isSchedule"] and c.get("selector")]
    if triggers:
        return triggers[0]
    editors = [c for c in cands if (c["isEditor"] or c["tag"] in ("textarea", "editor"))
               and not c["isPublish"] and not c["isSchedule"] and c.get("selector")]
    if editors:
        return editors[0]
    any_trig = [c for c in cands if c["isTrigger"] and not c["isPublish"]
                and not c["isSchedule"]]
    return any_trig[0] if any_trig else None


def _record_anchor(registry: dict, platform: str, kind: str, c: dict) -> None:
    c = _flatten(c)
    if not c.get("selector"):
        return
    kind_key = {"trigger": "compose_trigger",
                "schedule": "schedule_publish",
                "media": "media_upload"}.get(kind, "compose_trigger")
    entry = {
        "selector": c["selector"],
        "by": "css selector",
        "tag": c.get("tag"),
        "aria": c.get("aria", ""),
        "text": c.get("text", ""),
        "testid": c.get("testid", ""),
        "visible": c.get("visible"),
        "clickable": c.get("clickable"),
        "no_click": bool(c.get("isPublish") or c.get("isSchedule")),
        "coordinates": {"x": c.get("x"), "y": c.get("y"),
                        "w": c.get("w"), "h": c.get("h")},
        "relative_coords": {"relX": c.get("relX"), "relY": c.get("relY")},
        "discovered_at": datetime.now(timezone.utc).isoformat(),
    }
    anchors = registry.setdefault(platform, {}).setdefault("anchors", [])
    if not any(a.get("selector") == entry["selector"] for a in anchors):
        anchors.append(entry)


# ---------------------------------------------------------------------------
# Discovery: full anchor scan + per-trigger ElementDetector probe
# ---------------------------------------------------------------------------

def _scan_anchors(driver, spec: dict) -> Tuple[List[dict], dict]:
    js = _SCAN_TEMPLATE.replace("__TRIGGERS__", json.dumps([t.lower() for t in spec["triggers"]]))
    raw = driver.execute_js(js) or {}
    return [_flatten(c) for c in (raw.get("candidates") or [])], raw


def _probe_detector(detector: ElementDetector, spec: dict) -> Tuple[ElementEvidence, ActionContext, List[Tuple[str, ElementEvidence]]]:
    """Run element_detector.scan() for each platform trigger phrase and keep
    the strongest evidence (the real ElementDetector integration point)."""
    probes: List[Tuple[str, ElementEvidence]] = []
    best: Optional[Tuple[str, ElementEvidence]] = None
    for trig in spec["triggers"]:
        ev = detector.scan(target_text=trig, target_aria="", target_tag="")
        probes.append((trig, ev))
        score = max(ev.text_similarity, ev.aria_similarity)
        if ev.candidate_count > 0 and (best is None or score > max(best[1].text_similarity, best[1].aria_similarity)):
            best = (trig, ev)
    context = ActionContext(target_text=(best[0] if best else (spec["triggers"][0] if spec["triggers"] else "")),
                            target_aria_label="", target_selector="", target_tag="", timeout_sec=8.0)
    evidence = best[1] if best else ElementEvidence()
    return evidence, context, probes


# ---------------------------------------------------------------------------
# State encoding (frozen 13-feature vector)
# ---------------------------------------------------------------------------

def _build_browser_state(obs: dict, evidence: ElementEvidence) -> BrowserState:
    st = BrowserState()
    st.url = str(obs.get("url") or "")
    st.title = str(obs.get("title") or "")
    st.page_loaded = bool(obs.get("page_loaded"))
    st.element_visible = bool(evidence.element_visible)
    st.element_exists = bool(evidence.element_exists)
    st.element_clickable = bool(evidence.element_clickable)
    st.element_count = int(evidence.candidate_count)
    st.stale_error_occurred = bool(obs.get("stale_error") or evidence.stale_error)
    st.page_changed = bool(obs.get("page_changed"))
    st.not_clickable = bool(evidence.not_clickable)
    st.scroll_position = float(obs.get("scroll_position") or 0.0)
    return st


def _encode(encoder: StateEncoder, obs: dict, evidence: ElementEvidence,
            context: ActionContext, retry: int, elapsed: float, failures: int) -> np.ndarray:
    st = _build_browser_state(obs, evidence)
    st.retry_count = float(retry)
    st.time_elapsed = float(elapsed)
    st.consecutive_failures = float(failures)
    return encoder.encode(st, evidence, context)


# ---------------------------------------------------------------------------
# Action execution (real browser, non-destructive)
# ---------------------------------------------------------------------------

def _execute_action(driver, platform: str, action_index: int,
                    target: Optional[dict]) -> Tuple[ActionResult, bool, str]:
    if action_index == 1:  # SEARCH_TRIGGER — discovery already ran
        return ActionResult.SUCCESS, False, "compose anchor recorded"

    if action_index == 2:  # SCROLL_INTO_VIEW
        el = _element_at(driver, target)
        if el is None:
            return ActionResult.FAILURE, False, "stale target: not at recorded coordinates"
        if _scroll_into_view(driver, el):
            time.sleep(0.4)
            return ActionResult.SUCCESS, False, "scrolled compose anchor into view"
        return ActionResult.FAILURE, False, "scroll failed / unclickable target"

    if action_index == 3:  # FOCUS
        el = _element_at(driver, target)
        if el is None:
            return ActionResult.FAILURE, False, "stale target on focus"
        return ((ActionResult.SUCCESS, False, "compose trigger focused")
                if _focus_js(driver, el)
                else (ActionResult.FAILURE, False, "focus failed / unclickable target"))

    if action_index == 5:  # HOVER
        el = _element_at(driver, target)
        if el is None:
            return ActionResult.FAILURE, False, "stale target on hover"
        return ((ActionResult.SUCCESS, False, "hovered compose trigger")
                if _hover_js(driver, el)
                else (ActionResult.FAILURE, False, "hover failed / unclickable target"))

    if action_index == 4:  # CLICK_OPEN — open compose modal only
        if target is None:
            return ActionResult.FAILURE, False, "no clickable compose trigger (stale/unclickable)"
        if target.get("isPublish") or target.get("isSchedule"):
            return ActionResult.FAILURE, False, "publish/schedule anchor blocked by no-click policy"
        pre_open, _pre_hits = _detect_modal(driver, platform)
        if pre_open:
            _close_modal_esc(driver)
            time.sleep(0.6)
        el = _element_at(driver, target)
        if el is None:
            return ActionResult.FAILURE, False, "stale element: anchor coordinates no longer resolve"
        clicked = _click_js(driver, el)
        time.sleep(1.4)
        modal_open, hits = _detect_modal(driver, platform)
        if modal_open:
            return ActionResult.SUCCESS, True, f"composer modal opened: {list(hits.keys())}"
        if not clicked:
            return ActionResult.FAILURE, False, "click failed / unclickable target"
        return ActionResult.SUCCESS, False, "click executed but no composer modal detected"

    return ActionResult.SUCCESS, False, "wait"


# ---------------------------------------------------------------------------
# Experience / persistence helpers
# ---------------------------------------------------------------------------

def _to_experience(t: Transition, task_id: str) -> Experience:
    return Experience(
        task_id=task_id,
        step=t.step,
        state=t.state,
        action_index=t.action_index,
        action_name=t.action_name,
        q_values=t.q_values,
        reward=t.reward,
        next_state=t.next_state,
        terminal=t.terminal,
        success=t.success,
        outcome=t.evidence.get("outcome", ""),
        latencies_ms={"observe": round(t.latency_observe_ms, 3),
                      "encode": round(t.latency_encode_ms, 3),
                      "decide": round(t.latency_decide_ms, 3),
                      "execute": round(t.latency_execute_ms, 3)},
        feature_breakdown=t.evidence.get("feature_breakdown", {}),
    )


def save_registry(registry: dict, registry_path: Path) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    try:
        from workers.anchor_cache import UiAnchorCache
        cache_path = Path("config/ui_anchors_cache.json")
        if cache_path.exists():
            cache = UiAnchorCache(cache_path)
            for plat, data in registry.items():
                if plat == "_meta":
                    continue
                for anchor in data.get("anchors", []):
                    if anchor.get("no_click"):
                        continue
                    cache.replace(plat, "compose_trigger",
                                  anchor.get("selector", ""), "css selector")
    except Exception as exc:
        print(f"  [cache] anchor cache update skipped: {exc}")


# ---------------------------------------------------------------------------
# One platform episode
# ---------------------------------------------------------------------------

def _run_episode(worker, detector, encoder: StateEncoder, platform: str,
                 spec: dict, task_id: str, args, decision_log: DecisionLog,
                 memory: ReplayMemory, engine: RewardEngine, registry: dict
                 ) -> dict:
    nav = worker.navigate(spec["url"])
    if not nav.get("ok"):
        err = nav.get("error", "navigation failed")
        print(f"  [nav] {platform}: FAILED -> {err}")
        return {"task_id": task_id, "steps": 0, "reward": 0.0, "outcome": "NAV_FAIL"}
    print(f"  [nav] {platform}: {nav.get('url')}")

    driver = worker.manager.get_driver()
    obs = worker.observe()
    body = (obs.get("visible_text") or "").lower()
    if any(m in body for m in LOGIN_MARKERS):
        print(f"  [blocked] {platform}: login/consent wall present — composer unreachable")
        return {"task_id": task_id, "steps": 0, "reward": 0.0, "outcome": "LOGIN_WALL"}

    # ---- discovery ----
    cands, _raw = _scan_anchors(driver, spec)
    evidence, context, _probes = _probe_detector(detector, spec)

    publish = [c for c in cands if c["isPublish"] or c["isSchedule"]]
    media = [c for c in cands if c["isMedia"]]
    target = _pick_target(cands)
    for c in publish[:3]:
        _record_anchor(registry, platform, "schedule", c)
    for c in media[:3]:
        _record_anchor(registry, platform, "media", c)
    if target is not None:
        _record_anchor(registry, platform, "trigger", target)

    print(f"  [scan] {platform}: {len(cands)} candidates | publish/schedule="
          f"{len(publish)} media={len(media)} | target="
          f"{(target or {}).get('selector') or 'NONE'}"
          + (f" visible={target.get('visible')} clickable={target.get('clickable')}"
             if target else ""))

    # ---- RL loop ----
    max_steps = max(2, int(args.max_steps))
    ep_start = time.time()
    reward_total = 0.0
    outcome = "MAX_STEPS"
    last_action = 0
    goal_met = False

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        obs = worker.observe()
        state_vec = _encode(encoder, obs, evidence, context,
                            retry=step - 1, elapsed=time.time() - ep_start,
                            failures=0)
        lat_observe = (time.perf_counter() - t0) * 1000.0

        # ---- decide (guided exploration policy) ----
        if step == 1:
            action_index = 1  # SEARCH_TRIGGER
        elif target is None:
            action_index = 0  # WAIT (nothing to act on)
        elif not (target.get("visible") and target.get("inView")):
            action_index = 2  # SCROLL_INTO_VIEW
        else:
            action_index = 4  # CLICK_OPEN

        # ---- execute + verify ----
        t1 = time.perf_counter()
        exec_status, goal_met, reason = _execute_action(driver, platform,
                                                        action_index, target)
        lat_exec = (time.perf_counter() - t1) * 1000.0

        time.sleep(max(0.4, float(args.gap_sec)))
        obs2 = worker.observe()
        post_evidence, _post_ctx, _ = _probe_detector(detector, spec)
        if goal_met:
            post_evidence.element_visible = True
            post_evidence.element_exists = True
        next_vec = _encode(encoder, obs2, post_evidence, context,
                           retry=step, elapsed=time.time() - ep_start,
                           failures=0)

        # ---- reward ----
        transition = _compute_reward(
            engine, step, state_vec, action_index, exec_status, goal_met,
            next_vec, reason,
            evidence={"task_id": task_id, "platform": platform,
                      "selector": (target or {}).get("selector"),
                      "coordinates": ({"x": target.get("x"), "y": target.get("y")}
                                      if target else None),
                      "outcome": "GOAL-MET" if goal_met else "failed"})
        transition.latency_observe_ms = lat_observe
        transition.latency_execute_ms = lat_exec
        transition.evidence["feature_breakdown"] = {
            n: round(float(v), 4)
            for n, v in zip(["text_similarity", "aria_similarity", "page_loaded",
                             "element_visible", "element_count", "stale_error",
                             "page_changed", "not_clickable", "scroll_position",
                             "retry_count", "time_elapsed",
                             "consecutive_failures", "element_type_match"],
                            np.asarray(next_vec).ravel())
        }
        memory.push(transition)
        decision_log.start()
        decision_log.write(_to_experience(transition, task_id))
        decision_log.finish()

        reward_total += transition.reward
        last_action = action_index
        print(f"  step {step:>2}  {ACTION_NAMES[action_index]:<15} "
              f"reward {transition.reward:+.3f}  terminal={transition.terminal} "
              f"success={transition.success}  [{reason}]")

        if goal_met:
            outcome = "COMPOSER_OPENED"
            if not args.keep_modal_open:
                _close_modal_esc(driver)
                time.sleep(0.5)
            break

    _ = last_action
    print(f"  [{platform}] episode reward {reward_total:+.3f} "
          f"in {step} steps -> {outcome}")
    return {"task_id": task_id, "steps": step, "reward": round(reward_total, 4),
            "outcome": outcome}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="NEXUS social UI explorer / reward trainer")
    ap.add_argument("--platforms", nargs="*", default=list(PLATFORMS),
                    help="platforms to explore (facebook x linkedin)")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--gap-sec", type=float, default=2.5,
                    help="settle wait between steps")
    ap.add_argument("--keep-modal-open", action="store_true",
                    help="do NOT press Escape after a successful open")
    args = ap.parse_args()

    from workers.selenium_worker import SeleniumWorker

    worker = SeleniumWorker(dry_run=False)
    browser = worker.ensure_browser()
    if not browser.get("ok"):
        print(f"[fatal] cannot reach Chrome on port 9222: {browser.get('error')}")
        return 1
    print(f"[browser] mode={browser.get('mode')} profile={browser.get('profile')}")

    detector = ElementDetector(SelPageBridge(worker))
    encoder = StateEncoder()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = BASE / "results" / "decisions" / f"social_explorer_{run_id}.jsonl"
    replay_path = BASE / "results" / "social_explorer_replay.jsonl"
    registry_path = BASE / "results" / "discovered_ui_anchors.json"
    summary_path = BASE / "results" / f"social_explorer_summary_{run_id}.json"

    decision_log = DecisionLog(str(log_path))
    memory = ReplayMemory(capacity=2000)
    engine = RewardEngine()

    registry = _load_json(registry_path, {
        "_meta": {"version": 1,
                  "description": "NEXUS discovered social UI anchors "
                                 "(selectors, ARIA, relative coordinate maps)",
                  "created": datetime.now(timezone.utc).isoformat()}})
    registry.setdefault("_meta", {})["last_run"] = datetime.now(timezone.utc).isoformat()

    episodes: List[dict] = []
    total_reward = 0.0
    total_steps = 0

    try:
        for pass_no in range(1, max(1, args.passes) + 1):
            for platform in args.platforms:
                if platform not in PLATFORMS:
                    print(f"[skip] unknown platform {platform}")
                    continue
                spec = PLATFORMS[platform]
                task_id = f"social_explore_{platform}_pass{pass_no}"
                print("-" * 78)
                print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] "
                      f"EPISODE {task_id} -> {spec['url']}")
                result = _run_episode(worker, detector, encoder, platform, spec,
                                      task_id, args, decision_log, memory,
                                      engine, registry)
                episodes.append(result)
                total_reward += float(result.get("reward", 0.0))
                total_steps += int(result.get("steps", 0))
                time.sleep(args.gap_sec)
    except KeyboardInterrupt:
        print("\n[interrupted]")
    except Exception:
        traceback.print_exc()
        print("\n[fatal] explorer crashed — persisting partial results")
    finally:
        worker.close()

    # ---- persist experience memory (state, action, reward, next_state) ----
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    with open(replay_path, "a", encoding="utf-8") as fh:
        for t in memory._data:
            fh.write(json.dumps(_json({
                "task_id": t.evidence.get("task_id", ""),
                "platform": t.evidence.get("platform", ""),
                "step": t.step,
                "state": np.asarray(t.state).ravel().tolist(),
                "action_index": t.action_index,
                "action_name": t.action_name,
                "reward": round(float(t.reward), 4),
                "reward_breakdown": t.reward_breakdown,
                "next_state": (np.asarray(t.next_state).ravel().tolist()
                               if t.next_state is not None else []),
                "terminal": bool(t.terminal),
                "success": bool(t.success),
                "selector": t.evidence.get("selector"),
                "coordinates": t.evidence.get("coordinates"),
            }), ensure_ascii=False) + "\n")

    save_registry(registry, registry_path)
    decision_log.finish()

    summary = _json({
        "run_id": run_id,
        "platforms": args.platforms,
        "passes": args.passes,
        "max_steps": args.max_steps,
        "episodes": episodes,
        "total_reward": round(total_reward, 4),
        "total_steps": total_steps,
        "registry_path": str(registry_path),
        "decision_log": str(log_path),
        "replay_memory": str(replay_path),
        "finished": datetime.now(timezone.utc).isoformat(),
    })
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    print("=" * 78)
    print("EPISODE SUMMARY")
    for e in episodes:
        print(f"  {e['task_id']:<34} steps={e['steps']:>2}  "
              f"reward={float(e['reward']):+.3f}  outcome={e['outcome']}")
    print(f"  TOTAL REWARD  {total_reward:+.3f} over {total_steps} steps "
          f"({len(episodes)} episodes)")
    print(f"  registry   -> {registry_path}")
    print(f"  decisions  -> {log_path}")
    print(f"  replay exp -> {replay_path}")
    print(f"  summary    -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
