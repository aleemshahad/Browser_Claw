"""Typed configuration schema and real-file read/write for the Control Panel.

Design rules, in priority order:

1. **No shadow config.** Every field below names a real file that the real BrowserClaw
   code already reads. There is no panel-private store and no database.
2. **No silent no-ops.** Every field declares the exact consumer that reads it
   (`consumer`) and whether that consumer is on the live v09 path (`live`), the
   legacy autopilot path (`legacy`), or is currently unread (`stored`). The UI
   renders that badge, so a toggle can never imply an effect it does not have.
3. **Writes are atomic and backup-safe.** A half-written JSON file would break
   `main.py`, so writes go to a sibling temp file and are moved into place.
4. **BOM-free output.** `main.py` reads `utf-8-sig` (tolerant), but
   `agent/role_manager.py`, `core/control_loader.py` and
   `core/config_helpers.py` read plain `utf-8` and would raise on a BOM.
5. **Unknown keys are preserved.** The panel edits the fields it knows about and
   leaves every other key in the file exactly as it found it, including the
   `_comment` documentation keys.
"""

import json
import logging
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

BASE = Path(__file__).resolve().parent.parent
logger = logging.getLogger("BrowserClaw.web.config")

BROWSERCLAW_CONTROL = BASE / "browserclaw_control.json"
PERSONA_FILE = BASE / "config" / "persona.json"
DEFAULT_CONFIG = BASE / "config" / "default_config.json"
STRATEGY_FILE = BASE / "config" / "strategy.json"

# status values, most-honest-first
LIVE = "live"        # read by main.py / browser.cdp_engine.py -> the v09 publisher
LEGACY = "legacy"    # read by agent/, autopilot/, mission/ -> not the v09 publisher
STORED = "stored"    # persisted for you, but NO code reads it yet

STATUS_TEXT = {
    LIVE: "LIVE — read on the v09 publishing path",
    LEGACY: "LEGACY — read by the role/autopilot path, not the v09 publisher",
    STORED: "STORED ONLY — persisted, but no code reads it yet",
}


class ConfigError(ValueError):
    """A rejected edit. Carries a field id so the UI can point at the input."""


# ---------------------------------------------------------------------------
# Field schema
# ---------------------------------------------------------------------------
# Every entry is a real key with a real consumer. Adding a field here with no
# consumer is how this panel starts lying, so `status` is mandatory.

def _f(fid, section, label, ftype, filename, path, default, consumer, status,
       help_text="", minimum=None, maximum=None, options=None, step=None):
    return {
        "id": fid,
        "section": section,
        "label": label,
        "type": ftype,
        "file": filename,
        "path": path,
        "default": default,
        "consumer": consumer,
        "status": status,
        "help": help_text,
        "min": minimum,
        "max": maximum,
        "options": options or [],
        "step": step,
    }


FIELDS: List[Dict[str, Any]] = [
    # -- CONFIG: general / automation ---------------------------------------
    _f("runtime.enabled", "config", "Automation enabled", "bool", "browserclaw_control",
       ["runtime", "enabled"], True, "main.py:run_cycle()", LIVE,
       "Master switch. When false the launcher logs and exits 0 without "
       "touching the browser."),
    _f("social_settings.dry_run", "config", "Dry run (no publishing)", "bool",
       "browserclaw_control", ["social_settings", "dry_run"], False,
       "main.py:821", LIVE,
       "ON = plan every step and take no browser action. This is the real "
       "v09 master switch for 'don't publish yet' - use it while you learn the "
       "flows. main.py:821"),
    _f("runtime.loop", "config", "Continuous loop mode", "bool", "browserclaw_control",
       ["runtime", "loop"], False, "main.py:1015", LIVE,
       "ON = repeat cycles on a timer until every platform task is COMPLETED, "
       "then enter standby. OFF = run exactly one pass and exit."),
    _f("runtime.standby_when_complete", "config", "Standby when all done", "bool",
       "browserclaw_control", ["runtime", "standby_when_complete"], True,
       "main.py:1020", LIVE,
       "Stop looping once the day's tasks are done instead of reposting every "
       "tick. Turning this off means BrowserClaw re-posts forever on the timer."),
    _f("runtime.mission_id", "config", "Mission ID", "text", "browserclaw_control",
       ["runtime", "mission_id"], "daily-social-cycle", "main.py:844", LIVE,
       "Task ledger namespace in results/tasks.json. Change it to start a "
       "fresh set of platform tasks."),
    _f("social_settings.platforms", "config", "Platforms", "list",
       "browserclaw_control", ["social_settings", "platforms"],
       ["facebook", "x", "linkedin"], "main.py:121 resolve_platforms()", LIVE,
       "Any platform key present in config/flows.json is valid. Leave empty to "
       "publish to every flow in the registry."),

    # -- CONFIG: browser ----------------------------------------------------
    _f("browser.port", "config", "CDP debugger port", "number", "browserclaw_control",
       ["browser", "port"], 9222, "browser/cdp_engine.py:71 configured_port()",
       LIVE, "Must match the --remote-debugging-port of the Chrome you already "
       "have running. BrowserClaw never launches Chrome.",
       minimum=1, maximum=65535, step=1),
    _f("browser.headed_ui", "config", "Headed UI", "bool", "browserclaw_control",
       ["browser", "headed_ui"], True, "(not read by any code)", STORED,
       "Documentation only in the current codebase. Kept so the file stays "
       "readable, but changing it has no effect today."),
    _f("browser.engine", "config", "Engine", "select", "browserclaw_control",
       ["browser", "engine"], "cdp_direct", "(not read by any code)", STORED,
       "v09 is CDP-only. Recorded for readability; the CDP engine is used "
       "regardless of this value.",
       options=["cdp_direct"]),

    # -- CONFIG: workers / paths -------------------------------------------
    _f("browser.chrome_profile_path", "config", "Chrome profile path", "text",
       "default_config", ["browser", "chrome_profile_path"],
       r"E:\Social_media_Automation\chrome_profile",
       "core/config_helpers.py:59 resolve_chrome_profile()", LEGACY,
       "Read by the Selenium/autopilot path only. The v09 CDP engine ignores "
       "this: it attaches to whatever listens on the port above. This path is "
       "what YOU pass to Chrome as --user-data-dir."),
    _f("runtime.tick_seconds", "config", "Cycle tick (seconds)", "number",
       "browserclaw_control", ["runtime", "tick_seconds"], 60, "main.py:1016", LIVE,
       "Pause between cycles in loop mode. Raise it to lower RAM/CPU pressure "
       "on low-end hardware.", minimum=5, maximum=3600, step=5),
    _f("runtime.post_cooldown_seconds", "config", "Post cooldown (seconds)",
       "number", "browserclaw_control", ["runtime", "post_cooldown_seconds"], 20,
       "main.py:824", LIVE,
       "Wait after a publish before touching the next platform.",
       minimum=0, maximum=600, step=1),
    _f("runtime.platform_cooldown_seconds", "config",
       "Platform cooldown (seconds)", "number", "browserclaw_control",
       ["runtime", "platform_cooldown_seconds"], 8, "main.py:825", LIVE,
       "Gap between platforms inside one cycle.",
       minimum=0, maximum=600, step=1),
    _f("runtime.cycle_timeout_seconds", "config", "Cycle deadline (seconds)",
       "number", "browserclaw_control", ["runtime", "cycle_timeout_seconds"], 600,
       "main.py:799", LIVE,
       "The hang guard. A cycle that exceeds this is aborted and reported "
       "instead of blocking the worker forever.", minimum=30, maximum=7200,
       step=30),
    _f("runtime.dry_run_default", "config", "Dry run by default", "bool",
       "default_config", ["runtime", "dry_run_default"], True,
       "(v09 reads browserclaw_control.social_settings.dry_run instead)", STORED,
       "Legacy default for the autopilot path. For the v09 publisher use "
       "'Dry run' below, which writes social_settings.dry_run."),

    # -- CONFIG: LLM / Groq -------------------------------------------------
    _f("runtime.groq_model", "config", "Groq model", "text", "default_config",
       ["runtime", "groq_model"], "llama-3.1-8b-instant",
       "agent/groq_advisor.py:10 (constructor default)", LEGACY,
       "The model id is currently hardcoded in GroqAdvisor's constructor; this "
       "value documents the intended model. The API key is NEVER stored here - "
       "it is read from the GROQ_API_KEY environment variable only."),
    _f("runtime.groq_api_key_env", "config", "Groq key env var name", "text",
       "browserclaw_control", ["runtime", "groq_api_key_env"], "GROQ_API_KEY",
       "(name only; the value stays in the environment)", STORED,
       "Records WHICH environment variable holds the key. The panel never "
       "reads, stores, or transmits the key itself."),

    # -- CONFIG: safety -----------------------------------------------------
    _f("fail_safe.max_retries", "config", "Circuit breaker (strikes)", "number",
       "browserclaw_control", ["fail_safe", "max_retries"], 3,
       "autopilot/runner.py:27 -> SystemStateManager.set_fail_safe_limit()",
       LEGACY,
       "Consecutive failures before the system pauses and escalates. Defaults "
       "to 3 in core/state_manager.py. Consumed by the autopilot/tiny-brain "
       "path; the v09 publisher uses its own per-step and cycle budgets above.",
       minimum=1, maximum=10, step=1),
    _f("fail_safe.alert_on_failure", "config", "Alert on failure", "bool",
       "browserclaw_control", ["fail_safe", "alert_on_failure"], True,
       "autopilot/runner.py:28", LEGACY,
       "Send a Discord alert when the circuit breaker trips. Requires "
       "DISCORD_WEBHOOK_URL in the environment."),
    _f("fail_safe.pause_on_escalation", "config", "Pause on escalation", "bool",
       "browserclaw_control", ["fail_safe", "pause_on_escalation"], True,
       "autopilot/runner.py:29", LEGACY,
       "Halt the autopilot loop until a human clears the escalation."),

    # -- CONFIG: logging ---------------------------------------------------
    _f("runtime.log_to_terminal", "config", "Log to terminal", "bool",
       "browserclaw_control", ["runtime", "log_to_terminal"], True,
       "(autopilot runner console output)", LEGACY,
       "Verbose console logging for the autopilot path. The v09 publisher "
       "always logs to stdout via logging.basicConfig at INFO."),
    _f("runtime.debug_mode", "config", "Debug mode", "bool", "browserclaw_control",
       ["runtime", "debug_mode"], False, "(stored for your own tooling)",
       STORED,
       "Flag for external tooling and log scrapers. Does not change BrowserClaw "
       "behaviour on its own."),

    # -- SETTINGS: browser / selenium / timeouts ---------------------------
    _f("browser.page_load_timeout", "settings", "Page load timeout (s)", "number",
       "default_config", ["browser", "page_load_timeout"], 60,
       "core/control_loader.py:176 -> ChromeManager", LEGACY,
       "Legacy Selenium timeout. The v09 CDP path bounds every wait with "
       "runtime.cycle_timeout_seconds instead.", minimum=5, maximum=600,
       step=5),
    _f("browser.implicit_wait", "settings", "Implicit wait (s)", "number",
       "default_config", ["browser", "implicit_wait"], 5,
       "ChromeManager (legacy)", LEGACY,
       "Legacy Selenium implicit wait. Not used by the v09 CDP path.",
       minimum=0, maximum=60, step=1),
    _f("browser.start_maximized", "settings", "Start maximized", "bool",
       "default_config", ["browser", "start_maximized"], True,
       "ChromeManager (legacy)", LEGACY, "Legacy Selenium launch option."),
    _f("browser.chrome_binary", "settings", "Chrome binary path", "text",
       "default_config", ["browser", "chrome_binary"], "",
       "ChromeManager (legacy)", LEGACY,
       "Leave empty to use the system Chrome. Only the legacy launcher reads "
       "this; v09 attaches to an already-running instance."),
    _f("browser.debugger_port", "settings", "Selenium debugger port", "number",
       "default_config", ["browser", "debugger_port"], 9222,
       "core/config_helpers.py:70 resolve_debugger_port()", LEGACY,
       "Legacy Selenium port. Keep it equal to the CDP port above unless you "
       "run two browsers. main.py reads browser.port, NOT this key.",
       minimum=1, maximum=65535, step=1),

    # -- SETTINGS: retries / approval ---------------------------------------
    _f("runtime.max_tasks_per_run", "settings", "Max tasks per run", "number",
       "default_config", ["runtime", "max_tasks_per_run"], 5,
       "autopilot runner", LEGACY,
       "Caps how many tasks the legacy autopilot plans per tick. Lower it on "
       "low-RAM hardware.", minimum=1, maximum=50, step=1),
    _f("runtime.task_state_file", "settings", "Task state file", "text",
       "default_config", ["runtime", "task_state_file"], "results/tasks.json",
       "autopilot + main.py:TASKS_FILE", LEGACY,
       "The task ledger. main.py reads results/tasks.json directly (hardcoded "
       "constant TASKS_FILE), so changing this only moves the legacy path's "
       "ledger."),
    _f("runtime.report_dir", "settings", "Report directory", "text",
       "default_config", ["runtime", "report_dir"], "reports/autonomous",
       "autopilot reporting", LEGACY, "Where the legacy reporter writes."),

    # -- PERSONA ------------------------------------------------------------
    _f("persona.role", "persona", "Role", "text", "persona", ["persona", "role"],
       "", "main.py:757 load_role_identity()", LIVE,
       "Authoritative. This OVERRIDES the role in config/strategy.json and is "
       "stamped onto every task record in results/tasks.json each cycle."),
    _f("persona.user_name", "persona", "Your name", "text", "persona",
       ["persona", "user_name"], "", "(stored for prompts you write)", STORED,
       "How the agent should refer to you."),
    _f("persona.objective", "persona", "Objective", "textarea", "persona",
       ["persona", "objective"], "", "main.py:758 load_role_identity()", LIVE,
       "The single-sentence mission. main.py already reads this key and stamps "
       "it onto every task - the file simply had no objective field until now, "
       "so the lookup always came back empty."),
    _f("persona.tone", "persona", "Communication style", "text", "persona",
       ["persona", "tone"], "", "skills/handlers.py:921 (legacy Gemini path)",
       LEGACY,
       "Writing voice used by the legacy Gemini content handler. The v09 "
       "publisher asks Gemini directly and does not read this field."),
    _f("persona.voice", "persona", "Voice / identity", "textarea", "persona",
       ["persona", "voice"], "", "(no reader)", STORED,
       "Kept for your own reference. Nothing in the codebase reads it yet."),
    _f("persona.description", "persona", "Your description", "textarea",
       "persona", ["persona", "description"], "", "(no reader)", STORED,
       "Background context about you or the business."),
    _f("persona.target_audience", "persona", "Target audience", "textarea",
       "persona", ["persona", "target_audience"], "",
       "skills/handlers.py:921 (legacy Gemini path)", LEGACY,
       "Who the content is written for. Used by the legacy Gemini handler."),
    _f("persona.goals", "persona", "Goals", "list", "persona",
       ["persona", "goals"], [], "(no reader)", STORED,
       "Short list of what you are trying to achieve."),
    _f("persona.preferences", "persona", "Preferences", "list", "persona",
       ["persona", "preferences"], [], "(no reader)", STORED,
       "Tone, format and topic preferences."),
    _f("persona.working_rules", "persona", "Working rules", "list", "persona",
       ["persona", "working_rules"], [], "(no reader)", STORED,
       "Process rules you want respected."),
    _f("persona.always_do", "persona", "Always do", "list", "persona",
       ["persona", "always_do"], [], "(no reader)", STORED,
       "Hard requirements. Note: the only behaviour currently ENFORCED in code "
       "is role.approval_required, surfaced in ROLE / SKILLS."),
    _f("persona.never_do", "persona", "Never do", "list", "persona",
       ["persona", "never_do"], [], "(no reader)", STORED,
       "Prohibited behaviour. Not machine-enforced - see ROLE / SKILLS > "
       "approval_required for the one list that a handler can actually gate on."),
]

FIELDS_BY_ID = {f["id"]: f for f in FIELDS}

SECTIONS = [
    {"id": "config", "title": "CONFIG",
     "blurb": "General BrowserClaw configuration, automation switch, browser, paths, "
              "logging."},
    {"id": "persona", "title": "USER PERSONA",
     "blurb": "Who you are and how the agent should work for you."},
    {"id": "role", "title": "ROLE / SKILLS",
     "blurb": "Roles live in config/default_config.json and are loaded by "
              "agent/role_manager.py."},
    {"id": "settings", "title": "SETTINGS",
     "blurb": "Automation, timeouts, retries, circuit breaker, low-RAM knobs."},
]


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def file_path(filename: str) -> Path:
    return {
        "browserclaw_control": BROWSERCLAW_CONTROL,
        "persona": PERSONA_FILE,
        "default_config": DEFAULT_CONFIG,
    }[filename]


def _read(path: Path, *, strict: bool = False) -> Dict[str, Any]:
    """Read a JSON object, tolerating a BOM (some files are written by Notepad).

    Display paths stay lenient; write paths pass strict=True so a corrupt file
    is never silently replaced with a partial object that loses other keys.
    """
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        if strict:
            raise ConfigError(f"cannot parse {path.name}: {exc}") from exc
        logger.warning("Could not read %s: %s", path.name, exc)
        return {}
    if not isinstance(data, dict):
        if strict:
            raise ConfigError(f"{path.name} must contain a JSON object")
        return {}
    return data


def _atomic_write(path: Path, data: Dict[str, Any]) -> None:
    """Write JSON via temp file + os.replace, keeping a single .bak.

    os.replace is atomic on Windows and POSIX, so a crash mid-write cannot leave
    main.py with truncated JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = path.with_name(path.name + ".bak")
    if path.is_file() and not backup.is_symlink():
        try:
            fd, tmp_backup = tempfile.mkstemp(dir=str(path.parent), suffix=".bak")
            with os.fdopen(fd, "wb") as src, path.open("rb") as original:
                shutil.copyfileobj(original, src)
            os.replace(tmp_backup, backup)
        except Exception as exc:
            logger.warning("Could not refresh backup %s: %s", backup, exc)
    # newline="\n" + no BOM: three of the five readers in this repo use plain
    # utf-8 and would throw on a BOM.
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except Exception:
                pass


def _get_path(data: Dict[str, Any], path: List[str], default: Any) -> Any:
    node: Any = data
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _set_path(data: Dict[str, Any], path: List[str], value: Any) -> None:
    node = data
    for key in path[:-1]:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[path[-1]] = value


TRUE_WORDS = ("true", "1", "yes", "on")
FALSE_WORDS = ("false", "0", "no", "off", "")


def _coerce_bool(field: Dict[str, Any], raw: Any) -> bool:
    label = field["label"]
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        word = raw.lower()
        if word in TRUE_WORDS:
            return True
        if word in FALSE_WORDS:
            return False
    raise ConfigError(f"{label}: expected true or false, got {raw!r}")


def _coerce_number(field: Dict[str, Any], raw: Any) -> int:
    label = field["label"]
    try:
        num = float(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"{label}: expected a number, got {raw!r}")
    if num != int(num):
        raise ConfigError(f"{label}: must be a whole number, got {raw!r}")
    num = int(num)
    lo, hi = field.get("min"), field.get("max")
    if lo is not None and num < lo:
        raise ConfigError(f"{label}: must be at least {lo}, got {num}")
    if hi is not None and num > hi:
        raise ConfigError(f"{label}: must be at most {hi}, got {num}")
    return num


def _coerce_list(field: Dict[str, Any], raw: Any) -> List[str]:
    label = field["label"]
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw]
    elif isinstance(raw, str):
        items = [p.strip() for p in raw.replace("\r", "").split("\n")]
    else:
        raise ConfigError(f"{label}: expected a list, got {raw!r}")
    return [x for x in items if x]


def _coerce(field: Dict[str, Any], raw: Any) -> Any:
    """Validate and normalise one submitted value.

    Raising ConfigError here (rather than clamping silently) is deliberate: a
    user who types 999999 into a port field should be told, not have their input
    quietly changed to something else.
    """
    coercers = {
        "bool": _coerce_bool,
        "number": _coerce_number,
        "list": _coerce_list,
    }
    ftype = field["type"]

    if ftype in coercers:
        return coercers[ftype](field, raw)

    if ftype == "select":
        if raw not in field["options"]:
            raise ConfigError(
                f"{field['label']}: must be one of {', '.join(field['options'])}"
            )
        return raw

    # text / textarea
    return "" if raw is None else str(raw)


# ---------------------------------------------------------------------------
# Roles and skills - read from the real sources
# ---------------------------------------------------------------------------

def read_roles() -> Dict[str, Any]:
    """Roles as agent/role_manager.py sees them."""
    try:
        from agent.role_manager import RoleManager

        config = _read(DEFAULT_CONFIG)
        manager = RoleManager(DEFAULT_CONFIG)
        names = list((config.get("roles") or {}).keys())
        out = []
        for key in names:
            out.append(manager.load(key))
        out.sort(key=lambda r: r["role_id"])
        return {
            "default_role": config.get("default_role", ""),
            "default_config_path": str(DEFAULT_CONFIG),
            "roles": out,
        }
    except Exception as exc:
        return {"default_role": "", "default_config_path": str(DEFAULT_CONFIG),
                "roles": [], "error": str(exc)}


def read_skills() -> List[Dict[str, Any]]:
    """Skills from the real registry, plus which role currently grants each."""
    try:
        from skills.registry import default_registry
        from skills.roles import ROLE_SKILLS

        granted: Dict[str, List[str]] = {}
        for role_key, ids in ROLE_SKILLS.items():
            for sid in ids:
                granted.setdefault(sid, []).append(role_key)
        return [{
            "skill_id": s.skill_id,
            "name": s.name,
            "description": s.description,
            "purpose": s.purpose,
            "risk_level": s.risk_level,
            "platforms": s.supported_platforms,
            "granted_to": granted.get(s.skill_id, []),
        } for s in default_registry().list()]
    except Exception as exc:
        return [{"error": str(exc)}]


def slugify_role(name: str) -> str:
    """Derive a role key from a human role name.

    Must agree with RoleManager.load(), which builds its lookup key as
    `role_name.lower().replace(" ", "_")`. Any extra characters would produce a
    key that RoleManager can never match, so the UI calls this instead of
    improvising.
    """
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower().strip())
    return cleaned.strip("_")


def role_skills(role_key: str) -> List[str]:
    """Effective skill list for a role.

    Mirrors RoleManager.load() exactly: the ROLE_SKILLS fallback applies only
    when the key is ABSENT, because RoleManager reads
    `role_data.get("available_skills", ROLE_SKILLS.get(...))`. An explicit empty
    list therefore means "this role runs with no skills" and must not silently
    fall back. Testing truthiness here instead of membership made unchecking
    every checkbox a no-op.
    """
    config = _read(DEFAULT_CONFIG)
    role = (config.get("roles") or {}).get(role_key) or {}
    if isinstance(role.get("available_skills"), list):
        return [str(s) for s in role["available_skills"]]
    try:
        from skills.roles import ROLE_SKILLS

        return list(ROLE_SKILLS.get(role_key, []))
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Public API used by the server
# ---------------------------------------------------------------------------

def read_state() -> Dict[str, Any]:
    """Everything the UI needs in one shot: schema, values, roles, skills."""
    files = {name: _read(file_path(name))
             for name in ("browserclaw_control", "persona", "default_config")}

    values = {}
    for field in FIELDS:
        values[field["id"]] = _get_path(
            files[field["file"]], field["path"], field["default"]
        )

    return {
        "fields": FIELDS,
        "sections": SECTIONS,
        "values": values,
        "files": {
            "browserclaw_control": str(BROWSERCLAW_CONTROL),
            "persona": str(PERSONA_FILE),
            "default_config": str(DEFAULT_CONFIG),
        },
        "strategy": str(STRATEGY_FILE),
        "status_text": STATUS_TEXT,
        "roles": read_roles(),
        "skills": read_skills(),
    }


def save_fields(values: Dict[str, Any]) -> Dict[str, Any]:
    """Apply and persist the submitted fields.

    Validates everything BEFORE writing anything, so a single bad field cannot
    leave the config half-updated.
    """
    if not isinstance(values, dict):
        raise ConfigError("expected an object of field id -> value")

    touched: Dict[str, Dict[str, Any]] = {}
    coerced: Dict[str, Any] = {}

    for fid, raw in values.items():
        field = FIELDS_BY_ID.get(fid)
        if field is None:
            raise ConfigError(f"unknown field id: {fid}")
        coerced[fid] = _coerce(field, raw)

    for fid, value in coerced.items():
        field = FIELDS_BY_ID[fid]
        touched.setdefault(field["file"], _read(file_path(field["file"]), strict=True))
        _set_path(touched[field["file"]], field["path"], value)

    for filename, data in touched.items():
        _atomic_write(file_path(filename), data)

    return {
        "ok": True,
        "saved": list(coerced.keys()),
        "files": [str(file_path(f)) for f in touched],
    }


def save_role(role_key: str, patch: Dict[str, Any]) -> Dict[str, Any]:
    """Create or update one role inside config/default_config.json.

    Only the keys agent/role_manager.py actually reads are accepted, so the
    panel cannot write fields that would be silently ignored.
    """
    role_key = (role_key or "").strip().lower().replace(" ", "_")
    if not role_key:
        raise ConfigError("a role needs a name")
    if not role_key.replace("_", "").isalnum():
        raise ConfigError(
            "role name may only contain letters, digits and underscores"
        )

    allowed = ("description", "mission", "responsibilities", "objectives",
               "capabilities", "success_metrics", "constraints",
               "approval_required", "reporting_requirements",
               "preferred_platforms", "available_skills")
    # `make_default` is a panel directive, not a role field: it writes the
    # top-level `default_role` key that RoleManager reads when no role is
    # passed. Pull it out before validating the rest, otherwise this panel
    # rejects its own flag.
    make_default = bool(patch.pop("make_default", False))
    unknown = [k for k in patch if k not in allowed]
    if unknown:
        raise ConfigError(
            f"RoleManager does not read: {', '.join(sorted(unknown))}. "
            f"Supported: {', '.join(allowed)}"
        )

    config = _read(DEFAULT_CONFIG, strict=True)
    roles = config.setdefault("roles", {})
    role = roles.setdefault(role_key, {})
    for key, value in patch.items():
        role[key] = _coerce({"label": key, "type": "list"}, value) \
            if isinstance(value, list) else value

    # default_role is read by RoleManager.load() when no role is passed, and by
    # mission/runner.py via browserclaw_control's mission.role.
    if make_default:
        config["default_role"] = role_key.upper().replace("_", " ")

    _atomic_write(DEFAULT_CONFIG, config)
    return {"ok": True, "role_id": role_key, "file": str(DEFAULT_CONFIG)}


def set_role_skills(role_key: str, skill_ids: List[str]) -> Dict[str, Any]:
    """Toggle skills for a role by writing `available_skills`.

    This is the only real switch available: RoleManager.load() prefers the
    role's own list over skills/roles.py:ROLE_SKILLS, so writing it here
    genuinely changes what agent/runtime.py plans.
    """
    known = {s["skill_id"] for s in read_skills() if "skill_id" in s}
    bad = [s for s in skill_ids if s not in known]
    if bad:
        raise ConfigError(f"unknown skill id(s): {', '.join(sorted(bad))}")

    config = _read(DEFAULT_CONFIG, strict=True)
    role = (config.setdefault("roles", {})).setdefault(role_key, {})
    role["available_skills"] = sorted(set(skill_ids))
    _atomic_write(DEFAULT_CONFIG, config)
    return {"ok": True, "role_id": role_key,
            "available_skills": role["available_skills"]}


def _probe_cdp() -> Dict[str, Any]:
    """Talk to the real debugger port. No Chrome means an honest failure.

    `/json/version` is fetched directly rather than through
    `cdp_engine.list_page_targets()`, because that helper logs and swallows a
    connection error and returns an empty list. Reporting "ok, 0 targets" when
    Chrome is not running at all is the one response a status panel must never
    send: the operator would read it as a healthy browser with no tabs.
    """
    try:
        from core.browser import configured_port
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    port = configured_port()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/json/version", timeout=5) as resp:
            version = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "port": port,
            "error": f"no Chrome debugger on port {port}: {exc}",
            "hint": "start headed Chrome with --remote-debugging-port=" + str(port),
        }

    browser = str(version.get("Browser", "unknown"))
    try:
        with urllib.request.urlopen(f"{base}/json", timeout=5) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        pages = [t for t in targets if t.get("type") == "page"]
    except Exception as exc:
        pages = []
        return {"ok": True, "port": port, "browser": browser, "targets": None,
                "error": f"could not list targets: {exc}"}
    def safe_url(raw: str) -> str:
        try:
            parts = urllib.parse.urlsplit(str(raw or ""))
            host = parts.hostname or ""
            return (parts.scheme + "://" + host + parts.path)[:80] if host else ""
        except Exception:
            return ""

    return {"ok": True, "port": port, "browser": browser, "targets": len(pages),
            "urls": [safe_url(t.get("url", "")) for t in pages[:6]]}


def _probe_tasks() -> Dict[str, Any]:
    """Summarise the real task ledger main.py writes."""
    tasks = BASE / "results" / "tasks.json"
    if not tasks.is_file():
        return {"ok": False, "error": "results/tasks.json not created yet"}
    try:
        data = json.loads(tasks.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    rows = data if isinstance(data, list) else []
    counts: Dict[str, int] = {}
    for task in rows:
        status = str(task.get("status", "UNKNOWN"))
        counts[status] = counts.get(status, 0) + 1
    publish = [t for t in rows if str(t.get("id", "")).startswith("publish-")]
    return {"ok": True, "total": len(rows), "counts": counts,
            "publish": [{"id": t.get("id"), "status": t.get("status")}
                        for t in publish]}


def _probe_banner() -> Dict[str, bool]:
    """The three banner paths, by existence only. Never renders anything."""
    return {
        "today": (BASE / "data" / "today_banner.png").is_file(),
        "cycle": (BASE / "data" / "current_cycle_banner.png").is_file(),
        "default": (BASE / "data" / "default_banner.png").is_file(),
    }


def _probe_control() -> Dict[str, Any]:
    """The switches an operator is most likely to want to confirm at a glance."""
    try:
        control = _read(BROWSERCLAW_CONTROL)
    except Exception as exc:
        return {"error": str(exc)}
    return {
        "runtime.enabled": _get_path(control, ["runtime", "enabled"], True),
        "runtime.loop": _get_path(control, ["runtime", "loop"], False),
        "social_settings.dry_run": _get_path(
            control, ["social_settings", "dry_run"], True),
        "browser.port": _get_path(control, ["browser", "port"], 9222),
    }


def runtime_report() -> Dict[str, Any]:
    """Live facts about the machine, read from the real sources.

    Nothing here is simulated: CDP is probed over HTTP, the task ledger is read
    from disk, and the banner files are checked for existence. Every probe is
    independent, so one failure never hides the others.
    """
    return {
        "cdp": _probe_cdp(),
        "tasks": _probe_tasks(),
        "banner": _probe_banner(),
        "control": _probe_control(),
    }
