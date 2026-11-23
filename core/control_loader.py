"""Config-driven autopilot loader.

Loads browserclaw_control.json, validates its schema, resolves Discord webhook from
the environment variable named in discord.webhook_env, and merges browser paths
so ChromeManager can read them directly.
"""

import copy
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema defaults — any key missing from the JSON falls back to these values.
# ---------------------------------------------------------------------------

_DEFAULTS: Dict[str, Any] = {
    "active_modules": {
        "social_media_autopilot": False,
        "trading_mt5_watchdog": False,
        "local_repos_manager": False,
        "skill_mission_runner": False,
    },
    "mission": {
        "role": "SOCIAL_MEDIA_MANAGER",
        "autonomous": True,
        "max_tasks_per_tick": 2,
        "max_steps_per_task": 4,
        "evidence_dir": "results/evidence",
        "task_state_file": "results/tasks.json",
        "report_dir": "reports/autonomous",
        "mission_id": "default-mission",
    },
    "social_settings": {
        "platforms": [],
        "plan_duration_days": 30,
        "auto_generate_content": False,
        "auto_schedule": False,
        "start_url": "",
        "dry_run": True,
    },
    "browser": {
        "chrome_profile_path": "",
        "debugger_port": 9222,
        "attach_first": True,
    },
    "discord": {
        "enabled": False,
        "webhook_env": "DISCORD_WEBHOOK_URL",
    },
    "fail_safe": {
        "max_retries": 3,
        "alert_on_failure": True,
        "pause_on_escalation": True,
    },
    "runtime": {
        "loop": True,
        "tick_seconds": 10,
        "log_to_terminal": True,
    },
}

_VALID_MODULES = set(_DEFAULTS["active_modules"].keys())


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge `override` into `base`, returning a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_browserclaw_control(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load browserclaw_control.json, deep-merge with defaults, validate, return dict.

    Returns an empty dict (plus defaults) when the file is missing or invalid,
    so the system stays functional without a control file present.
    """
    if config_path is None:
        candidates = [
            Path(__file__).resolve().parents[1] / "browserclaw_control.json",
            Path.cwd() / "browserclaw_control.json",
        ]
        for p in candidates:
            if p.is_file():
                config_path = p
                break
        if config_path is None:
            logger.info("browserclaw_control.json not found — running with defaults")
            return copy.deepcopy(_DEFAULTS)

    try:
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        logger.warning("browserclaw_control.json not found at %s — using defaults", config_path)
        return copy.deepcopy(_DEFAULTS)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        # Fail closed: a config that cannot be parsed must not be replaced by
        # defaults that silently drop the operator's safety settings.
        raise ValueError(f"browserclaw_control.json is unreadable: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("browserclaw_control.json must contain a JSON object")

    merged = _deep_merge(copy.deepcopy(_DEFAULTS), raw)
    validated = _validate(merged)
    return validated


def _validate(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a validated copy; log warnings for unknown keys or bad types."""
    # active_modules — only known module keys allowed
    raw_modules = cfg.get("active_modules", {})
    valid_modules: Dict[str, bool] = {}
    for key, val in raw_modules.items():
        if key not in _VALID_MODULES:
            logger.warning("Unknown module key in active_modules: %r — ignoring", key)
            continue
        if not isinstance(val, bool):
            logger.warning("active_modules.%s must be bool, got %r — defaulting to False", key, val)
            val = False
        valid_modules[key] = bool(val)
    cfg["active_modules"] = valid_modules

    # Browser profiles are only created for valid absolute paths on this host.
    # A Windows drive letter on Linux would otherwise create a literal
    # "E:\..." directory in the current working directory.
    profile = cfg.get("browser", {}).get("chrome_profile_path", "")
    if profile:
        resolved = Path(str(profile)).expanduser()
        cfg["browser"]["chrome_profile_path"] = str(resolved)
        if resolved.is_absolute():
            try:
                resolved.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("Cannot create profile dir %s: %s", resolved, exc)
        else:
            logger.warning("Ignoring non-absolute Chrome profile path: %s", profile)

    # runtime.tick_seconds must be positive
    tick = cfg.get("runtime", {}).get("tick_seconds", 10)
    if not isinstance(tick, (int, float)) or tick <= 0:
        logger.warning("runtime.tick_seconds invalid (%r) — using 10", tick)
        cfg["runtime"]["tick_seconds"] = 10

    # mission.role must be a non-empty string
    mission = cfg.setdefault("mission", {})
    role = mission.get("role", "")
    if not isinstance(role, str) or not role.strip():
        logger.warning("mission.role invalid (%r) — defaulting to SOCIAL MEDIA MANAGER", role)
        mission["role"] = "SOCIAL MEDIA MANAGER"
    for key in ("max_tasks_per_tick", "max_steps_per_task"):
        value = mission.get(key, 2 if key == "max_tasks_per_tick" else 4)
        if not isinstance(value, int) or value <= 0:
            mission[key] = 2 if key == "max_tasks_per_tick" else 4

    return cfg


def resolve_discord_webhook(cfg: Dict[str, Any]) -> str:
    """Resolve Discord webhook URL from the env var named in config.

    Returns empty string when Discord is disabled or the env var is unset.
    """
    discord_cfg = cfg.get("discord", {})
    if not discord_cfg.get("enabled", False):
        return ""
    env_name = discord_cfg.get("webhook_env", "DISCORD_WEBHOOK_URL")
    url = os.getenv(env_name, "").strip()
    if not url:
        logger.info("Discord enabled but env var %r is unset — alerts will be skipped", env_name)
    return url


def apply_browser_config_to_session(cfg: Dict[str, Any]) -> None:
    """Apply browser config to the environment-aware CDP session resolver.

    The old ChromeManager/Selenium singleton is gone. BrowserClaw attaches to
    an existing manual-login session (local or remote CDP) instead.
    """
    from core import environment

    browser_cfg = cfg.get("browser", {}) or {}
    if browser_cfg.get("chrome_profile_path"):
        logger.info(
            "Profile for manual login: %s", browser_cfg["chrome_profile_path"]
        )
    logger.info("CDP endpoint: %s", environment.detect().cdp_url)


# Backward-compatible name for callers that still use the legacy helper.
apply_browser_config_to_chrome_manager = apply_browser_config_to_session
