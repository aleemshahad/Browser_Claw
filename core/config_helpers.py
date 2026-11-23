"""Config helpers — resolve webhooks and paths from config + environment."""

import json
import os
from pathlib import Path
from typing import Optional


def _resolve_config_path() -> str:
    """Return path to default_config.json so we can read browser config."""
    candidates = [
        os.path.join(os.environ.get("NEXUS_ROOT", ""), "config", "default_config.json"),
        os.path.join(os.getcwd(), "config", "default_config.json"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return ""


def load_json_config(path_override: Optional[str] = None) -> dict:
    """Load default_config.json; returns empty dict on failure."""
    path = path_override or _resolve_config_path()
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        return {}


def resolve_discord_webhook(
    constructor_url: Optional[str] = None,
    cfg: Optional[dict] = None,
) -> str:
    """Resolve Discord webhook with priority: constructor > config > env var.

    Resolution order:
      1. `constructor_url` argument (non-empty)
      2. Config key `tiny_brain.discord_webhook` (non-empty)
      3. Environment variable `DISCORD_WEBHOOK_URL`
      4. Empty string (no webhook configured)

    If none are set, logs a warning on first call and prints the env-var name.
    """
    if constructor_url:
        return constructor_url.strip()
    if cfg:
        val = (cfg.get("tiny_brain") or {}).get("discord_webhook", "")
        if val:
            return val.strip()
    env_val = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if env_val:
        return env_val
    return ""


def resolve_chrome_profile(cfg: Optional[dict] = None) -> str:
    """Resolve Chrome profile path from config or a cross-platform default."""
    default = str(Path.home() / ".config" / "browserclaw" / "chrome_profile")
    if cfg:
        val = (cfg.get("browser") or {}).get("chrome_profile_path", "")
        if val:
            return val
    return default


def resolve_debugger_port(cfg: Optional[dict] = None) -> int:
    """Resolve remote-debugging port from config (default 9222)."""
    default = 9222
    if cfg:
        val = (cfg.get("browser") or {}).get("debugger_port", default)
        try:
            return int(val)
        except (TypeError, ValueError):
            pass
    return default
