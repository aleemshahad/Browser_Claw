"""Environment detection and manual-login session handling.

Rules enforced here:

* BrowserClaw never automates account login. It attaches to a session the
  operator already created, or opens a browser window for the operator to log
  in manually. No credentials are typed, stored, or submitted.
* On environments without a desktop display (Termux, headless servers) no local
  GUI browser is launched. The caller gets a clear status and the exact remote
  CDP command to run instead of a crash.
* On desktop environments an existing CDP session is reused first. Only when
  none exists may a profile-backed browser be opened for manual login.

All prints and comments are in English or Roman Urdu by project convention.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("BrowserClaw.environment")

BASE = Path(__file__).resolve().parents[1]
CONTROL_FILE = BASE / "browserclaw_control.json"

# Remote endpoints are allowed so Termux/headless hosts can drive a browser on a
# desktop PC. Local GUI launches are deliberately NOT part of this path.
CDP_URL_ENV = "BROWSERCLAW_CDP_URL"
DEFAULT_PORT = 9222

WINDOWS_CHROME_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)


@dataclass(frozen=True)
class EnvironmentInfo:
    """Facts about the host BrowserClaw is running on."""

    os_name: str
    system: str
    is_termux: bool
    has_display: bool
    is_headless: bool
    can_launch_desktop_browser: bool
    cdp_url: str
    cdp_url_source: str
    profile_dir: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SessionStatus:
    """Outcome of an attach / launch / remote-guidance attempt."""

    ok: bool
    mode: str
    message: str
    cdp_url: str
    guidance: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _control() -> Dict[str, Any]:
    try:
        return json.loads(CONTROL_FILE.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        logger.debug("control file unreadable: %s", exc)
        return {}


def _is_termux() -> bool:
    if os.environ.get("TERMUX_VERSION") or os.environ.get("TERMUX_APP_PID"):
        return True
    prefix = os.environ.get("PREFIX", "")
    return "/com.termux/" in prefix or "/data/data/com.termux" in str(Path.home())


def _has_display() -> bool:
    if sys.platform == "win32" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _display_url(url: str) -> str:
    """Return a log-safe endpoint (no credentials, query or token)."""
    try:
        parts = urllib.parse.urlsplit(str(url or ""))
        host = parts.hostname or ""
        try:
            port = parts.port or ""
        except ValueError:
            port = ""
        netloc = f"[{host}]" if ":" in host and not host.startswith("[") else host
        if port:
            netloc = f"{netloc}:{port}"
        return f"{parts.scheme}://{netloc}{parts.path}" if parts.scheme else netloc
    except Exception:
        return "<invalid-url>"


def _validate_endpoint(raw: str) -> str:
    """Normalise a CDP base URL; reject unsupported schemes and credentials."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty CDP endpoint")
    parts = urllib.parse.urlsplit(text if "://" in text else f"http://{text}")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"unsupported CDP scheme: {parts.scheme!r}")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("CDP endpoint must not carry credentials or a query")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("invalid CDP port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("CDP port out of range")
    host = parts.hostname
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    path = parts.path.rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme, netloc, path, "", ""))


def _configured_endpoint() -> tuple[str, str]:
    env_url = (os.environ.get(CDP_URL_ENV) or "").strip()
    if env_url:
        try:
            return _validate_endpoint(env_url), f"env:{CDP_URL_ENV}"
        except ValueError as exc:
            logger.error("Ignoring invalid %s (%s)", CDP_URL_ENV, exc)
    browser_cfg = _control().get("browser", {}) or {}
    port = browser_cfg.get("port", browser_cfg.get("debugger_port", DEFAULT_PORT))
    try:
        port = int(port)
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    if not 1 <= port <= 65535:
        port = DEFAULT_PORT
    host = str(browser_cfg.get("host", "127.0.0.1") or "127.0.0.1")
    return _validate_endpoint(f"http://{host}:{port}"), "browserclaw_control.json"


def detect() -> EnvironmentInfo:
    """Collect host facts without touching a browser."""
    is_termux = _is_termux()
    has_display = _has_display()
    url, source = _configured_endpoint()
    browser_cfg = _control().get("browser", {}) or {}
    profile = str(browser_cfg.get("chrome_profile_path", "") or "")
    info = EnvironmentInfo(
        os_name=platform.system() or "Unknown",
        system=platform.platform() or "Unknown",
        is_termux=is_termux,
        has_display=has_display,
        is_headless=not has_display,
        # Termux and headless hosts are never asked to open a desktop GUI.
        can_launch_desktop_browser=has_display and not is_termux,
        cdp_url=url,
        cdp_url_source=source,
        profile_dir=profile,
    )
    logger.info(
        "Environment: %s | display=%s | termux=%s | cdp=%s (%s)",
        info.os_name, info.has_display, info.is_termux,
        _display_url(info.cdp_url), info.cdp_url_source,
    )
    return info


def cdp_status(base_url: Optional[str] = None, timeout: float = 2.0) -> Dict[str, Any]:
    """Probe a CDP HTTP endpoint. Never raises."""
    raw = (base_url or detect().cdp_url).rstrip("/")
    result: Dict[str, Any] = {
        "reachable": False, "url": _display_url(raw), "browser": "", "tabs": 0,
        "error": "",
    }
    try:
        url = _validate_endpoint(raw)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    try:
        with urllib.request.urlopen(f"{url}/json/version", timeout=timeout) as resp:
            version = json.loads(resp.read().decode("utf-8", "replace"))
        result["browser"] = str(version.get("Browser", ""))
        with urllib.request.urlopen(f"{url}/json", timeout=timeout) as resp:
            targets = json.loads(resp.read().decode("utf-8", "replace"))
        result["tabs"] = sum(1 for t in targets if t.get("type") == "page") \
            if isinstance(targets, list) else 0
        result["reachable"] = bool(result["browser"])
    except Exception as exc:
        result["error"] = str(exc)[:200]
    return result


def remote_guidance(info: Optional[EnvironmentInfo] = None) -> str:
    """Copy-paste instructions for a headless/Termux operator."""
    data = info or detect()
    return "\n".join([
        "No local desktop GUI is available; BrowserClaw will not launch one.",
        "On the desktop PC, start Chrome with an existing logged-in profile:",
        '  chrome --remote-debugging-port=9222 --user-data-dir="<profile>"',
        "On this machine, tunnel and point BrowserClaw at the remote endpoint:",
        "  ssh -N -L 9222:127.0.0.1:9222 <user>@<desktop-pc>",
        f"  export {CDP_URL_ENV}=http://127.0.0.1:9222",
        "Then run: browserclaw /status   (session reuse is automatic).",
        "Log in manually in that browser; BrowserClaw never automates login.",
    ])


def _chrome_binary() -> str:
    for name in ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    if sys.platform == "win32":
        for candidate in WINDOWS_CHROME_PATHS:
            if Path(candidate).is_file():
                return candidate
    return ""


def ensure_session(
    info: Optional[EnvironmentInfo] = None,
    *,
    launch_on_desktop: bool = True,
    wait_sec: float = 25.0,
    profile_dir: Optional[str] = None,
) -> SessionStatus:
    """Attach to an existing session, or prepare one for manual login.

    Returns a status object even on failure; callers must read ``message`` and
    ``guidance`` instead of assuming a browser is available.
    """
    data = info or detect()
    probe = cdp_status(data.cdp_url)
    if probe["reachable"]:
        return SessionStatus(
            ok=True,
            mode="attach",
            message=(
                f"Reusing existing browser session ({probe['browser']}, "
                f"{probe['tabs']} tabs). Log in manually if needed."
            ),
            cdp_url=data.cdp_url,
        )

    if not data.can_launch_desktop_browser or not launch_on_desktop:
        return SessionStatus(
            ok=False,
            mode="remote_required",
            message="No reachable CDP session on this host.",
            cdp_url=data.cdp_url,
            guidance=remote_guidance(data),
        )

    # A remote/explicitly tunnelled endpoint must never trigger a local GUI
    # launch, even when its address happens to be loopback.
    endpoint = urllib.parse.urlsplit(data.cdp_url)
    host = (endpoint.hostname or "").lower()
    if data.cdp_url_source.startswith("env:") or host not in ("127.0.0.1", "localhost", "::1"):
        return SessionStatus(
            ok=False,
            mode="remote_required",
            message="Configured CDP endpoint is remote; no local browser was launched.",
            cdp_url=data.cdp_url,
            guidance=remote_guidance(data),
        )

    binary = _chrome_binary()
    if not binary:
        return SessionStatus(
            ok=False,
            mode="browser_missing",
            message="No Chrome/Chromium binary found on this desktop.",
            cdp_url=data.cdp_url,
            guidance=remote_guidance(data),
        )

    profile = profile_dir or data.profile_dir
    try:
        launch_port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    except ValueError:
        launch_port = DEFAULT_PORT
    args = [binary, f"--remote-debugging-port={launch_port}", "--no-first-run",
            "--no-default-browser-check"]
    if profile:
        args.append(f"--user-data-dir={profile}")
    try:
        subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info("Opened a profile-backed browser for manual login: %s", binary)
    except Exception as exc:
        return SessionStatus(
            ok=False,
            mode="launch_failed",
            message=f"Could not open the browser: {exc}",
            cdp_url=data.cdp_url,
            guidance=remote_guidance(data),
        )

    deadline = time.monotonic() + max(1.0, wait_sec)
    while time.monotonic() < deadline:
        probe = cdp_status(data.cdp_url, timeout=1.0)
        if probe["reachable"]:
            return SessionStatus(
                ok=True,
                mode="manual_login",
                message=(
                    "Browser opened with your profile. Log in manually in the "
                    "window, then run the command again."
                ),
                cdp_url=data.cdp_url,
            )
        time.sleep(0.5)
    return SessionStatus(
        ok=False,
        mode="manual_login_pending",
        message="Browser was opened but the debugger port is not answering yet.",
        cdp_url=data.cdp_url,
        guidance=remote_guidance(data),
    )


def describe() -> Dict[str, Any]:
    """Full status payload for `browserclaw /status` and the web panel."""
    info = detect()
    probe = cdp_status(info.cdp_url)
    session_mode = "attach" if probe["reachable"] else (
        "remote_required" if not info.can_launch_desktop_browser else "manual_login"
    )
    return {
        "environment": info.to_dict(),
        "cdp": probe,
        "session_mode": session_mode,
        "login_policy": "manual_only",
        "guidance": "" if probe["reachable"] else remote_guidance(info),
    }
