"""Layer 2 of the skill system: pluggable playbook registration.

Sources, in order:

1. Built-in modules under ``skills.platform_skills``.
2. JSON playbooks in the user skill directory (default ~/.browserclaw/skills,
   override with BROWSERCLAW_SKILLS_DIR).
3. Python modules in the same directory exporting ``PLAYBOOK``, only when
   BROWSERCLAW_ALLOW_CODE_SKILLS=1 is set explicitly.
4. Installed packages advertising the ``browserclaw.skills`` entry point, also
   gated by the same opt-in.

A broken user skill is skipped with a warning; it never prevents BrowserClaw
from starting.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from skills.playbook import Playbook, PlaybookStep

logger = logging.getLogger("BrowserClaw.skills.loader")

DEFAULT_USER_DIR = Path.home() / ".browserclaw" / "skills"
CODE_OPTIN_ENV = "BROWSERCLAW_ALLOW_CODE_SKILLS"


def _code_skills_enabled() -> bool:
    return (os.environ.get(CODE_OPTIN_ENV) or "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _trusted_dir(folder: Path) -> bool:
    """Refuse skill directories that other users can write to."""
    try:
        stat = folder.stat()
    except OSError as exc:
        logger.warning("Cannot stat skill directory %s: %s", folder, exc)
        return False
    if os.name == "posix":
        if hasattr(os, "geteuid") and stat.st_uid != os.geteuid():
            logger.warning("Skill directory %s is not owned by this user", folder)
            return False
        if stat.st_mode & 0o022:
            logger.warning("Skill directory %s is group/world writable", folder)
            return False
    return True


def user_skill_dir() -> Path:
    configured = (os.environ.get("BROWSERCLAW_SKILLS_DIR") or "").strip()
    return Path(configured).expanduser() if configured else DEFAULT_USER_DIR


def _coerce_step(raw: Dict[str, Any]) -> PlaybookStep:
    return PlaybookStep(
        action=str(raw.get("action", "")),
        intent=str(raw.get("intent", "")),
        selector=str(raw.get("selector", "")),
        fallback_selectors=tuple(raw.get("fallback_selectors", ()) or ()),
        value=str(raw.get("value", "")),
        text_key=str(raw.get("text_key", "")),
        condition=str(raw.get("condition", "")),
        timeout_sec=float(raw.get("timeout_sec", 10.0)),
        assertion=str(raw.get("assertion", "")),
        critical=bool(raw.get("critical", True)),
        js=str(raw.get("js", "")),
        note=str(raw.get("note", "")),
    )


def playbook_from_dict(raw: Dict[str, Any]) -> Playbook:
    """Build and validate a playbook from a user-supplied JSON object."""
    playbook = Playbook(
        skill_id=str(raw.get("skill_id", "")),
        platform=str(raw.get("platform", "")),
        name=str(raw.get("name", "")),
        description=str(raw.get("description", "")),
        url=str(raw.get("url", "")),
        mode=str(raw.get("mode", "contract")),
        steps=tuple(_coerce_step(s) for s in raw.get("steps", []) or []),
        inputs=tuple(raw.get("inputs", ()) or ()),
        outputs=tuple(raw.get("outputs", ()) or ()),
        risk_level=str(raw.get("risk_level", "low")),
        requires_session=bool(raw.get("requires_session", True)),
    )
    playbook.validate()
    return playbook


def _load_builtins() -> Dict[str, Playbook]:
    found: Dict[str, Playbook] = {}
    try:
        module = importlib.import_module("skills.platform_skills")
    except Exception as exc:
        logger.warning("Could not import built-in playbooks: %s", exc)
        return found
    for name in getattr(module, "__all__", ()):
        if name == "BUILTIN_PLAYBOOKS":
            continue
        candidate = getattr(module, name, None)
        if not isinstance(candidate, Playbook):
            continue
        try:
            candidate.validate()
            found[candidate.skill_id] = candidate
        except Exception as exc:
            logger.warning("Invalid built-in playbook %s: %s", name, exc)
    return found


def _load_user_dir(folder: Path) -> Dict[str, Playbook]:
    found: Dict[str, Playbook] = {}
    if not folder.is_dir():
        return found
    if not _trusted_dir(folder):
        logger.warning("Ignoring skills from untrusted directory %s", folder)
        return found
    for path in sorted(folder.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            playbook = playbook_from_dict(raw)
            found[playbook.skill_id] = playbook
            logger.info("Loaded user playbook %s from %s", playbook.skill_id, path.name)
        except Exception as exc:
            logger.warning("Skipping bad user playbook %s: %s", path.name, exc)
    if not _code_skills_enabled():
        logger.info("Python skills disabled; set %s=1 to enable them",
                    CODE_OPTIN_ENV)
        return found
    for path in sorted(folder.glob("*.py")):
        if path.name.startswith("_") or path.is_symlink():
            continue
        if not _trusted_dir(path):
            logger.warning("Skipping untrusted Python skill %s", path.name)
            continue
        spec = importlib.util.spec_from_file_location(f"bc_user_skill_{path.stem}", path)
        if spec is None or spec.loader is None:
            continue
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            candidate = getattr(module, "PLAYBOOK", None)
            if not isinstance(candidate, Playbook):
                raise ValueError("module has no PLAYBOOK object")
            candidate.validate()
            found[candidate.skill_id] = candidate
            logger.info("Loaded user playbook %s from %s", candidate.skill_id, path.name)
        except BaseException as exc:
            logger.warning("Skipping bad user skill %s: %s", path.name, exc)
    return found


def _load_entry_points() -> Dict[str, Playbook]:
    found: Dict[str, Playbook] = {}
    if not _code_skills_enabled():
        return found
    try:
        try:
            points = importlib.metadata.entry_points(group="browserclaw.skills")
        except TypeError:  # Python < 3.10 compatibility
            points = importlib.metadata.entry_points().get("browserclaw.skills", [])
    except Exception as exc:
        logger.debug("entry-point discovery unavailable: %s", exc)
        return found
    for point in points:
        try:
            candidate = point.load()
            if isinstance(candidate, Playbook):
                candidate.validate()
                found[candidate.skill_id] = candidate
            elif isinstance(candidate, dict):
                playbook = playbook_from_dict(candidate)
                found[playbook.skill_id] = playbook
            else:
                raise ValueError("entry point did not return a Playbook")
        except BaseException as exc:
            logger.warning("Skipping skill entry point %s: %s", point.name, exc)
    return found


def load_playbooks(user_dir: Optional[Path] = None) -> Dict[str, Playbook]:
    """Load all playbooks, with later sources overriding earlier ones."""
    result = _load_builtins()
    result.update(_load_user_dir(user_dir or user_skill_dir()))
    result.update(_load_entry_points())
    return result


def list_playbooks(user_dir: Optional[Path] = None) -> List[Playbook]:
    """Sorted playbook list for CLI menus and the web panel."""
    return sorted(load_playbooks(user_dir).values(), key=lambda p: p.skill_id)
