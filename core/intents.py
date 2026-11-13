"""The intent vocabulary: what a user is allowed to write in flows.json.

This module is the contract boundary. Above it, a flow is a list of *meanings*
("open the composer", "wait until the post is live"). Below it, the engine deals
in selectors and coordinates. The user's file sits entirely above this line,
which is why it never needs F12 and never breaks when a platform ships a
redesign.

Two rules are enforced here rather than documented, because a documented rule
gets violated at 2am:

1. No selectors. A flow entry may name an action and a condition. Anything that
   looks like a locator is rejected with an error that says where to put it
   instead. This is what makes "no brittle CSS" a property of the system rather
   than a promise in a README.

2. No durations for anything that is really a state. `WAIT_UNTIL` takes a
   timeout only as a failure ceiling, and the ceiling is validated up front so
   a typo fails at compile time instead of silently burning the full budget.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from core.conditions import canonical_condition_name, get_condition, known_condition_names

logger = logging.getLogger("BrowserClaw.intents")

# The high-level actions a user may write. Kept short on purpose: a vocabulary
# nobody can remember is a vocabulary nobody uses.
KNOWN_INTENTS = (
    "INJECT_PROMPT",
    "WAIT_UNTIL",
    "CAPTURE_BANNER",
    "CAPTURE_MEDIA",
    "OPEN_COMPOSER",
    "TYPE_CAPTION",
    "ATTACH_MEDIA",
    "SUBMIT_POST",
    "POST_FIRST_COMMENT",
)

# A registry key that is a preparatory phase rather than a publish target.
# `daily_prep` generates the shared assets once per cycle and has no URL of its
# own, so treating it as a platform would hand a blank host to the tab manager
# and invent a social tab for a page that does not exist.
PHASE_KEYS = ("daily_prep", "_daily_prep", "prep", "daily")

# Intents that operate on the Gemini tab and produce the one shared banner.
# They are cycle-level, not platform-level: regenerating artwork per platform
# would burn four Gemini generations to produce three duplicate images.
ARTWORK_INTENTS = ("INJECT_PROMPT", "CAPTURE_BANNER", "CAPTURE_MEDIA")

# Legacy names accepted so an older flows.json still loads. They are translated
# on read; nothing downstream knows they ever existed.
LEGACY_ALIASES = {
    "DRAFT_CONTENT": "INJECT_PROMPT",
    "ENSURE_COMPOSER": "OPEN_COMPOSER",
    "PUBLISH_POST": "SUBMIT_POST",
    "FIRST_COMMENT": "POST_FIRST_COMMENT",
    # Both spellings mean "clip the rendered artwork off the screen".
    "CAPTURE_BANNER": "CAPTURE_BANNER",
    "CAPTURE_MEDIA": "CAPTURE_BANNER",
}

# Keys consumed by the parser itself. Everything else on a step is passed
# through to the executor as a parameter, so a flow can say WHICH file to attach
# or WHERE to save a capture without the engine hardcoding one path.
_RESERVED_STEP_KEYS = frozenset({
    "intent", "action", "condition", "timeout_sec", "poll_interval_ms",
})

# Keys that mean "the user is trying to hand us a selector". Rejected loudly.
_SELECTOR_KEYS = frozenset({
    "selector", "css", "xpath", "locator", "locators",
    "css_selector", "query", "dom_path", "aria", "id",
})

# The flow's own metadata key, not an action.
_META_KEYS = frozenset({"_readme", "_comment", "_notes"})


class IntentError(ValueError):
    """A flow entry that cannot be honoured. Always fatal, never ignored."""


class Intent:
    """One parsed flow entry."""

    __slots__ = ("name", "condition", "timeout_sec", "params", "raw")

    def __init__(self, name: str, condition: Optional[str] = None,
                 timeout_sec: Optional[float] = None, raw: Any = None,
                 params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.condition = condition
        self.timeout_sec = timeout_sec
        self.params = params or {}
        self.raw = raw

    @property
    def is_wait(self) -> bool:
        return self.name == "WAIT_UNTIL"

    def param(self, key: str, default: Any = None) -> Any:
        """Read a step parameter, e.g. the `file` an ATTACH_MEDIA should use."""
        return self.params.get(key, default)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        if self.is_wait:
            return f"<Intent WAIT_UNTIL:{self.condition}>"
        return f"<Intent {self.name}>"

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, Intent)
            and other.name == self.name
            and other.condition == self.condition
            and other.timeout_sec == self.timeout_sec
        )


def parse_intent(entry: Any, index: int = 0) -> Intent:
    """Parse one flow entry, validating it against the whole architecture.

    Accepts three spellings, all equivalent:
        "TYPE_CAPTION"
        "WAIT_UNTIL:COMPOSER_READY"
        {"intent": "WAIT_UNTIL", "condition": "COMPOSER_READY", "timeout_sec": 30}
    """
    where = f"flow entry #{index + 1}"
    # A bare string carries no parameters, so both branches must set this.
    params: Dict[str, Any] = {}

    if isinstance(entry, str):
        text = entry.strip()
        if not text:
            raise IntentError(f"{where} is empty")
        if ":" in text:
            name, _, condition = text.partition(":")
            return parse_intent(
                {"intent": name.strip(), "condition": condition.strip()}, index
            )
        name = text
        condition = None
        timeout = None
    elif isinstance(entry, dict):
        bad = _SELECTOR_KEYS.intersection(k.lower() for k in entry)
        if bad:
            raise IntentError(
                f"{where} contains {sorted(bad)!r}. flows.json takes high-level "
                "actions only — the semantic engine resolves elements itself, so "
                "hand-written selectors are not just unnecessary, they bypass the "
                "state checks that make a step verifiable. Remove the key."
            )
        name = str(entry.get("intent") or entry.get("action") or "").strip()
        condition = entry.get("condition")
        timeout = entry.get("timeout_sec")
        # Whatever the user wrote beyond the reserved keys is a parameter for the
        # executor. This is what lets a flow say `file: data/today_banner.png`
        # instead of the engine hardcoding one banner path for every platform.
        params = {k: v for k, v in entry.items() if k not in _RESERVED_STEP_KEYS}
    else:
        raise IntentError(
            f"{where} is a {type(entry).__name__}, expected a string or an object"
        )

    if not name:
        raise IntentError(f"{where} does not name an intent")
    name = name.upper()
    name = LEGACY_ALIASES.get(name, name)

    if name not in KNOWN_INTENTS:
        raise IntentError(
            f"{where} has unknown intent {name!r}. "
            f"Choose from: {', '.join(KNOWN_INTENTS)}"
        )

    if name != "WAIT_UNTIL":
        # A condition on a non-wait is always a mistake: it reads as if the
        # action waits for something when it does not.
        if condition:
            raise IntentError(
                f"{where}: {name} cannot take a condition. Only WAIT_UNTIL waits."
            )
        return Intent(name, raw=entry, params=params)

    if not condition:
        raise IntentError(
            f"{where}: WAIT_UNTIL needs a condition, e.g. "
            '"WAIT_UNTIL:COMPOSER_READY". Known: '
            + ", ".join(known_condition_names())
        )
    cond_name = str(condition).strip().upper()
    cond = get_condition(cond_name)
    if cond is None:
        # Fail at compile time. A typo here would otherwise present as a wait
        # that burns its entire budget and then reports a mysterious timeout.
        raise IntentError(
            f"{where}: unknown condition {cond_name!r}. "
            f"Known: {', '.join(known_condition_names())}"
        )

    seconds = cond.default_timeout_sec
    if timeout is not None:
        try:
            seconds = float(timeout)
        except (TypeError, ValueError):
            raise IntentError(
                f"{where}: timeout_sec must be a number, got {timeout!r}"
            ) from None
        if seconds <= 0:
            raise IntentError(
                f"{where}: timeout_sec must be positive, got {seconds}. "
                "It is a failure ceiling, not a delay to sit through."
            )
    return Intent("WAIT_UNTIL", condition=cond_name, timeout_sec=seconds, raw=entry)


def parse_mission(mission: Any) -> List[Intent]:
    """Parse a whole flow, validating order-independent invariants."""
    if not isinstance(mission, list) or not mission:
        raise IntentError("A flow must be a non-empty list of intents")
    return [parse_intent(entry, i) for i, entry in enumerate(mission)]


def mission_of(spec: Dict[str, Any]) -> List[Intent]:
    """Read a registry entry's step list, accepting either key.

    `steps` is the current spelling. `flow` is kept working so a config written
    against the previous format still loads instead of silently resolving to
    zero platforms, which is what happened when this file was migrated to
    per-step objects and only one of the two keys was being read.
    """
    for key in ("steps", "flow"):
        if key in spec and spec[key]:
            return parse_mission(spec[key])
    raise IntentError(
        "A registry entry needs a 'steps' list (or a legacy 'flow' list). "
        f"Got keys: {sorted(spec)}"
    )


def is_phase(name: str, spec: Dict[str, Any]) -> bool:
    """True for preparatory blocks like `daily_prep` that are not platforms.

    Two independent signals, because either alone is insufficient: an explicit
    phase key, and the absence of a URL. A platform must be somewhere to
    navigate to; a phase runs against a tab that already exists.
    """
    if str(name).lower() in PHASE_KEYS:
        return True
    return not str(spec.get("url", "")).strip()


def split_mission(intents: List[Intent]) -> Tuple[List[Intent], List[Intent]]:
    """Separate the shared-artwork phase from the per-platform phase.

    Artwork lives on the Gemini tab and is generated once per cycle, so it must
    not be replayed per platform. Splitting it here means flows.json can still
    read as one straight-line story per platform ("prompt, wait, capture, post")
    while the engine keeps the 2-tab rule intact.
    """
    artwork: List[Intent] = []
    platform: List[Intent] = []
    for intent in intents:
        if intent.name in ARTWORK_INTENTS:
            artwork.append(intent)
        elif intent.is_wait and canonical_condition_name(intent.condition) == "IMAGE_RENDERED":
            # The banner wait belongs to the artwork phase, wherever it was
            # written and whichever alias it used, because it is waiting on the
            # Gemini tab rather than the social one.
            artwork.append(intent)
        else:
            platform.append(intent)
    return artwork, platform


def require_post_monted(intents: List[Intent]) -> None:
    """A publishing flow must prove the post actually mounted.

    Without this the contract would happily run `SUBMIT_POST` and then comment
    on whatever happened to be on screen — commenting on the previous post is a
    far worse failure than not commenting, because it looks like success in the
    run summary.
    """
    if not any(i.name == "SUBMIT_POST" for i in intents):
        return
    if not any(
        i.is_wait
        and canonical_condition_name(i.condition) == "POST_MOUNTED"
        for i in intents
    ):
        raise IntentError(
            "A flow containing SUBMIT_POST must also wait for POST_MOUNTED. "
            "Otherwise a dismissed dialog looks identical to a published post, "
            "and the CTA comment lands on the wrong content. Add:\n"
            '  {"intent": "WAIT_UNTIL", "condition": "POST_MOUNTED", "timeout_sec": 45}'
        )


def describe(intents: List[Intent]) -> str:
    """One-line human summary, used in logs and cycle reports."""
    parts = []
    for i in intents:
        parts.append(f"WAIT_UNTIL:{i.condition}" if i.is_wait else i.name)
    return " -> ".join(parts)


def assert_selector_free(flows: Dict[str, Any]) -> None:
    """Scan a whole registry for hand-written selectors.

    Belt and braces alongside the per-entry check: this walks the raw JSON so a
    selector hidden in an unexpected key still cannot slip through.
    """
    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key).lower() in _SELECTOR_KEYS:
                    raise IntentError(
                        f"{path}.{key}: flows.json must not contain locators. "
                        "Use a high-level action; the semantic engine finds elements."
                    )
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")
        elif isinstance(node, str) and "document.querySelector" in node:
            raise IntentError(
                f"{path}: flows.json must not contain raw JavaScript."
            )

    for platform, spec in (flows or {}).items():
        if str(platform).startswith("_"):
            continue
        walk(spec, str(platform))
