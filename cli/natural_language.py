"""Small, dependency-free natural-language router.

No model call is needed to decide what the operator wants: platform and action
keywords are matched locally, then the remaining text becomes the prompt. This
keeps the CLI fast, offline-safe and predictable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

PLATFORM_WORDS: Dict[str, tuple[str, ...]] = {
    "facebook": ("facebook", "fb "),
    "linkedin": ("linkedin", "linked in"),
    "x": (" x ", "twitter", "tweet"),
    "gmaps": ("google maps", "gmaps", "maps"),
    "gemini": ("gemini", "google ai"),
}

ACTION_WORDS: Dict[str, tuple[str, ...]] = {
    "post": ("post", "publish", "share", "write a post"),
    "search": ("search", "find", "look up", "lookup"),
    "draft": ("draft", "generate", "create caption", "write caption"),
    "status": ("status", "is browser connected", "check session"),
    "skills": ("skills", "list skills"),
    "models": ("model", "which model", "models"),
    "panel": ("dashboard", "panel", "web ui"),
    "run": ("run cycle", "start cycle", "run autopilot"),
}


@dataclass(frozen=True)
class ParsedIntent:
    command: str
    args: tuple[str, ...]
    prompt: str
    confidence: float
    explanation: str


def _clean(text: str) -> str:
    return " " + " ".join(text.lower().split()) + " "


def parse(text: str) -> Optional[ParsedIntent]:
    """Map a free-form sentence to a CLI command."""
    raw = " ".join((text or "").split())
    if not raw:
        return None
    hay = _clean(raw)

    platform = ""
    for name, words in PLATFORM_WORDS.items():
        if any(w in hay for w in words):
            platform = name
            break

    action = ""
    for name, words in ACTION_WORDS.items():
        if any(w in hay for w in words):
            action = name
            break

    if platform in ("facebook", "linkedin", "x") and action in ("", "post", "draft"):
        prompt = _strip_lead(raw)
        return ParsedIntent(platform, ("--prompt", prompt), prompt, 0.9,
                            f"social post on {platform}")
    if platform == "gmaps" and action in ("", "search"):
        query = _strip_lead(raw, drop_words=("search", "find", "look up", "lookup",
                                             "google maps", "gmaps", "maps", "for"))
        return ParsedIntent("gmaps", ("--prompt", query), query, 0.9,
                            "Google Maps place search")
    if platform == "gemini" or action == "draft":
        prompt = _strip_lead(raw, drop_words=("draft", "generate", "write", "gemini"))
        return ParsedIntent("gemini", ("--prompt", prompt), prompt, 0.8,
                            "Gemini draft")
    if action == "status":
        return ParsedIntent("status", (), "", 0.95, "status request")
    if action == "skills":
        return ParsedIntent("skill", ("list",), "", 0.95, "list skills")
    if action == "models":
        return ParsedIntent("model", ("status",), "", 0.95, "model status")
    if action == "panel":
        return ParsedIntent("panel", (), "", 0.95, "open dashboard")
    if action == "run":
        return ParsedIntent("run", (), "", 0.95, "run one cycle")
    if platform:
        return ParsedIntent(platform, ("--prompt", raw), raw, 0.6,
                            f"assumed {platform} skill")
    return None


def _strip_lead(text: str, drop_words: tuple[str, ...] = ()) -> str:
    """Remove only the leading command/platform scaffolding from a prompt.

    Content words are never stripped: a Maps query like "post office near me"
    must keep its first word even though "post" is also an action keyword.
    That is why these are full leading *phrases*, not a bag of words.
    """
    import re

    result = " ".join(text.split())
    extra = "|".join(re.escape(w) for w in drop_words if w)
    patterns = [
        # "post on linkedin: launch", "write a post to facebook hello"
        r"^\s*(?:post|publish|share|write(?:\s+a)?(?:\s+post)?|draft|generate|create)"
        r"\s+(?:a\s+|an\s+)?(?:post\s+|caption\s+)?(?:on|to|in)\s+"
        r"(?:facebook|fb|linkedin|twitter|x)\b\s*[:,\-]?\s*",
        # "find on google maps: cafes", "search gmaps for dentists"
        r"^\s*(?:find|search|look\s+up|lookup)\s+(?:on\s+)?"
        r"(?:google\s+maps|gmaps|maps)\s*(?:for)?\s*[:,\-]?\s*",
        # "linkedin: launch", "gmaps - cafes", "facebook hello"
        r"^\s*(?:google\s+maps|facebook|linkedin|twitter|gmaps|maps|"
        r"gemini|fb|x)\b\s*[:,\-]?\s+",
        # Explicit label form: "post: hello", "query: cafes"
        r"^\s*(?:post|publish|share|draft|generate|write|search|find|query)"
        r"\s*[:,\-]\s*",
    ]
    if extra:
        patterns.append(r"^\s*(?:" + extra + r")\b\s*[:,\-]?\s*")

    changed = True
    while changed and result:
        changed = False
        for pattern in patterns:
            cleaned = re.sub(pattern, "", result, count=1, flags=re.IGNORECASE)
            if cleaned != result:
                result = cleaned.strip()
                changed = True
                break
    # Trailing platform hints: "post office near me on maps" -> "post office near me"
    result = re.sub(
        r"\s+(?:on|in)\s+(?:google\s+maps|gmaps|maps)\s*$", "", result,
        flags=re.IGNORECASE,
    )
    return result.strip(" ,:-")
