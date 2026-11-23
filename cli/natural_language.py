"""Small, dependency-free natural-language router.

No model call is needed to decide what the operator wants: platform and action
keywords are matched locally, then the remaining text becomes the prompt. This
keeps the CLI fast, offline-safe and predictable. Consequential social commands
are only selected when the sentence actually names an action; an ambiguous
platform mention is never turned into a live post.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# Ordered patterns. Word boundaries stop "postpone" becoming "post" and stop a
# standalone company name "X" becoming the social platform.
PLATFORM_WORDS: Dict[str, Tuple[str, ...]] = {
    "facebook": (r"\bfacebook\b", r"\bfb\b"),
    "linkedin": (r"\blinkedin\b", r"\blinked\s+in\b"),
    "x": (r"\btwitter\b", r"\btweet\b", r"\bon\s+x\b", r"\bto\s+x\b",
          r"\bx\s*:"),
    "gmaps": (r"\bgoogle\s+maps\b", r"\bgmaps\b", r"\bmaps\b"),
    "gemini": (r"\bgemini\b", r"\bgoogle\s+ai\b"),
}

ACTION_WORDS: Dict[str, Tuple[str, ...]] = {
    "post": (r"\bpost\b", r"\bpublish\b", r"\bshare\b", r"\bwrite\s+a\s+post\b"),
    "search": (r"\bsearch\b", r"\bfind\b", r"\blook\s+up\b", r"\blookup\b"),
    "draft": (r"\bdraft\b", r"\bgenerate\b", r"\bwrite\s+caption\b",
              r"\bcreate\s+caption\b"),
    "status": (r"\bstatus\b", r"\bis\s+browser\s+connected\b",
               r"\bcheck\s+session\b"),
    "skills": (r"\bskills\b", r"\blist\s+skills\b"),
    "models": (r"\bmodel\b", r"\bmodels\b", r"\bwhich\s+model\b"),
    "panel": (r"\bdashboard\b", r"\bpanel\b", r"\bweb\s+ui\b"),
    "run": (r"\brun\s+cycle\b", r"\bstart\s+cycle\b", r"\brun\s+autopilot\b"),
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


def _match(hay: str, table: Dict[str, Tuple[str, ...]]) -> str:
    for name, patterns in table.items():
        if any(re.search(pattern, hay) for pattern in patterns):
            return name
    return ""


def parse(text: str) -> Optional[ParsedIntent]:
    """Map a free-form sentence to a CLI command, or None when ambiguous."""
    raw = " ".join((text or "").split())
    if not raw:
        return None
    hay = _clean(raw)

    if re.search(r"\bmodel(s)?\b", hay) and re.search(
            r"\b(status|list|check)\b", hay):
        return ParsedIntent("model", ("status",), "", 0.95, "model status")

    platform = _match(hay, PLATFORM_WORDS)
    action = _match(hay, ACTION_WORDS)

    if platform in ("facebook", "linkedin", "x") and action in ("post", "draft"):
        prompt = _strip_lead(raw)
        return ParsedIntent(platform, ("--prompt", prompt), prompt, 0.9,
                            f"social post on {platform}")
    if platform == "gmaps" and action in ("", "search"):
        query = _strip_lead(raw, drop_words=("search", "find", "look up", "lookup",
                                             "google maps", "gmaps", "maps", "for"))
        return ParsedIntent("gmaps", ("--prompt", query), query, 0.9,
                            "Google Maps place search")
    if platform == "gemini" and action in ("", "draft", "post"):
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
    if action == "draft":
        prompt = _strip_lead(raw, drop_words=("draft", "generate", "write"))
        return ParsedIntent("gemini", ("--prompt", prompt), prompt, 0.75,
                            "Gemini draft")
    # A platform name without a clear action is not a publish instruction.
    return None


def _strip_lead(text: str, drop_words: tuple[str, ...] = ()) -> str:
    """Remove only the leading command/platform scaffolding from a prompt.

    Content words are never stripped: a Maps query like "post office near me"
    must keep its first word even though "post" is also an action keyword.
    That is why these are full leading *phrases*, not a bag of words.
    """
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
