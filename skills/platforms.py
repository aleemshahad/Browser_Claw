"""Real platform entry URLs used by observation-level skills.

These are real public entry points for real browser navigation. They are not
simulated pages, and no platform selectors are assumed beyond what a real
observation returns.
"""

PLATFORM_URLS = {
    "facebook": "https://www.facebook.com/",
    "linkedin": "https://www.linkedin.com/",
    "instagram": "https://www.instagram.com/",
    "x": "https://x.com/",
    "twitter": "https://x.com/",
    "tiktok": "https://www.tiktok.com/",
}


def url_for_platform(platform: str, default: str = "") -> str:
    key = (platform or "").strip().lower()
    return PLATFORM_URLS.get(key, default)


def domain_for_url(url: str) -> str:
    host = (url or "").strip()
    for prefix in ("https://", "http://", "www."):
        if host.startswith(prefix):
            host = host[len(prefix):]
    return host.split("/", 1)[0] if host else ""
