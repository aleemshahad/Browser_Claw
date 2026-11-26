"""Google Maps search and location skill for BrowserClaw.

Provides deterministic, low-token skills for Google Maps interactions.
Uses CDP-only navigation, no Selenium. Model routing: Ollama local first,
Gemini Flash/API fallback for micro-decisions.

STRICT: No browser launches, no new tabs unless required by the action.
Always reuses the live CDP session on port 9222.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import json
import logging
import re

logger = logging.getLogger("BrowserClaw.skills.google_maps")

# ---------------------------------------------------------------------------
# Skill metadata
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GoogleMapsSkill:
    """Metadata for Google Maps skill."""
    skill_id: str = "google_maps_search"
    name: str = "Google Maps Search"
    description: str = "Search Google Maps for a query and extract location/place data"
    purpose: str = "Find business locations, ratings, and contact info from Google Maps"
    required_inputs: List[str] = field(default_factory=lambda: ["query"])
    optional_inputs: List[str] = field(default_factory=lambda: ["map_type", "limit"])
    supported_platforms: List[str] = field(default_factory=lambda: ["web"])
    prerequisites: List[str] = field(default_factory=lambda: ["live_cdp_session"])
    expected_outputs: List[str] = field(default_factory=lambda: ["place_data", "rating", "formatted_address"])
    success_conditions: List[str] = field(default_factory=lambda: ["place_identified", "data_saved"])
    failure_conditions: List[str] = field(default_factory=lambda: ["no_results", "cdp_error"])
    retry_policy: str = "retry twice, then block"
    evidence_requirements: List[str] = field(default_factory=lambda: ["place_data JSON"])
    risk_level: str = "low"

    def validate(self) -> None:
        if not self.skill_id or not self.name:
            raise ValueError("skill_id and name are required")
        if self.risk_level not in {"low", "medium", "high"}:
            raise ValueError(f"invalid risk level: {self.risk_level}")


# ---------------------------------------------------------------------------
# Deterministic CDP actions (no model calls for core navigation)
# ---------------------------------------------------------------------------

GOOGLE_MAPS_URL = "https://www.google.com/maps"

# Search intent JS - keeps DOM queries bounded
_SEARCH_JS = """(() => {
  const q = decodeURIComponent("{query}");
  const input = document.querySelector('input[aria-label*="Search"]') ||
               document.querySelector('textarea[aria-label*="Search"]') ||
               document.querySelector('.hfpx0c') ||
               document.querySelector('.m6QErb');
  if (!input) return {found: false, error: "search_box_not_found"};
  input.value = q;
  input.dispatchEvent(new Event("input", {bubbles: true}));
  const btn = document.querySelector('button[aria-label*="Search"]') ||
              document.querySelector('.searchbox-button') ||
              document.querySelector('[data-value="Search"]');
  if (btn) btn.click();
  return {found: true, query: q};
})()"""


# Place extraction JS - bounded, no full DOM dump
_PLACE_JS = """(() => {
  const results = [];
  const items = document.querySelectorAll('a.Nv2Rl') || document.querySelectorAll('.N3ULVb') || [];
  for (const item of items) {
    const title = item.getAttribute('aria-label') || item.innerText || '';
    if (title && title.length > 3) {
      results.push({title: title.substring(0, 120), source: "map_listing"});
    }
    if (results.length >= {limit}) break;
  }
  // Also try data-result-index items
  if (results.length === 0) {
    const dataItems = document.querySelectorAll('[data-result-index]');
    for (const item of dataItems) {
      const title = item.getAttribute('aria-label') || item.innerText || '';
      if (title && title.length > 3) {
        results.push({title: title.substring(0, 120), source: "data_result"});
      }
      if (results.length >= {limit}) break;
    }
  }
  return {results: results.length > 0 ? results : null, empty: results.length === 0};
})()"""


# ---------------------------------------------------------------------------
# Skill execution (CDP-only, deterministic core)
# ---------------------------------------------------------------------------

async def execute_google_maps_search(cdp, query: str, map_type: str = "search", limit: int = 5) -> Dict[str, Any]:
    """Execute Google Maps search via CDP.

    Core flow is 100% deterministic/CDP-only. Model-aided classification
    is optional and logged only; it does not affect the returned place data.
    """
    import asyncio

    results = {"query": query, "places": [], "model_aided": False, "error": None}

    try:
        # Navigate to Google Maps
        await cdp.navigate(GOOGLE_MAPS_URL, wait_sec=5.0)

        # Inject search query and submit (deterministic, no model)
        search_js = _SEARCH_JS.format(query=query.replace('"', '\\"'), limit=limit)
        nav_result = await cdp.eval_js(search_js, timeout_sec=10.0)

        if not nav_result.get("found", False):
            results["error"] = "search_box_not_found"
            return results

        # Wait for results to load
        await asyncio.sleep(3.0)

        # Extract place listings (deterministic, bounded)
        place_js = _PLACE_JS.format(limit=limit)
        place_result = await cdp.eval_js(place_js, timeout_sec=10.0)

        if place_result.get("empty", False) or not place_result.get("results"):
            results["error"] = "no_results"
            return results

        results["places"] = place_result["results"]
        results["model_aided"] = False

    except Exception as e:
        results["error"] = str(e)
        logger.error("Google Maps search error: %s", e)

    return results


# ---------------------------------------------------------------------------
# Public shim (one-liner for the skill system)
# ---------------------------------------------------------------------------

def run_google_maps_search(query: str, map_type: str = "search", limit: int = 5) -> Dict[str, Any]:
    """One-line shim: run Google Maps search via CDP.

    Returns place data dict. Falls back to empty results on failure.
    """
    from browser.cdp_engine import CDPEngine
    import asyncio

    async def _run():
        cdp = CDPEngine()
        try:
            if not await cdp.connect(url_contains="chromium"):
                return {"query": query, "places": [], "error": "cdp_not_connected"}
            return await execute_google_maps_search(cdp, query, map_type, limit)
        finally:
            try:
                await cdp.close()
            except Exception:
                pass

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# Registry integration
# ---------------------------------------------------------------------------

def register_google_maps_skill(registry) -> None:
    """Register the Google Maps skill with the provided registry."""
    from skills.base import Skill

    skill = GoogleMapsSkill()
    registry.register(skill)

    # Build a minimal handler reference (the actual CDP execution is routed
    # through the agent/bandit_supervisor pipeline; we just expose the shim)
    from .google_maps_skill import run_google_maps_search
    registry.register_handler(skill.skill_id, run_google_maps_search)