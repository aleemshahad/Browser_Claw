"""Google Maps playbook: deterministic read-only search and place extraction."""

from skills.playbook import Playbook, PlaybookStep

PLACES_JS = """(() => {
  const links = Array.from(document.querySelectorAll('a.hfpxzc, a[href*="/maps/place/"]'));
  const seen = new Set(); const out = [];
  for (const a of links) {
    const card = a.closest('div[role="article"], div[role="listitem"]') || a;
    const name = (a.getAttribute('aria-label') || card.innerText || '').split('\\n')[0].trim();
    const url = a.href || '';
    if (!name || !url || seen.has(url)) continue;
    seen.add(url);
    const text = (card.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 300);
    out.push({name, url, snippet: text});
    if (out.length >= 40) break;
  }
  return out;
})()"""

PLAYBOOK = Playbook(
    skill_id="gmaps.search",
    platform="gmaps",
    name="Search Google Maps and extract places",
    description=(
        "Open an already-authenticated Google Maps session, search a query and "
        "extract visible place cards. Read-only: no login or account automation."
    ),
    url="https://www.google.com/maps/search/{query}",
    mode="direct",
    risk_level="low",
    inputs=("query",),
    outputs=("places.json", "screenshot"),
    steps=(
        PlaybookStep(
            action="NAVIGATE", text_key="query",
            note="Query is URL-encoded by the executor before navigation.",
        ),
        PlaybookStep(
            action="WAIT_UNTIL", selector="input#searchboxinput",
            fallback_selectors=("input[aria-label='Search Google Maps']", "input[name='q']"),
            timeout_sec=25.0,
        ),
        PlaybookStep(
            action="VERIFY", condition="MAPS_RESULTS",
            js="document.querySelectorAll('a.hfpxzc, a[href*=\"/maps/place/\"]').length > 0",
            timeout_sec=25.0,
            note="No claim of success without visible place cards.",
        ),
        PlaybookStep(action="EXTRACT", js=PLACES_JS, text_key="places_json"),
        PlaybookStep(action="SCREENSHOT", text_key="screenshot_path"),
    ),
)
