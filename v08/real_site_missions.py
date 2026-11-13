"""BrowserClaw V0.8 — Real public-website missions.

Missions that run the trained brain against LIVE public pages (no setup_js:
the page is already the scenario). Each mission targets a real element by its
text/aria so the brain must genuinely discover, scroll to, and verify it.

The first target is designed to validate the loop on a live page; the second
forces a real SEARCH -> SCROLL -> verify sequence below the fold.
"""

from v07.mission.mission import Mission

REAL_SITE_MISSIONS = {
    "example": Mission(
        task_id="example",
        name="Live public page (example.com)",
        description="Locate the 'More information' link on a real public page.",
        target_text="More information...",
        target_aria="",
        target_tag="a",
        setup_js="",
        expected_actions="SEARCH_TEXT -> SUCCESS",
        max_steps=12,
    ),
    "toscrape_next": Mission(
        task_id="toscrape_next",
        name="Below-the-fold pagination (books.toscrape.com)",
        description="Locate the 'next' pagination link at the bottom of a real bookshelf page.",
        target_text="next",
        target_aria="",
        target_tag="a",
        setup_js="",
        expected_actions="SEARCH_TEXT -> SCROLL -> SUCCESS",
        max_steps=12,
    ),
}

REAL_SITE_URLS = {
    "example": "https://example.com",
    "toscrape_next": "https://books.toscrape.com/",
}