"""BrowserClaw V0.7 — Rule-Based Real-Browser Policy

Deterministic controller used as the default driver of the real-browser loop.
The frozen V0.6 Q-network collapsed onto WAIT (argmax ~0.93-1.12), so it cannot
solve the real missions; the model stays frozen for research/analysis while
this policy operates the browser.

Design (verified on the real test page, s1-s10):
  - stale flag      -> REFIND_ELEMENT (re-attach, clears page_stale/page_changed)
  - page not loaded -> WAIT
  - not clickable   -> WAIT (loading overlay / blocked interaction -> settle)
  - element found but below viewport -> SCROLL (s2/s7 off-screen case)
  - then a one-each search cycle: SEARCH_TEXT -> SEARCH_ARIA -> SCROLL -> WAIT
  - cycle exhausted -> REFIND_ELEMENT to re-attach, then repeat

GOAL is still decided by the environment's Planner gate: it requires an actual
successful SEARCH_TEXT/SEARCH_ARIA/REFIND (discovery) *and* a visible, clickable
target with no stale error. This policy only proposes actions; it never stamps
success itself.

The decision only consumes the same 13-feature vector the brain uses, so the
real-browser env interface is unchanged (`decide(vec) -> (action, q)`).
"""

from typing import Dict, Tuple

import numpy as np

from v07.brain.v06.loader import ACTION_NAMES


class RuleBasedAgent:
    """Deterministic, stateful controller exposing the brain duck-type."""

    name = "RuleBasedAgent"

    def __init__(self):
        self._q = {a: 0.0 for a in ACTION_NAMES}
        self.on_episode_start()

    def __str__(self):
        return "RuleBasedAgent (deterministic real-browser policy)"

    def on_episode_start(self):
        self._searched_text = False
        self._searched_aria = False
        self._scrolled = False
        self._waited = False
        self._reset_cycle = False

    def action_name(self, index: int) -> str:
        return ACTION_NAMES[index]

    def decide(self, state_vec: np.ndarray) -> Tuple[int, Dict[str, float]]:
        from v07.brain.state_encoder import StateEncoder
        f = StateEncoder().describe(state_vec)

        if f.get("stale_error", 0.0) > 0.5:
            return self._pick("REFIND_ELEMENT")

        if f.get("page_loaded", 1.0) < 0.5:
            return self._pick("WAIT")

        if f.get("not_clickable", 0.0) > 0.5 and not self._waited:
            return self._pick("WAIT")

        count, visible = f.get("element_count", 0.0), f.get("element_visible", 0.0)
        if count > 0.0 and visible < 0.5 and not self._scrolled:
            self._scrolled = True
            return self._pick("SCROLL")

        if not self._searched_text:
            self._searched_text = True
            return self._pick("SEARCH_TEXT")

        if not self._searched_aria:
            self._searched_aria = True
            return self._pick("SEARCH_ARIA")

        if not self._scrolled:
            self._scrolled = True
            return self._pick("SCROLL")

        if not self._waited:
            self._waited = True
            return self._pick("WAIT")

        # One full probing cycle done without success: re-attach the page and
        # restart the cycle (re-searches set the discovery flag once an element
        # actually matches; a stale/page-changed state is cleared by REFIND).
        self.on_episode_start()
        self._reset_cycle = True
        return self._pick("REFIND_ELEMENT")

    def _pick(self, action_name: str) -> Tuple[int, Dict[str, float]]:
        idx = ACTION_NAMES.index(action_name)
        q = dict(self._q)
        q[action_name] = 1.0
        return idx, q