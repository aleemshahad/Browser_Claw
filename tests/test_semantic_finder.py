"""The semantic finder's browser-side search, executed for real.

`_click_matching` used to pick the *smallest* element whose label merely
contained a trigger word. On a Facebook feed that is a per-post overflow button
labelled "Actions for this post by <name>": it is ~32px, it contains "post", and
so it deterministically beat the real composer trigger on every retry. The
failure looked like a flaky platform ("could not open a composer") rather than
a ranking bug, which is why it survived.

These tests run the exact JavaScript that ships inside a minimal DOM shim, so
they assert the ranking behaviour rather than a paraphrase of it.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from core.semantic_finder import (
    PUBLISH_DISQUALIFIERS,
    TRIGGER_DISQUALIFIERS,
    TRIGGER_WORDS,
    _match_script,
)

NODE = shutil.which("node")
requires_node = pytest.mark.skipif(NODE is None, reason="node is not installed")

# A tiny DOM shim: enough of Element/Document for the search script and nothing
# more. Rect is [left, top, width, height]; the viewport is 1280x800.
#
# `elementFromPoint` is a real geometric hit test (smallest box containing the
# point wins), because that is the one browser behaviour the finder genuinely
# depends on. An earlier version of this shim returned a fixed element, which
# silently made every candidate after the first one fail the `hit === el` gate
# and made the whole suite look like the ranking was broken.
SHIM = r"""
function makeEl(d) {
  return {
    innerText: d.innerText || "",
    _attrs: d.attrs || {},
    _rect: d.rect,
    occluded: !!d.occluded,
    getAttribute: function (n) { return this._attrs[n] === undefined ? null : this._attrs[n]; },
    getBoundingClientRect: function () {
      var r = this._rect;
      return {left: r[0], top: r[1], width: r[2], height: r[3],
              right: r[0] + r[2], bottom: r[1] + r[3]};
    },
    scrollIntoView: function () {},
    contains: function (other) { return other === this; }
  };
}

// A sentinel that is deliberately not any element, to model an overlay sitting
// on top of the candidate: the hit test resolves to it, so the finder must
// reject the candidate.
const OVERLAY = {__overlay: true, contains: function () { return false; }};

global.window = {innerWidth: 1280, innerHeight: 800};
global.document = {
  elements: [],
  querySelectorAll: function () { return this.elements; },
  elementFromPoint: function (x, y) {
    let best = null, bestArea = Infinity;
    for (const e of this.elements) {
      const r = e._rect;
      if (r[2] <= 0 || r[3] <= 0) continue;
      if (x < r[0] || x > r[0] + r[2] || y < r[1] || y > r[1] + r[3]) continue;
      const area = r[2] * r[3];
      if (area < bestArea) { best = e; bestArea = area; }
    }
    if (!best) return null;
    if (best.occluded) return OVERLAY;
    return best;
  }
};
"""


def run_search(elements, words, disqualifiers=(), selector="[role='button'], button, a, div"):
    """Execute the shipped JS against a stubbed DOM and return its result."""
    payload = {"elements": elements, "words": list(words),
               "disqualifiers": list(disqualifiers), "selector": selector}
    path = Path(tempfile.gettempdir()) / "nexus_finder_dom_test.js"
    path.write_text(
        "const DATA = " + json.dumps(payload) + ";\n"
        + SHIM + "\n"
        "document.elements = DATA.elements.map(makeEl);\n"
        "process.stdout.write(JSON.stringify(eval("
        + json.dumps(_match_script(selector, words, disqualifiers)) + ")));\n",
        encoding="utf-8",
    )
    try:
        result = subprocess.run([NODE, str(path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    finally:
        path.unlink(missing_ok=True)


@requires_node
def test_trigger_search_picks_the_composer_not_the_post_overflow_menu():
    """The exact regression: both candidates are legal matches for "post"."""
    elements = [
        # Facebook's per-post overflow menu: small, and labelled with "post".
        {"rect": [870, 330, 34, 34],
         "attrs": {"aria-label": "Actions for this post by Muhammad Faheem"}},
        # The real collapsed composer box near the top of the feed.
        {"rect": [400, 120, 480, 90],
         "innerText": "What's on your mind?",
         "attrs": {"aria-label": "What's on your mind, Muhammad?"}},
    ]
    chosen = run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS)
    assert chosen is not None
    assert "mind" in chosen["label"].lower(), chosen
    assert "actions for this post" not in chosen["label"].lower()


@requires_node
def test_trigger_search_ignores_overflow_menus_entirely():
    """With only overflow menus on screen, nothing is a valid trigger."""
    elements = [
        {"rect": [870, 330, 34, 34],
         "attrs": {"aria-label": "Actions for this post by Muhammad Sajjad"}},
        {"rect": [870, 410, 34, 34],
         "attrs": {"aria-label": "Actions for this post by Microsoft Azure"}},
    ]
    assert run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS) is None


@requires_node
def test_create_a_post_button_is_usable_when_it_is_the_only_candidate():
    elements = [{"rect": [700, 100, 120, 40], "innerText": "Create a post"}]
    chosen = run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS)
    assert chosen is not None
    assert "create a post" in chosen["label"].lower()


@requires_node
def test_specific_word_outranks_the_generic_one_regardless_of_size():
    """"mind" must beat a smaller element that only matches the generic "post"."""
    elements = [
        {"rect": [10, 500, 30, 30], "innerText": "Pin post"},
        {"rect": [300, 100, 500, 80],
         "innerText": "What's on your mind?", "attrs": {"aria-label": "on your mind"}},
    ]
    chosen = run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS)
    assert chosen is not None
    assert "mind" in chosen["label"].lower(), chosen


@requires_node
def test_smallest_wins_only_among_equally_specific_matches():
    """The old tiebreak still works where it is safe: two "start a post" links."""
    elements = [
        {"rect": [300, 100, 200, 60], "innerText": "Start a post"},
        {"rect": [900, 700, 60, 24], "innerText": "Start a post"},
    ]
    chosen = run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS)
    assert chosen is not None
    assert chosen["x"] == 930 and chosen["y"] == 712, chosen


@requires_node
def test_offscreen_candidate_is_rejected():
    """A duplicate label below the fold must never be clicked."""
    elements = [
        {"rect": [300, 100, 500, 80], "innerText": "What's on your mind?"},
        {"rect": [300, 1400, 500, 80], "innerText": "What's on your mind?"},
    ]
    chosen = run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS)
    assert chosen is not None
    assert 100 <= chosen["y"] < 500, chosen


@requires_node
def test_publish_search_does_not_open_a_post_action_menu():
    """A post's overflow button is a div[role=button] labelled with "post"."""
    elements = [
        {"rect": [870, 330, 34, 34],
         "attrs": {"aria-label": "Actions for this post by Muhammad Faheem"}},
        {"rect": [640, 700, 100, 40], "innerText": "Post"},
    ]
    chosen = run_search(elements, ("post", "publish", "tweet", "share"),
                        PUBLISH_DISQUALIFIERS, selector="[role='button'], button")
    assert chosen is not None
    assert chosen["label"].strip().lower() == "post", chosen


@requires_node
def test_publish_search_prefers_post_over_schedule_post():
    """X offers both "Post" and "Schedule post"; scheduling is not publishing.

    Matching is a substring test, so "Schedule post" contains "post" and was a
    legal candidate. Being a smaller secondary control it won the area tiebreak,
    so a live cycle clicked it and queued the draft for later while reporting
    that the post had gone out.
    """
    elements = [
        {"rect": [640, 700, 88, 36], "innerText": "Post"},
        {"rect": [540, 700, 74, 32], "innerText": "Schedule post"},
    ]
    chosen = run_search(elements, ("post", "publish", "tweet", "share"),
                        PUBLISH_DISQUALIFIERS, selector="[role='button'], button")
    assert chosen is not None
    assert "schedule" not in chosen["label"].lower(), chosen
    assert chosen["label"].strip().lower() == "post", chosen


@requires_node
def test_schedule_post_still_matches_when_it_is_the_only_option():
    """Excluding "schedule" must not make an unpublishable composer clickable.

    If every publish candidate is disqualified the finder has to report failure
    rather than fall through to the control we just excluded.
    """
    elements = [
        {"rect": [540, 700, 74, 32], "innerText": "Schedule post"},
    ]
    chosen = run_search(elements, ("post", "publish", "tweet", "share"),
                        PUBLISH_DISQUALIFIERS, selector="[role='button'], button")
    assert chosen is None, chosen


@requires_node
def test_zero_size_and_occluded_candidates_are_rejected():
    """A collapsed element, or one behind an overlay, must lose to a real one."""
    elements = [
        {"rect": [0, 0, 0, 0], "innerText": "What's on your mind?"},
        {"rect": [300, 100, 400, 60], "innerText": "What's on your mind?",
         "occluded": True},
        {"rect": [640, 700, 120, 40], "innerText": "Create a post"},
    ]
    chosen = run_search(elements, TRIGGER_WORDS, TRIGGER_DISQUALIFIERS)
    assert chosen is not None
    assert "create a post" in chosen["label"].lower(), chosen


def test_disqualifiers_cover_the_known_overflow_labels():
    """Guards against a future edit dropping the phrase that caused the bug."""
    blob = " ".join(TRIGGER_DISQUALIFIERS)
    assert "actions for this post" in blob
    assert any("post" in d for d in TRIGGER_DISQUALIFIERS)


def test_trigger_words_are_ordered_most_specific_first():
    """Word order is the ranking, so it must stay deliberate."""
    assert TRIGGER_WORDS.index("mind") < TRIGGER_WORDS.index("post")
    assert TRIGGER_WORDS.index("create a post") < TRIGGER_WORDS.index("post")
