"""Tests for UiAnchorCache — offline, no browser needed."""

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers.anchor_cache import UiAnchorCache, parse_selector, DEFAULT_CACHE_PATH


def test_empty_init_no_file(tmp_path):
    cache = UiAnchorCache(cache_path=tmp_path / "missing.json")
    assert cache.stats()["entries"] == 0
    assert cache.get("fb", "anything") is None


def test_load_existing_file(tmp_path):
    data = {"facebook": {"create_post": {"selector": "[aria-label='What\\'s on your mind']",
                                         "success_count": 3}}}
    p = tmp_path / "cache.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    cache = UiAnchorCache(cache_path=p)
    entry = cache.get("facebook", "create_post")
    assert entry is not None
    assert entry["selector"] == "[aria-label='What\\'s on your mind']"
    assert entry["success_count"] == 3


def test_load_corrupt_file_ignored(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("NOT JSON!!!", encoding="utf-8")
    cache = UiAnchorCache(cache_path=p)
    assert cache.stats()["entries"] == 0


def test_save_and_reload_roundtrip(tmp_path):
    cache = UiAnchorCache(cache_path=tmp_path / "cache.json")
    cache.replace("linkedin", "submit_btn", "[aria-label='Post']", "css selector")
    # small delay so debounce doesn't swallow write
    time.sleep(0.1)
    cache2 = UiAnchorCache(cache_path=tmp_path / "cache.json")
    assert cache2.get("linkedin", "submit_btn") is not None
    assert cache2.get("linkedin", "submit_btn")["success_count"] == 1


def test_hit_increments_counter():
    cache = UiAnchorCache(cache_path=Path("/tmp/nexus_test_anchor_cache.json"))
    cache.replace("x", "new_post", "button[data-testid='tweetButtonHover']")
    time.sleep(0.1)
    cache.hit("x", "new_post", "button[data-testid='tweetButtonHover']")
    entry = cache.get("x", "new_post")
    assert entry["success_count"] == 2
    # cleanup
    cache.save()
    if Path("/tmp/nexus_test_anchor_cache.json").exists():
        Path("/tmp/nexus_test_anchor_cache.json").unlink()


def test_miss_clears_selector():
    cache = UiAnchorCache(cache_path=Path("/tmp/nexus_test_anchor_cache.json"))
    cache.replace("instagram", "stories", "[aria-label='See previous stories']")
    cache.miss("instagram", "stories")
    entry = cache.get("instagram", "stories")
    assert entry["selector"] is None
    assert entry.get("stale") is True
    Path("/tmp/nexus_test_anchor_cache.json").unlink(missing_ok=True)


def test_get_expires_after_max_success():
    from workers.anchor_cache import MAX_SUCCESS_BEFORE_REFRESH
    cache = UiAnchorCache(cache_path=Path("/tmp/nexus_test_anchor_cache.json"))
    sel = "[aria-label='like']"
    cache.replace("facebook", "like", sel)
    for _ in range(MAX_SUCCESS_BEFORE_REFRESH):
        cache.hit("facebook", "like", sel)
    assert cache.get("facebook", "like") is None
    Path("/tmp/nexus_test_anchor_cache.json").unlink(missing_ok=True)


def test_parse_selector_shorthand():
    assert parse_selector("css [aria-label*=foo]") == ("css selector", "[aria-label*=foo]")
    assert parse_selector("[data-testid='btn']") == ("css selector", "[data-testid='btn']")
    assert parse_selector("xpath //button") == ("xpath", "//button")
    assert parse_selector("") == ("css selector", "")


def test_stats_returns_counts():
    cache = UiAnchorCache(cache_path=Path("/tmp/nexus_test_anchor_cache.json"))
    cache.replace("a", "x", "sel-x")
    cache.replace("a", "y", "sel-y")
    cache.replace("b", "z", "sel-z")
    st = cache.stats()
    assert st["platforms"] == 2
    assert st["entries"] == 3
    assert "source" in st
    Path("/tmp/nexus_test_anchor_cache.json").unlink(missing_ok=True)