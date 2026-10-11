"""Hermetic tests for the read-only WhatsApp observer (core/whatsapp_observer.py)."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.whatsapp_observer import (  # noqa: E402
    WhatsAppObserver,
    find_whatsapp_tab,
)


class FakeEngine:
    def __init__(self, result=None, connected=True, raise_exc=None):
        self.result = result
        self.connected = connected
        self.raise_exc = raise_exc
        self.calls = 0

    async def eval_js(self, script, timeout_sec=None):
        self.calls += 1
        if self.raise_exc:
            raise self.raise_exc
        return self.result


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


SAMPLE = {
    "url": "https://web.whatsapp.com/",
    "title": "WhatsApp",
    "ready": True,
    "logged_in": True,
    "qr_wall": False,
    "chat_count": 2,
    "total_unread": 3,
    "chats": [
        {"name": "Alice Lead", "unread": 2, "last": " interested in pricing"},
        {"name": "Bob Lead", "unread": 1, "last": "ok thanks\n".strip()},
    ],
    "current_chat": "Alice Lead",
    "error": None,
}


def test_not_connected_without_engine():
    obs = WhatsAppObserver(None)
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert snap["status"] == "NOT_CONNECTED"
    assert snap["chats"] == []


def test_not_connected_when_engine_disconnected():
    obs = WhatsAppObserver(FakeEngine(connected=False))
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert snap["status"] == "NOT_CONNECTED"


def test_probe_string_json_is_parsed():
    eng = FakeEngine(result=json.dumps(SAMPLE))
    obs = WhatsAppObserver(eng)
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert snap["status"] == "OK"
    assert snap["logged_in"] is True
    assert snap["ready"] is True
    assert snap["total_unread"] == 3
    assert snap["chats"][0]["name"] == "Alice Lead"


def test_probe_dict_used_directly():
    obs = WhatsAppObserver(FakeEngine(result=SAMPLE))
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert snap["chat_count"] == 2
    assert snap["current_chat"] == "Alice Lead"


def test_probe_none_is_error():
    obs = WhatsAppObserver(FakeEngine(result=None))
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert snap["status"] == "ERROR"
    assert "no result" in snap["error"]


def test_probe_exception_is_error():
    obs = WhatsAppObserver(FakeEngine(raise_exc=RuntimeError("ws closed")))
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert snap["status"] == "ERROR"
    assert "ws closed" in snap["error"]


def test_max_chats_caps_and_strings_clipped():
    big = dict(SAMPLE)
    big["chats"] = [
        {"name": "n" * 500, "unread": 1, "last": "x" * 1000}
        for _ in range(100)
    ]
    obs = WhatsAppObserver(FakeEngine(result=big), max_chats=5)
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert len(snap["chats"]) == 5
    assert len(snap["chats"][0]["name"]) <= 120
    assert len(snap["chats"][0]["last"]) <= 280


def test_malformed_chats_entries_ignored():
    bad = dict(SAMPLE)
    bad["chats"] = ["not-a-dict", {"name": "ok", "unread": 1, "last": ""}, 42]
    obs = WhatsAppObserver(FakeEngine(result=bad))
    snap = run(obs.observe_once(min_interval_sec=0.0))
    assert len(snap["chats"]) == 1
    assert snap["chats"][0]["name"] == "ok"


def test_run_loop_respects_max_polls():
    eng = FakeEngine(result=SAMPLE)
    obs = WhatsAppObserver(eng)
    snaps = run(obs.run_loop(interval_sec=0.01, max_polls=3))
    assert len(snaps) == 3
    assert eng.calls == 3


def test_run_loop_stops_when_session_drops():
    eng = FakeEngine(result=SAMPLE)
    obs = WhatsAppObserver(eng)

    async def go():
        snaps = []
        async def drop_after_first():
            await asyncio.sleep(0.02)
            eng.connected = False
        task = asyncio.ensure_future(drop_after_first())
        snaps = await obs.run_loop(interval_sec=0.05, max_polls=10)
        await task
        return snaps

    snaps = run(go())
    # Stopped early rather than spinning against a dead session.
    assert len(snaps) < 10


def test_on_snapshot_callback_errors_do_not_break_loop():
    eng = FakeEngine(result=SAMPLE)
    obs = WhatsAppObserver(eng)
    seen = []

    def bad_callback(snap):
        seen.append(snap)
        raise ValueError("callback bug")

    snaps = run(obs.run_loop(interval_sec=0.01, max_polls=2,
                             on_snapshot=bad_callback))
    assert len(snaps) == 2
    assert len(seen) == 2


def test_find_whatsapp_tab_none_when_absent(monkeypatch):
    import browser.cdp_engine as cdp
    monkeypatch.setattr(cdp, "find_page_target", lambda hint: None)
    assert find_whatsapp_tab() is None


def test_find_whatsapp_tab_returns_target(monkeypatch):
    import browser.cdp_engine as cdp
    target = {"id": "t1", "url": "https://web.whatsapp.com/", "ws_url": "ws"}
    monkeypatch.setattr(
        cdp, "find_page_target",
        lambda hint: target if "whatsapp" in hint else None)
    assert find_whatsapp_tab() == target
