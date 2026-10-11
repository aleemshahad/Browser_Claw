"""Hermetic tests for the serialized browser owner (browser/browser_owner.py)."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from browser.browser_owner import (  # noqa: E402
    BrowserBusy,
    BrowserOwner,
    TabRegistry,
)


class FakeEngine:
    """Minimal stand-in for CDPEngine: connected flag, eval_js, connect."""

    def __init__(self, url="https://facebook.com/feed/", connected=True,
                 eval_result=None, connect_results=None):
        self.connected = connected
        self.url = url
        self.eval_result = eval_result if eval_result is not None else url
        self.connect_results = list(connect_results or [])
        self.connect_calls = 0
        self.closed = 0

    async def eval_js(self, script, timeout_sec=None):
        return self.eval_result

    async def connect(self, url_contains=None):
        self.connect_calls += 1
        if self.connect_results:
            return self.connect_results.pop(0)
        return True

    async def close(self):
        self.closed += 1
        self.connected = False


def run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_healthy_true_when_probe_returns_url():
    owner = BrowserOwner(FakeEngine(url="https://x.com/home"))
    assert run(owner.healthy()) is True
    assert owner.stats()["health_failures"] == 0


def test_healthy_false_when_disconnected():
    owner = BrowserOwner(FakeEngine(connected=False))
    assert run(owner.healthy()) is False
    assert owner.stats()["health_failures"] == 1


def test_healthy_false_when_probe_raises():
    class Boom:
        connected = True

        async def eval_js(self, script, timeout_sec=None):
            raise RuntimeError("ws dead")

    owner = BrowserOwner(Boom())
    assert run(owner.healthy()) is False


def test_navigated_away_marks_stale():
    eng = FakeEngine(url="https://facebook.com/feed/")
    owner = BrowserOwner(eng)
    run(owner.healthy())
    eng.eval_result = "https://example.com/other"
    assert run(owner.healthy()) is True  # still reachable
    assert owner._stale is True
    assert owner.stats()["stale_detections"] == 1


def test_trailing_slash_and_fragment_not_stale():
    eng = FakeEngine(url="https://facebook.com/feed/")
    owner = BrowserOwner(eng)
    run(owner.healthy())
    eng.eval_result = "https://facebook.com/feed#frag"
    run(owner.healthy())
    assert owner._stale is False


def test_ensure_session_reconnects_when_stale():
    eng = FakeEngine(url="https://facebook.com/feed/",
                     connect_results=[True])
    owner = BrowserOwner(eng)
    run(owner.healthy())
    eng.eval_result = "https://other.example/"  # navigated away
    eng.connected = False  # and the old session died
    ok = run(owner.ensure_session())
    assert ok is True
    assert owner._stale is False
    assert eng.connect_calls >= 1


def test_ensure_session_bounded_attempts():
    eng = FakeEngine(connected=False, connect_results=[False, False, False])
    owner = BrowserOwner(eng, max_reconnect_attempts=3)
    ok = run(owner.ensure_session())
    assert ok is False
    # Exactly the configured budget, no unbounded loop.
    assert eng.connect_calls == 3


def test_session_serializes_two_holders():
    eng = FakeEngine()
    owner = BrowserOwner(eng)
    order = []

    async def worker(name, hold):
        async with owner.session(holder=name) as _:
            order.append(f"{name}-in")
            await asyncio.sleep(hold)
            order.append(f"{name}-out")

    async def both():
        await asyncio.gather(worker("a", 0.05), worker("b", 0.01))

    run(both())
    # Never interleaved: one fully releases before the other enters.
    assert order in (["a-in", "a-out", "b-in", "b-out"],
                     ["b-in", "b-out", "a-in", "a-out"])


def test_session_releases_lock_on_exception():
    eng = FakeEngine()
    owner = BrowserOwner(eng)

    async def boom():
        async with owner.session(holder="bad"):
            raise RuntimeError("task crashed")

    async def go():
        with pytest.raises(RuntimeError):
            await boom()
        assert owner.busy is False
        assert owner.current_holder is None

    run(go())


def test_session_timeout_raises_busy():
    eng = FakeEngine()
    owner = BrowserOwner(eng)

    async def go():
        async with owner.session(holder="long"):
            with pytest.raises(BrowserBusy):
                async with owner.session(holder="impatient", timeout_sec=0.05):
                    pass

    run(go())


def test_note_url_clears_stale():
    eng = FakeEngine()
    owner = BrowserOwner(eng)
    owner.mark_stale("test")
    owner.note_url("https://facebook.com/new")
    assert owner._stale is False
    assert owner._recorded_url == "https://facebook.com/new"


def test_tab_registry():
    reg = TabRegistry()
    eng = FakeEngine()
    owner = reg.register("social", eng)
    assert reg.get("social") is owner
    assert reg.get("missing") is None
    assert reg.any_busy() is False

    async def go():
        async with reg.get("social").session(holder="t"):
            assert reg.any_busy() is True
            assert reg.status()["social"]["busy"] is True

    run(go())
    assert reg.any_busy() is False


def test_run_exclusive_returns_factory_result():
    eng = FakeEngine()
    owner = BrowserOwner(eng)

    async def factory(e):
        return "did-work"

    assert run(owner.run_exclusive(factory, holder="t")) == "did-work"
