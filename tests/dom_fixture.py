"""Real-browser test harness.

Serves the HTML fixtures in ``tests/fixtures/`` on a loopback HTTP port and
drives them through the *production* CDP stack: the same ``CDPEngine``, the
same ``semantic_finder``, the same ``BanditSupervisor`` a live cycle uses.
Only the page itself is a fixture.

This is what stands between "the unit tests pass" and "it actually works in a
browser": the two bugs that motivated it (X's Schedule button being clicked
instead of Post, and a Facebook image that was assigned to the file input but
never rendered) were both invisible to the mock-based suite.

Browser policy is honoured exactly as BrowserClaw honours it: the existing Chrome on
port 9222 is attached to; no browser is launched, and only the tab this module
opened is ever closed.
"""

import asyncio
import http.server
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict

import pytest

from browser.cdp_engine import CDPEngine, close_tab, find_page_target, open_tab

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

CDP_HOST = "127.0.0.1"
CDP_PORT = 9222


def cdp_reachable() -> bool:
    """A fast probe so the whole module can skip cleanly when Chrome is down.

    Connection-refused answers in well under a second on every platform this
    project runs on, so the skip is instant rather than a socket timeout.
    """
    try:
        with urllib.request.urlopen(
                f"http://{CDP_HOST}:{CDP_PORT}/json/version", timeout=2) as resp:
            resp.read()
        return True
    except Exception:
        return False


# The skip decision is made once, at collection time. If Chrome is not running
# these tests are *skipped*, never failed: a CI runner has no browser, and a
# developer's Chrome being closed is not a regression. The message says how to
# opt in, so "skipped" is never mistaken for "passed".
SKIP_REASON = (
    "Chrome is not reachable on 127.0.0.1:9222. These tests drive the real "
    "CDP stack against local DOM fixtures and therefore need a running "
    "Chrome. Start it with:\n"
    "  chrome.exe --remote-debugging-port=9222 "
    "--user-data-dir=E:\\\\Social_media_Automation\\\\chrome_profile\n"
    "then re-run:  python -m pytest tests/test_dom_integration.py -v"
)

requires_chrome = pytest.mark.skipif(not cdp_reachable(), reason=SKIP_REASON)


class _FixtureHandler(http.server.SimpleHTTPRequestHandler):
    """Serves the fixture pages, and stays silent about it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FIXTURES_DIR), **kwargs)

    def log_message(self, *args):
        pass


class FixtureServer:
    """Loopback HTTP server for the fixture pages. Stdlib only.

    Ephemeral port, bound to 127.0.0.1 so it is never reachable from the
    network. Stopped in stop() so a test run leaves nothing behind.
    """

    def __init__(self):
        self._httpd = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), _FixtureHandler)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    def url_for(self, page: str) -> str:
        return f"{self.base_url}/{page}"

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        # The port is open but the first request still has to answer.
        with urllib.request.urlopen(self.url_for("x_composer.html"),
                                    timeout=5) as resp:
            resp.read()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def open_fixture_tab(server: FixtureServer, page: str) -> Dict[str, object]:
    """Open a fixture tab and discover its CDP target. Synchronous half.

    Opening the tab and finding it in the target list are plain HTTP calls, so
    they happen here. Attaching the engine and waiting for the page are CDP
    calls and live in :func:`connect_fixture`, which must run inside an async
    context. Splitting them keeps the sync part reusable without forcing every
    caller to manage coroutines.
    """
    url = server.url_for(page)
    assert open_tab(url), f"could not open a tab for {url}"

    target = None
    for _ in range(20):
        target = find_page_target(f"127.0.0.1:{server.port}")
        if target:
            break
        time.sleep(0.25)
    assert target, "the fixture tab never appeared in the target list"

    return {"engine": CDPEngine(), "target": target, "target_id": target["id"]}


async def connect_fixture(opened: Dict[str, object]) -> "CDPEngine":
    """Attach the production engine to the discovered tab and wait for it."""
    engine = opened["engine"]
    assert await engine.connect(target=opened["target"]), \
        f"could not attach to {opened['target'].get('url')}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if await engine.eval_js("document.readyState") == "complete":
            break
        await asyncio.sleep(0.2)
    return engine


async def close_fixture(opened: Dict[str, object]) -> None:
    """Engine first, then the tab it was attached to."""
    engine = opened.get("engine")
    if engine is not None:
        try:
            await engine.close()
        except Exception:
            pass
    target_id = opened.get("target_id")
    if target_id:
        close_tab(str(target_id))


def attach_banner_supervisor(engine: CDPEngine):
    """A supervisor wired to the real engine but with a shell contract.

    Mirrors `make_supervisor` in test_retry_budget.py: the contract body is
    inert, only `engine` is real, and that is the point.
    """
    from agent.bandit_supervisor import BanditSupervisor
    from schema.contracts import ActionContract, AtomicStep

    contract = ActionContract(
        contract_id="dom-fixture",
        target_platform="facebook",
        steps=[AtomicStep(step_id=1, action="CLICK", locators=[],
                          payload={}, assertion="VERIFIED", timeout_sec=1.0)],
    )
    return BanditSupervisor(engine, contract)
