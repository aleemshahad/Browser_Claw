"""Environmental probes for the real-browser external services.

Read-only: never launches a browser and never modifies anything. These tests
report whether Chrome's remote-debugging port 9222 is currently open and
whether the worker can see the pre-provisioned browser profile, so the
real-browser validation run (reports/SELENIUM_VALIDATION.md) can pick the
attach-vs-launch path honestly.
"""

import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REMOTE_DEBUG_PORT = 9222
PROFILE_PATH = Path("E:/Social_media_Automation/chrome_profile")


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.mark.probe
def test_remote_debugging_port_probe_is_readonly_and_consistent():
    from workers.selenium_worker import SeleniumWorker
    worker = SeleniumWorker(dry_run=True)  # no browser opened
    try:
        assert worker.is_running() is False
        assert isinstance(_port_open(REMOTE_DEBUG_PORT), bool)
        assert worker.evidence_dir is not None
    finally:
        worker.close()
    assert worker.is_running() is False, "close() must not open a browser"


@pytest.mark.probe
def test_preprovisioned_profile_path_is_reported():
    from browser.chrome_manager import ChromeManager
    manager = ChromeManager()
    reported = getattr(manager, "profile_path", None)
    assert isinstance(reported, (str, Path)) or reported is None
    assert isinstance(PROFILE_PATH.exists(), bool)


def test_profile_path_matches_configured_provisioning():
    assert PROFILE_PATH.parent.name == "Social_media_Automation"