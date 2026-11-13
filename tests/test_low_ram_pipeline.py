"""Low-RAM pipeline smoke test.

Validates that the workers package and core/state_manager load correctly,
that SystemOSWorker can run a platform-appropriate command, that
DesktopVisionWorker can capture and downscale a screenshot into a small JPEG,
and that AlertBridge is importable without heavy deps.

Runs on a Core 2 Quad / 4 GB RAM target — minimal memory footprint required.
"""

import base64
import os
import sys
import time
from pathlib import Path

# Add repo root to path so imports work from any CWD
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SNAPSHOT_DIR = ROOT / "tmp_snapshots"
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

checks_passed = 0
checks_total = 0


def check(name: str, condition: bool, detail: str = "") -> bool:
    global checks_passed, checks_total
    checks_total += 1
    if condition:
        checks_passed += 1
        tag = "PASS"
    else:
        tag = "FAIL"
    print(f"  [{tag}] {name}" + (f"  -- {detail}" if detail else ""))
    return condition


# ------------------------------------------------------------------
# RSS baseline
# ------------------------------------------------------------------
print("=" * 60)
print("BrowserClaw Low-RAM Pipeline Smoke Test")
print("=" * 60)

start_rss = None
try:
    import psutil
    start_rss = psutil.Process(os.getpid()).memory_info().rss
    print(f"Start RSS: {start_rss / 1024 / 1024:.1f} MB")
except ImportError:
    print("psutil not available — skipping RSS tracking")

# ------------------------------------------------------------------
# STEP 1 — Import core state manager
# ------------------------------------------------------------------
print("\n[1] core.state_manager")
try:
    from core.state_manager import SystemStateManager, EventBus, SystemPhase
    sm = SystemStateManager()
    check("singleton instance", sm is SystemStateManager())
    check("initial phase is IDLE", sm.phase == SystemPhase.IDLE)
    check("initial mode is IDLE", sm.current_mode == "IDLE")
    check("initial step is NONE", sm.active_step == "NONE")
    check("no escalation pending", not sm.escalation_pending)
    check("last_snapshot_path is None", sm.last_snapshot_path is None)

    sm.set_mode("TRADE", step="ENTRY")
    check("mode updated to TRADE", sm.current_mode == "TRADE")
    check("step updated to ENTRY", sm.active_step == "ENTRY")

    count = sm.increment_retry("order_42")
    check("retry count incremented to 1", count == 1)
    check("should not escalate at 1/3", not sm.should_escalate("order_42"))

    sm.increment_retry("order_42")
    sm.increment_retry("order_42")
    check("should escalate at 3/3", sm.should_escalate("order_42"))

    sm.reset_retry("order_42")
    check("retry reset to 0 after reset", sm.get_retry_count("order_42") == 0)

    snapshot = sm.get_snapshot()
    check("snapshot has current_mode", "current_mode" in snapshot)
    check("snapshot has escalation_pending", "escalation_pending" in snapshot)
    check("snapshot has retry_counters", "retry_counters" in snapshot)

    sm.mark_escalation("/tmp/fail.jpg", "Test escalation")
    check("escalation set pending", sm.escalation_pending)
    check("phase is PAUSED after escalation", sm.phase == SystemPhase.PAUSED)
    check("last_snapshot_path stored", sm.last_snapshot_path == "/tmp/fail.jpg")

    sm.clear_escalation()
    check("escalation cleared", not sm.escalation_pending)

    sm.reset()
    check("reset clears mode", sm.current_mode == "IDLE")
    check("reset clears step", sm.active_step == "NONE")
    check("reset clears escalation", not sm.escalation_pending)

    print("  [OK] core.state_manager — all checks passed")

except Exception as exc:
    check("core.state_manager import+basic ops", False, str(exc))

# ------------------------------------------------------------------
# STEP 2 — Import workers
# ------------------------------------------------------------------
print("\n[2] workers package imports")
workers_ok = True
try:
    from workers.desktop_vision_worker import DesktopVisionWorker
    from workers.system_os_worker import SystemOSWorker
    from workers.alert_bridge import AlertBridge
    check("all worker classes import", True)
except Exception as exc:
    workers_ok = False
    check("all worker classes import", False, str(exc))

# ------------------------------------------------------------------
# STEP 3 — SystemOSWorker
# ------------------------------------------------------------------
print("\n[3] SystemOSWorker")
if workers_ok:
    try:
        wos = SystemOSWorker()
        if sys.platform == "win32":
            cmd_result = wos.run_cmd("echo NEXUS_OS_OK && ver")
        else:
            cmd_result = wos.run_cmd("echo NEXUS_OS_OK && uname -a")
        ok = cmd_result.get("ok", False)
        stdout = (cmd_result.get("stdout") or "").strip()
        check("run_cmd returns ok", ok, f"stdout={stdout!r}")
        check("output contains NEXUS_OS_OK", "NEXUS_OS_OK" in stdout, f"stdout={stdout!r}")

        file_result = wos.write_file(str(SNAPSHOT_DIR / "test.txt"), "hello BrowserClaw")
        check("write_file succeeds", file_result.get("ok"))
        read_result = wos.read_file(str(SNAPSHOT_DIR / "test.txt"))
        check("read_file returns content", read_result.get("ok") and "hello BrowserClaw" in read_result.get("content", ""))
        del_result = wos.delete_path(str(SNAPSHOT_DIR / "test.txt"))
        check("delete_file succeeds", del_result.get("ok"))

        ls_result = wos.list_dir(str(ROOT))
        check("list_dir succeeds", ls_result.get("ok"))
    except Exception as exc:
        check("SystemOSWorker full suite", False, str(exc))
else:
    check("SystemOSWorker skipped (import failed)", False)

# ------------------------------------------------------------------
# STEP 4 — DesktopVisionWorker screenshot
# ------------------------------------------------------------------
print("\n[4] DesktopVisionWorker screenshot")
if workers_ok:
    try:
        wvis = DesktopVisionWorker(
            max_dim=720,
            jpeg_quality=40,
            snapshot_dir=str(SNAPSHOT_DIR),
        )
        save_path = str(SNAPSHOT_DIR / f"screenshot_{int(time.time()*1000)}.jpg")
        raw_bytes = wvis.capture_screen(save_path=save_path)

        # Check we got real JPEG bytes (not an error dict or empty)
        is_error = isinstance(raw_bytes, dict)
        is_empty = raw_bytes == b""
        is_err_prefix = raw_bytes.startswith(b"ERROR:")
        check("capture_screen returns non-empty bytes", not is_error and not is_empty and not is_err_prefix)

        if not is_error and not is_empty and not is_err_prefix:
            file_exists = os.path.isfile(save_path)
            check("JPEG file exists on disk", file_exists)
            if file_exists:
                sz = os.path.getsize(save_path)
                check(f"JPEG size under 150 KB (got {sz / 1024:.1f} KB)", sz < 150 * 1024)
        else:
            preview = raw_bytes[:120] if raw_bytes else b"(empty)"
            check("capture reason logged", False, repr(preview))

        # Test coordinate helper fallback (pyautogui may not be installed)
        screen = wvis.get_screen_size()
        if screen.get("ok"):
            check("get_screen_size works", screen.get("width", 0) > 0)
        else:
            print(f"  [INFO] get_screen_size unavailable: {screen.get('error', '?')}")

        # Test diagnose_error
        diag = wvis.diagnose_error("smoke_test")
        check("diagnose_error returns ok dict", diag.get("ok"))

    except Exception as exc:
        check("DesktopVisionWorker full suite", False, str(exc))
else:
    check("DesktopVisionWorker skipped (import failed)", False)

# ------------------------------------------------------------------
# STEP 5 — AlertBridge
# ------------------------------------------------------------------
print("\n[5] AlertBridge")
if workers_ok:
    try:
        bridge = AlertBridge()
        webhook = os.getenv("DISCORD_WEBHOOK_URL", "")
        if webhook:
            ok = bridge.send_discord(":white_check_mark: BrowserClaw smoke test OK")
            check("send_discord with real webhook", ok)
        else:
            check("send_discord skipped (no DISCORD_WEBHOOK_URL)", True, "env var not set")
        check("AlertBridge instantiate without crash", True)
    except Exception as exc:
        check("AlertBridge suite", False, str(exc))
else:
    check("AlertBridge skipped (import failed)", False)

# ------------------------------------------------------------------
# STEP 6 — Memory delta
# ------------------------------------------------------------------
print("\n[6] Memory footprint")
end_rss = None
try:
    import psutil
    end_rss = psutil.Process(os.getpid()).memory_info().rss
    delta = end_rss - start_rss
    delta_mb = delta / 1024 / 1024
    end_mb = end_rss / 1024 / 1024
    print(f"  End RSS : {end_mb:.1f} MB")
    print(f"  Delta   : {delta_mb:.1f} MB")
    if delta_mb > 200:
        check("RSS delta under 200 MB", False, f"{delta_mb:.1f} MB — warned")
    else:
        check("RSS delta under 200 MB", True)
except ImportError:
    check("RSS tracking skipped (psutil unavailable)", True)

# ------------------------------------------------------------------
# Final result
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print(f"Results: {checks_passed}/{checks_total} checks passed")
if checks_passed == checks_total:
    print("ALL CHECKS PASSED")
    sys.exit(0)
else:
    print(f"FAILED: {checks_total - checks_passed} check(s) did not pass")
    sys.exit(1)
