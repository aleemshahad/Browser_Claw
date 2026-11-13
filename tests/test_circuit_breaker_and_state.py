"""Offline tests for the anti-loop guards: breaker, mission state, error hygiene.

Three regressions are pinned here, each of which was observed live rather than
imagined:

  * an unbounded retry loop (a cycle that fails forever and keeps re-prompting
    Gemini) -- guarded by `core/circuit_breaker.py`;
  * state amnesia (a banner that was already generated being generated again
    because nothing recorded that it existed) -- guarded by
    `core/mission_state.py`;
  * unreadable failures (a broken verifier indistinguishable from a missing
    element, and raw tracebacks handed to a model) -- guarded by
    `core/diagnostics.py`.

No browser is involved: every test drives the production code paths directly and
asserts on what they would have sent to Chrome.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import diagnostics
from core.circuit_breaker import CircuitBreaker, CircuitOpen
from core.mission_state import (
    ARTIFACT_IMAGE_PATH,
    STEP_IMAGE_GENERATED,
    STEP_IMAGE_SAVED,
    MissionState,
)


# ---------------------------------------------------------------------------
# 1. Hard circuit breaker
# ---------------------------------------------------------------------------


def test_breaker_trips_on_the_third_consecutive_failure():
    """Three strikes is the hard stop the brief specifies."""
    breaker = CircuitBreaker(max_strikes=3)

    assert breaker.record_failure("platform:facebook", "composer never opened") == {}
    assert breaker.record_failure("platform:facebook", "composer never opened") == {}
    escalation = breaker.record_failure("platform:facebook", "composer never opened")

    assert escalation, "the third consecutive failure must trip"
    assert escalation["strikes"] == 3
    assert escalation["kind"] == "CIRCUIT_OPEN"
    assert "composer never opened" in escalation["reason"]
    assert breaker.is_tripped("platform:facebook")


def test_a_success_clears_the_strikes():
    """Only *consecutive* failures count, so flakiness is not punished."""
    breaker = CircuitBreaker(max_strikes=3)

    breaker.record_failure("platform:x", "click missed")
    breaker.record_failure("platform:x", "click missed")
    breaker.record_success("platform:x")
    assert breaker.strikes_for("platform:x") == 0

    # Two more failures after the recovery must still not trip.
    breaker.record_failure("platform:x", "click missed")
    breaker.record_failure("platform:x", "click missed")
    assert not breaker.is_tripped("platform:x")


def test_a_tripped_breaker_refuses_further_work():
    """Once latched, further attempts raise instead of quietly re-running."""
    breaker = CircuitBreaker(max_strikes=1)
    breaker.record_failure("platform:x", "boom")

    with pytest.raises(CircuitOpen) as excinfo:
        breaker.guard("platform:x")
    assert "CIRCUIT BREAKER OPEN" in str(excinfo.value)
    assert "boom" in str(excinfo.value)
    # The record rides along so a caller can log the full escalation.
    assert excinfo.value.record["key"] == "platform:x"


def test_the_revert_runs_once_and_before_the_raise():
    """Reverting to the last stable checkpoint is the breaker's own job."""
    calls = []
    breaker = CircuitBreaker(max_strikes=2,
                             revert=lambda record: calls.append(record))

    breaker.record_failure("cycle", "first")
    assert calls == [], "no revert before the threshold"

    breaker.record_failure("cycle", "second")
    assert len(calls) == 1
    assert calls[0]["key"] == "cycle"

    # Further failures on a latched breaker must not revert again.
    breaker.record_failure("cycle", "third")
    breaker.record_failure("cycle", "fourth")
    assert len(calls) == 1, "the checkpoint restore must not repeat"


def test_a_failed_revert_does_not_unlatch_the_breaker():
    """A broken restore still leaves the run stopped; stopping matters most."""
    def boom(record):
        raise RuntimeError("checkpoint store is gone")

    breaker = CircuitBreaker(max_strikes=1, revert=boom)
    breaker.record_failure("cycle", "unrecoverable")

    assert breaker.is_tripped("cycle"), "the breaker must stay open"
    with pytest.raises(CircuitOpen):
        breaker.guard("cycle")


def test_strikes_survive_a_restart(tmp_path):
    """A restart must not launder a condition that already failed three times."""
    path = tmp_path / "breaker.json"

    first = CircuitBreaker(path, max_strikes=3)
    first.record_failure("platform:facebook", "composer never opened")
    first.record_failure("platform:facebook", "composer never opened")
    assert not first.is_tripped("platform:facebook")

    # A brand new process reads the same file.
    second = CircuitBreaker(path, max_strikes=3)
    assert second.strikes_for("platform:facebook") == 2
    assert second.record_failure("platform:facebook", "composer never opened")


def test_a_latched_breaker_survives_a_restart_and_still_blocks(tmp_path):
    path = tmp_path / "breaker.json"
    first = CircuitBreaker(path, max_strikes=1)
    first.record_failure("cycle", "no platform published")

    second = CircuitBreaker(path, max_strikes=1)
    assert second.is_tripped(), "the new process must inherit the open breaker"
    with pytest.raises(CircuitOpen):
        second.guard("cycle")
    with pytest.raises(CircuitOpen):
        second.guard()  # the global question the run loop asks


def test_rearm_is_the_only_way_back(tmp_path):
    path = tmp_path / "breaker.json"
    breaker = CircuitBreaker(path, max_strikes=1)
    breaker.record_failure("cycle", "boom")
    assert breaker.is_tripped()

    breaker.close("cycle")
    assert not breaker.is_tripped()
    assert breaker.strikes_for("cycle") == 0
    # And the re-arm is persisted, so it does not come back on restart.
    assert not CircuitBreaker(path, max_strikes=1).is_tripped()


def test_a_corrupt_breaker_file_does_not_crash_the_run(tmp_path):
    path = tmp_path / "breaker.json"
    path.write_text("{not json", encoding="utf-8")
    breaker = CircuitBreaker(path, max_strikes=3)
    assert breaker.strikes == {}
    assert not breaker.is_tripped()


def test_independent_keys_do_not_trip_each_other():
    breaker = CircuitBreaker(max_strikes=2)
    breaker.record_failure("platform:facebook", "a")
    breaker.record_failure("platform:x", "b")
    assert breaker.strikes_for("platform:facebook") == 1
    assert breaker.strikes_for("platform:x") == 1
    assert not breaker.is_tripped()


# ---------------------------------------------------------------------------
# 2. Mission state: the amnesia guard
# ---------------------------------------------------------------------------


def _write_png(path: Path, nbytes: int = 4096) -> Path:
    """A file with real content; only its existence and size are checked."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * nbytes)
    return path


def test_a_saved_image_is_never_regenerated(tmp_path):
    """The exact amnesia case: an image exists, so no second prompt is sent."""
    state = MissionState(tmp_path / "mission_state.json", "m1")
    image = _write_png(tmp_path / "banner.png")

    assert state.mark_image_ready(str(image), source="generated") is True
    assert state.is_done(STEP_IMAGE_GENERATED)
    assert state.get_artifact(ARTIFACT_IMAGE_PATH) == str(image.resolve())
    assert state.recoverable_image_path() == str(image.resolve())


def test_a_flag_is_never_set_for_a_file_that_does_not_exist(tmp_path):
    """Otherwise the cycle skips generation forever and attaches nothing."""
    state = MissionState(tmp_path / "mission_state.json", "m1")

    assert state.mark_image_ready(str(tmp_path / "never_written.png")) is False
    assert not state.is_done(STEP_IMAGE_GENERATED)
    assert state.recoverable_image_path() == ""


def test_an_empty_file_is_not_an_artifact(tmp_path):
    state = MissionState(tmp_path / "mission_state.json", "m1")
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")

    assert state.mark_image_ready(str(empty)) is False
    assert not state.is_done(STEP_IMAGE_SAVED)


def test_a_deleted_artifact_reopens_the_step(tmp_path):
    """A flag is a claim; a missing file is the truth, and it wins."""
    state = MissionState(tmp_path / "mission_state.json", "m1")
    image = _write_png(tmp_path / "banner.png")
    state.mark_image_ready(str(image))
    assert state.recoverable_image_path()

    image.unlink()
    assert state.recoverable_image_path() == "", (
        "a deleted banner must not be reported as recoverable"
    )
    assert not state.is_done(STEP_IMAGE_GENERATED), (
        "the flag must be cleared so the step runs again"
    )


def test_state_survives_a_process_restart(tmp_path):
    path = tmp_path / "mission_state.json"
    image = _write_png(tmp_path / "banner.png")

    MissionState(path, "m1").mark_image_ready(str(image), source="generated")

    resumed = MissionState(path, "m1")
    assert resumed.is_done(STEP_IMAGE_GENERATED)
    assert resumed.recoverable_image_path() == str(image.resolve())


def test_a_new_mission_starts_clean(tmp_path):
    """Yesterday's completed steps must not suppress today's work."""
    path = tmp_path / "mission_state.json"
    image = _write_png(tmp_path / "banner.png")
    MissionState(path, "mission-1").mark_image_ready(str(image))

    today = MissionState(path, "mission-2")
    assert not today.is_done(STEP_IMAGE_GENERATED)
    assert today.recoverable_image_path() == ""


def test_an_unknown_step_name_is_rejected():
    """A typo must fail loudly rather than become a silently ignored key."""
    state = MissionState(Path("results/mission_state.json"), "m1")
    with pytest.raises(ValueError):
        state.mark_done("step_2_imaged_generated")


def test_a_corrupt_state_file_starts_fresh_rather_than_crashing(tmp_path):
    path = tmp_path / "mission_state.json"
    path.write_text("}}} not json", encoding="utf-8")
    state = MissionState(path, "m1")
    assert not state.is_done(STEP_IMAGE_GENERATED)


def test_the_tracker_is_written_atomically(tmp_path):
    """No temp files left behind, and the result is readable JSON."""
    path = tmp_path / "mission_state.json"
    state = MissionState(path, "m1")
    image = _write_png(tmp_path / "banner.png")
    state.mark_image_ready(str(image))

    assert json.loads(path.read_text(encoding="utf-8"))["mission_id"] == "m1"
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".mission_")]
    assert leftovers == [], f"temp files left behind: {leftovers}"


def test_the_halt_threshold_cannot_be_raised_by_config():
    """A config asking for 10 cycles would rebuild the slow retry loop."""
    import main as nexus_main

    assert nexus_main._clamp_cycle_failure_limit(10) == 3
    assert nexus_main._clamp_cycle_failure_limit(3) == 3
    assert nexus_main._clamp_cycle_failure_limit(1) == 1, (
        "tightening the guard is allowed"
    )
    assert nexus_main._clamp_cycle_failure_limit("nonsense") == 3
    assert nexus_main._clamp_cycle_failure_limit(None) == 3
    assert nexus_main._clamp_cycle_failure_limit(0) == 3, (
        "zero would halt instantly and skip the guard entirely"
    )


def test_a_halt_reverts_config_but_never_the_task_ledger(tmp_path, monkeypatch):
    """Rolling back a COMPLETED task would republish a real post."""
    import main as nexus_main

    config = tmp_path / "browserclaw_control.json"
    config.write_text('{"runtime": {"loop": true}}', encoding="utf-8")
    tasks = tmp_path / "tasks.json"
    tasks.write_text('[{"id": "publish-facebook", "status": "COMPLETED"}]',
                     encoding="utf-8")

    original = list(nexus_main._stable_config_files())
    monkeypatch.setattr(nexus_main, "_stable_config_files",
                        lambda: [config, tasks])
    monkeypatch.setattr(nexus_main, "BREAKER_FILE", tmp_path / "breaker.json")

    backups = nexus_main.capture_stable_checkpoint()
    # The run rewrites the config, then fails three cycles.
    config.write_text('{"runtime": {"loop": false}}', encoding="utf-8")
    tasks.write_text('[{"id": "publish-facebook", "status": "OPEN"}]',
                     encoding="utf-8")

    nexus_main._escalate_and_halt({"runtime": {}}, 3, 3, backups)

    assert '"loop": true' in config.read_text(encoding="utf-8"), (
        "config was not reverted to the stable checkpoint"
    )
    assert '"COMPLETED"' in tasks.read_text(encoding="utf-8"), (
        "the task ledger must never be rolled back"
    )
    assert len(original) > 0


def test_a_halt_is_persisted_so_a_restart_stays_stopped(tmp_path, monkeypatch):
    import main as nexus_main

    breaker_file = tmp_path / "breaker.json"
    monkeypatch.setattr(nexus_main, "BREAKER_FILE", breaker_file)
    monkeypatch.setattr(nexus_main, "capture_stable_checkpoint", dict)
    monkeypatch.setattr(nexus_main, "_stable_config_files", list)

    nexus_main._escalate_and_halt({"runtime": {}}, 3, 3, {})

    assert CircuitBreaker(breaker_file).is_tripped("worker"), (
        "a restart must inherit the halt"
    )


# ---------------------------------------------------------------------------
# 3. The stage-2 gate actually skips the prompt
# ---------------------------------------------------------------------------


def test_stage2_does_not_prompt_when_the_banner_already_exists(
        tmp_path, monkeypatch):
    """`stage2_gemini_banner` must return the saved path without calling Gemini."""
    import main as nexus_main

    image = _write_png(tmp_path / "today_banner.png", 2048)
    state = MissionState(tmp_path / "mission_state.json", "m1")
    state.mark_image_ready(str(image), source="generated")

    async def must_not_run():
        raise AssertionError(
            "Gemini was prompted again for a banner that already exists"
        )

    monkeypatch.setattr("bridge.gemini_session.generate_cycle_banner", must_not_run)

    result = asyncio.run(nexus_main.stage2_gemini_banner(state))
    assert result == str(image.resolve())


def test_stage2_prompts_when_the_artifact_is_gone(tmp_path, monkeypatch):
    """A stale flag must not suppress a genuinely needed generation."""
    import main as nexus_main

    state = MissionState(tmp_path / "mission_state.json", "m1")
    image = _write_png(tmp_path / "today_banner.png")
    state.mark_image_ready(str(image))
    image.unlink()  # the file disappears, the flag does not

    calls = []

    async def fake_generate():
        # A real generation writes the file. Returning the path without writing
        # it would be rejected by the existence check, which is the point of it.
        _write_png(image, 2048)
        calls.append(1)
        return str(image)

    monkeypatch.setattr("bridge.gemini_session.generate_cycle_banner",
                        fake_generate)
    monkeypatch.setattr(nexus_main, "daily_prep_output", lambda: "")

    result = asyncio.run(nexus_main.stage2_gemini_banner(state))
    assert calls == [1], "the banner had to be regenerated"
    assert result == str(image)


# ---------------------------------------------------------------------------
# 4. The run loop halts instead of looping
# ---------------------------------------------------------------------------


def test_the_worker_halts_after_consecutive_failed_cycles(monkeypatch, caplog):
    """The original defect: log, sleep, repeat, forever."""
    import main as nexus_main

    cycles = []

    async def failing_cycle(control):
        cycles.append(1)
        return 1  # not verified, not a circuit trip

    monkeypatch.setattr(nexus_main, "run_cycle", failing_cycle)
    monkeypatch.setattr(nexus_main.time, "sleep", lambda _s: None)
    monkeypatch.setattr(nexus_main, "load_control", lambda _p: {
        "runtime": {"enabled": True, "loop": True, "tick_seconds": 60},
        "social_settings": {},
    })

    with caplog.at_level("ERROR"):
        code = nexus_main.main(["--control", "ignored.json"])

    assert code == 2, "a halted run must report the circuit state"
    assert len(cycles) == 3, (
        f"expected exactly 3 attempts before the hard stop, ran {len(cycles)}"
    )
    assert "CIRCUIT BREAKER: HALT" in caplog.text


def test_the_worker_resets_its_strike_count_after_a_good_cycle(monkeypatch):
    """Intermittent failure must not accumulate into a false halt."""
    import main as nexus_main

    codes = [1, 0, 1, 1, 1, 1, 1]
    runs = []

    async def cycling(control):
        runs.append(1)
        return codes.pop(0) if codes else 1

    monkeypatch.setattr(nexus_main, "run_cycle", cycling)
    monkeypatch.setattr(nexus_main.time, "sleep", lambda _s: None)
    monkeypatch.setattr(nexus_main, "load_control", lambda _p: {
        "runtime": {
            "enabled": True, "loop": True, "tick_seconds": 60,
            "standby_when_complete": False,
        },
        "social_settings": {},
    })

    code = nexus_main.main(["--control", "ignored.json"])
    assert code == 2
    # 1 fail, 1 ok (reset), then 3 more fails trips it: 5 cycles, not 4.
    assert len(runs) == 5, f"strike counting is wrong: {len(runs)} cycles ran"


def test_rearm_command_clears_a_persisted_trip(tmp_path, monkeypatch):
    import main as nexus_main

    path = tmp_path / "breaker.json"
    CircuitBreaker(path, max_strikes=1).record_failure("cycle", "boom")

    monkeypatch.setattr(nexus_main, "BREAKER_FILE", path)
    assert nexus_main.main(["--rearm"]) == 0
    assert not CircuitBreaker(path, max_strikes=1).is_tripped()


# ---------------------------------------------------------------------------
# 5. Clean error reporting
# ---------------------------------------------------------------------------


def test_a_summary_keeps_the_type_the_message_and_the_last_frames():
    """Everything else in the traceback is the shared call chain."""
    try:
        try:
            raise KeyError("selector not found")
        except KeyError as inner:
            raise RuntimeError("verifying composer") from inner
    except RuntimeError as exc:
        described = diagnostics.summary(exc)

    assert "RuntimeError" in described
    assert "verifying composer" in described
    assert "test_a_summary_keeps" in described, "the raising frame must be named"
    # Last two frames only: the KeyError frame and the RuntimeError frame.
    assert described.count(" in ") <= 3, f"too many frames retained: {described}"


def test_a_summary_is_length_capped():
    """A network client can raise an exception whose message is an HTML page."""
    exc = RuntimeError("<html>" + ("x" * 50_000) + "</html>")
    described = diagnostics.summary(exc)

    assert len(described) <= diagnostics.MAX_SUMMARY_CHARS
    assert "..." in described
    # Collapsed to one line so it cannot reflow a prompt.
    assert "\n" not in described


def test_a_multiline_message_becomes_one_line():
    exc = ValueError("line one\nline two\nline three")
    assert "\n" not in diagnostics.summary(exc)


def test_a_broken_verifier_is_not_reported_as_a_missing_element():
    """The distinction that decides whether recovery is worth attempting."""
    try:
        raise TimeoutError("CDP did not respond in 8s")
    except TimeoutError as exc:
        wrapped = diagnostics.as_verifier_error(exc, context="verifying EXISTS")

    assert isinstance(wrapped, diagnostics.VerifierError)
    assert "verifying EXISTS" in str(wrapped)
    assert "CDP did not respond" in str(wrapped)


def test_describe_error_is_structured_for_disk():
    try:
        raise ValueError("bad payload")
    except ValueError as exc:
        record = diagnostics.describe_error(exc, context="contract compile")

    assert record["type"] == "ValueError"
    assert record["context"] == "contract compile"
    assert "bad payload" in record["summary"]
    json.dumps(record)  # must be serialisable for the task ledger


def test_capped_flattens_and_limits_any_value():
    assert diagnostics.capped("a\nb\nc") == "a b c"
    assert len(diagnostics.capped("y" * 10_000, 50)) <= 50
    assert diagnostics.capped(None) == ""


def test_log_failure_writes_one_concise_line(caplog):
    """A traceback here would bury every other line of a failing cycle."""
    try:
        raise RuntimeError("page not there")
    except RuntimeError as exc:
        with caplog.at_level("ERROR"):
            diagnostics.log_failure(
                __import__("logging").getLogger("test"), "Step 2 failed", exc,
                context="step 2 POST",
            )

    text = caplog.text
    assert "Step 2 failed" in text
    assert "RuntimeError" in text
    assert "Traceback (most recent call last)" not in text, (
        "a raw traceback reached the log"
    )
