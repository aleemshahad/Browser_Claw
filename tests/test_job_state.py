"""Hermetic tests for the durable job state machine (core/job_state.py)."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.job_state import (  # noqa: E402
    COMPLETED,
    FAILED,
    JobStore,
    PAUSED,
    PENDING,
    RETRY_WAIT,
    RUNNING,
    UNKNOWN,
    VERIFYING,
    default_state_path,
)


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path / "autopilot_state.json", owner_token="test")


def test_create_persists_pending_job(store, tmp_path):
    job = store.create("cycle", step="TYPE_CAPTION")
    assert job.status == PENDING
    assert job.phase == PENDING
    assert job.attempts == 0
    assert job.idempotency_key
    raw = json.loads((tmp_path / "autopilot_state.json").read_text("utf-8"))
    assert job.id in raw["jobs"]
    assert raw["writer_pid"] == os.getpid()


def test_happy_path_pending_running_verifying_completed(store):
    job = store.create("cycle")
    store.mark_running(job.id, step="SUBMIT_POST")
    assert store.get(job.id).status == RUNNING
    assert store.get(job.id).attempts == 1
    store.mark_verifying(job.id)
    assert store.get(job.id).status == VERIFYING
    store.mark_completed(job.id)
    done = store.get(job.id)
    assert done.status == COMPLETED
    assert done.completed_at is not None


def test_illegal_transition_refused(store):
    job = store.create("cycle")
    with pytest.raises(ValueError, match="Illegal transition"):
        store.mark_completed(job.id)  # PENDING -> COMPLETED is illegal
    assert store.get(job.id).status == PENDING


def test_unknown_requires_reconcile_before_retry(store):
    job = store.create("publish", step="SUBMIT_POST")
    store.mark_running(job.id, step="SUBMIT_POST")
    store.mark_unknown(job.id, reason="crash after click")
    parked = store.get(job.id)
    assert parked.status == UNKNOWN
    assert parked.next_action == "reconcile before any retry"
    # Reconcile with evidence the post landed -> COMPLETED.
    store.reconcile(job.id, {"confirmed": True, "url": "https://x/post/1"})
    assert store.get(job.id).status == COMPLETED


def test_reconcile_not_landed_retries_then_fails(store):
    job = store.create("publish", step="SUBMIT_POST", max_attempts=1)
    store.mark_running(job.id, step="SUBMIT_POST")
    store.mark_unknown(job.id, reason="timeout")
    store.reconcile(job.id, {"confirmed": False})
    # max_attempts=1 means no retry budget -> FAILED, not another attempt.
    assert store.get(job.id).status == FAILED


def test_reconcile_unverifiable_stays_unknown(store):
    job = store.create("publish", step="SUBMIT_POST")
    store.mark_running(job.id, step="SUBMIT_POST")
    store.mark_unknown(job.id, reason="no evidence either way")
    store.reconcile(job.id, {})  # no confirm_fn, no "confirmed" key
    assert store.get(job.id).status == UNKNOWN


def test_reconcile_only_applies_to_unknown(store):
    job = store.create("cycle")
    store.mark_running(job.id)
    with pytest.raises(ValueError, match="only applies to UNKNOWN"):
        store.reconcile(job.id, {"confirmed": True})


def test_recover_interrupted_consequential_becomes_unknown(tmp_path):
    path = tmp_path / "autopilot_state.json"
    store = JobStore(path, owner_token="writer-1")
    job = store.create("publish", step="SUBMIT_POST")
    store.mark_running(job.id, step="SUBMIT_POST")
    # Simulate a crash: a second process inherits the file.
    heir = JobStore(path, owner_token="writer-2")
    recovered = heir.recover_interrupted()
    assert job.id in recovered["unknown"]
    assert heir.get(job.id).status == UNKNOWN
    rec = heir.get(job.id).snapshot()
    assert rec["recovery"]["interrupted"] is True
    assert rec["recovery"]["unverified_action"] == "SUBMIT_POST"


def test_recover_interrupted_safe_step_becomes_retry_wait(tmp_path):
    path = tmp_path / "autopilot_state.json"
    store = JobStore(path, owner_token="writer-1")
    job = store.create("cycle", step="TYPE_CAPTION")
    store.mark_running(job.id, step="TYPE_CAPTION")
    heir = JobStore(path, owner_token="writer-2")
    recovered = heir.recover_interrupted()
    assert job.id in recovered["retry_wait"]
    assert heir.get(job.id).status == RETRY_WAIT


def test_recover_leaves_terminal_jobs_alone(tmp_path):
    path = tmp_path / "autopilot_state.json"
    store = JobStore(path, owner_token="writer-1")
    job = store.create("cycle")
    store.mark_running(job.id)
    store.mark_verifying(job.id)
    store.mark_completed(job.id)
    heir = JobStore(path, owner_token="writer-2")
    assert heir.recover_interrupted() == {"unknown": [], "retry_wait": []}
    assert heir.get(job.id).status == COMPLETED


def test_second_live_writer_refused(store, monkeypatch):
    store.create("cycle")
    store.assert_single_writer()  # same pid is fine
    # Simulate a live foreign owner.
    store._writer_pid = 999999
    monkeypatch.setattr("core.job_state._pid_alive", lambda pid: True)
    with pytest.raises(RuntimeError, match="owned by live pid"):
        store.create("cycle", job_id="job-2")


def test_stale_writer_pid_cleared(store, monkeypatch):
    store.create("cycle")
    store._writer_pid = 999999
    monkeypatch.setattr("core.job_state._pid_alive", lambda pid: False)
    store.assert_single_writer()  # must not raise
    assert store._writer_pid is None


def test_backoff_exponential_and_capped(store):
    job = store.create("cycle")
    store.mark_running(job.id)
    assert store.backoff_seconds(job.id, base=5.0, cap=300.0) == 5.0
    store.mark_retry_wait(job.id, error="x")
    store.mark_running(job.id)
    assert store.backoff_seconds(job.id, base=5.0, cap=300.0) == 10.0
    for _ in range(10):
        if not store.can_retry(job.id):
            break
        store.mark_retry_wait(job.id, error="x")
        store.mark_running(job.id)
    assert store.backoff_seconds(job.id, base=5.0, cap=300.0) <= 300.0


def test_retry_budget_exhaustion(store):
    job = store.create("cycle", max_attempts=2)
    store.mark_running(job.id)
    store.mark_retry_wait(job.id, error="1")
    assert store.can_retry(job.id)
    store.mark_running(job.id)
    assert not store.can_retry(job.id)
    store.mark_failed(job.id, error="2")
    assert store.get(job.id).status == FAILED


def test_idempotency_key_lookup(store):
    job = store.create("publish", step="SUBMIT_POST",
                       idempotency_key="publish:x:abc")
    found = store.find_by_idempotency_key("publish:x:abc")
    assert found is not None and found.id == job.id
    assert store.find_by_idempotency_key("nope") is None


def test_prune_keeps_newest_terminal(store):
    ids = []
    for i in range(10):
        job = store.create("cycle", job_id=f"c-{i}")
        ids.append(job.id)
        store.mark_running(job.id)
        store.mark_verifying(job.id)
        store.mark_completed(job.id)
    removed = store.prune(keep=3)
    assert removed == 7
    remaining = [j.id for j in store.jobs()]
    assert remaining == ids[-3:]


def test_pause_and_cancel(store):
    job = store.create("cycle")
    store.mark_running(job.id)
    store.mark_paused(job.id, reason="operator")
    assert store.get(job.id).status == PAUSED
    store.cancel(job.id, reason="done waiting")
    assert store.get(job.id).status == "CANCELLED"


def test_empty_owner_token_refused(tmp_path):
    with pytest.raises(ValueError, match="owner_token"):
        JobStore(tmp_path / "s.json", owner_token="")


def test_corrupt_file_starts_fresh(tmp_path):
    path = tmp_path / "autopilot_state.json"
    path.write_text("{not json", encoding="utf-8")
    store = JobStore(path, owner_token="t")
    assert store.jobs() == []


def test_state_file_bom_free(store, tmp_path):
    job = store.create("cycle")
    store.mark_running(job.id)
    store.mark_completed(job.id)
    raw = (tmp_path / "autopilot_state.json").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    json.loads(raw.decode("utf-8"))


def test_default_state_path():
    p = default_state_path(Path("/base"))
    assert p.name == "autopilot_state.json"
    assert p.parent.name == "results"
