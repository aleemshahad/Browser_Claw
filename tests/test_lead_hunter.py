"""The lead-collection pipeline: allowlist, caps, dedup, provenance, export.

The central property these tests protect is the separation between collection
and contact. Every behaviour below is about shaping and bounding *data*; none
of them authorise sending anything to anyone, and the one method that feeds a
later outreach step is checked to return only records safe to automate on.
"""

import json
import os

import pytest

from core.lead_hunter import (
    LeadHunter,
    RecordLimitExceededError,
    SourceNotAuthorisedError,
)


def _hunter(**kw):
    defaults = dict(allowed_sources=["crunchbase", "linkedin_company"],
                    record_limit=3)
    defaults.update(kw)
    return LeadHunter(**defaults)


def test_unauthorised_source_is_blocked(tmp_path):
    """An allowlist that the operator did not extend is a hard stop."""
    h = _hunter()
    with pytest.raises(SourceNotAuthorisedError):
        h.add({"name": "X"}, "random_website")


def test_a_source_never_implicit_allowlist(tmp_path):
    """An empty allowlist reads as 'nothing is authorised', not 'anything'."""
    h = LeadHunter(allowed_sources=[])
    with pytest.raises(SourceNotAuthorisedError):
        h.add({"name": "X"}, "anything")


def test_record_limit_holds(tmp_path):
    h = _hunter(record_limit=2)
    h.add({"email": "a@x.com"}, "crunchbase")
    h.add({"email": "b@x.com"}, "crunchbase")
    with pytest.raises(RecordLimitExceededError):
        h.add({"email": "c@x.com"}, "crunchbase")


def test_add_many_stops_at_the_cap(tmp_path):
    h = _hunter(record_limit=2)
    rows = [{"email": f"{i}@x.com"} for i in range(5)]
    added = h.add_many(rows, "crunchbase")
    assert added == 2
    assert len(h._records) == 2


def test_dedup_keeps_first_and_flags_the_rest(tmp_path):
    h = _hunter(record_limit=10)
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")
    h.add({"email": "b@x.com", "verified": True}, "crunchbase")
    dropped = h.deduplicate()
    assert dropped == 1
    counts = h.counts()
    assert counts["collected"] == 3
    assert counts["duplicate"] == 1
    assert counts["usable"] == 2


def test_every_record_carries_provenance(tmp_path):
    h = _hunter()
    rec = h.add({"name": "A", "verified": True}, "crunchbase")
    assert rec.source == "crunchbase"
    assert rec.collected_at, "a record that cannot say when it was taken is not evidence"
    assert rec.record_id


def test_export_contains_only_usable_records(tmp_path):
    h = _hunter(record_limit=10)
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")   # duplicate
    h.deduplicate()

    path = str(tmp_path / "out.json")
    tallies = h.export(path, "json")
    written = json.loads(open(path, encoding="utf-8").read())
    assert tallies["exported"] == 1
    assert len(written) == 1
    assert written[0]["is_duplicate"] is False


def test_export_tallies_match_what_was_written(tmp_path):
    """The reported count must equal the file's length, not a hopeful number."""
    h = _hunter(record_limit=5)
    for i in range(4):
        h.add({"email": f"{i}@x.com", "verified": True}, "crunchbase")
    tallies = h.export(str(tmp_path / "o.json"), "json")
    assert tallies["exported"] == tallies["usable"] == 4


def test_export_supports_csv(tmp_path):
    h = _hunter()
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")
    path = str(tmp_path / "out.csv")
    h.export(path, "csv")
    content = open(path, encoding="utf-8").read()
    assert "record_id" in content and "lead-0001" in content


def test_outreach_ready_requires_verified(tmp_path):
    """Auto-contact is only offered records we actually verified.

    An unverified-but-usable record still leaves the export (flagged) for human
    review; it is not here, because this is the method a contact step reads.
    """
    h = _hunter(record_limit=10)
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")
    h.add({"domain": "b.com", "verified": False}, "crunchbase")
    h.deduplicate()
    ready = h.ready_for_outreach()
    assert len(ready) == 1
    assert ready[0].verified is True
    assert ready[0].fields.get("email") == "a@x.com", \
        "the unverified record must not be offered for automated contact"


def test_persistence_roundtrip(tmp_path):
    h = _hunter(record_limit=10)
    h.add({"email": "a@x.com", "verified": True}, "crunchbase")
    h.deduplicate()

    restored = LeadHunter.from_dict(h.to_dict())
    assert len(restored._records) == 1
    assert restored._records[0].source == "crunchbase"
    assert restored._records[0].verified is True
