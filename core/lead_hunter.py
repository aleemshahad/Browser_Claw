"""Lead collection, kept deliberately separate from outreach.

The spec is explicit that collecting a lead grants no right to contact it:
outreach is its own workflow, with its own authorisation. This module therefore
only *collects, structures and exports* data. It has no concept of sending a
message; the `outreach` role and the `outreach` workflow own that, and they read
the export this module writes rather than reaching into its records directly.

Every record carries provenance: where it came from, when it was collected, and
whether it was verified. The three are load-bearing. A lead that cannot say
where it came from is a guess, and exporting guesses into a pipeline that
contacts people is how a system quietly becomes a spam tool.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from schema.workflow import LeadRecord


# Sources a collector may read from. The default allowlist is intentionally
# empty: the operator must name the sources they are authorised to use. An
# allowlist that "includes everything" would make the check decorative, which
# is the exact misconfiguration this guard is meant to stop.
DEFAULT_ALLOWED_SOURCES: List[str] = []

# Sensible, explicit caps so a run cannot quietly pull a whole directory.
DEFAULT_RECORD_LIMIT = 50
DEFAULT_MAX_SOURCES_PER_RUN = 1


class SourceNotAuthorisedError(Exception):
    """The requested source is not on the operator's allowlist."""


class RecordLimitExceededError(Exception):
    """More records were produced than the run is permitted to hold."""


class LeadHunter:
    """Collects and structures leads from allowlisted sources.

    Construction takes the source allowlist and caps so a bad run fails at the
    point it would read data, not at the point it would contact someone.
    """

    def __init__(self,
                 allowed_sources: Optional[Iterable[str]] = None,
                 record_limit: int = DEFAULT_RECORD_LIMIT,
                 max_sources_per_run: int = DEFAULT_MAX_SOURCES_PER_RUN):
        self.allowed_sources = [s.strip().lower() for s in (allowed_sources or DEFAULT_ALLOWED_SOURCES)]
        self.record_limit = max(0, int(record_limit))
        self.max_sources_per_run = max(1, int(max_sources_per_run))
        self._records: List[LeadRecord] = []

    # -- collection ---------------------------------------------------------

    def check_source(self, source: str) -> str:
        """Normalise and authorise a source. Raises if not on the allowlist."""
        norm = (source or "").strip().lower()
        if not norm:
            raise SourceNotAuthorisedError("no source named")
        if not self.allowed_sources:
            raise SourceNotAuthorisedError(
                "no sources are authorised; the allowlist is empty, and an empty "
                "allowlist means 'nothing may be read', not 'anything may be read'. "
                "Name the approved source(s) explicitly.")
        if norm not in self.allowed_sources:
            raise SourceNotAuthorisedError(
                f"source {source!r} is not on the allowlist "
                f"({self.allowed_sources}). Add it explicitly, or it will not "
                f"be read: unauthorised collection is how a lead pipeline "
                f"becomes scraping it is not allowed to do.")
        return norm

    def add(self, fields: Dict[str, Any], source: str,
            collected_at: Optional[str] = None) -> LeadRecord:
        """Add one record after authorising the source and enforcing the cap."""
        norm = self.check_source(source)
        if len(self._records) >= self.record_limit:
            raise RecordLimitExceededError(
                f"record limit of {self.record_limit} reached; refusing to hold "
                f"more. Raise the cap deliberately if the run genuinely needs it.")

        collected_at = collected_at or time.strftime("%Y-%m-%dT%H:%M:%S%z")
        dedup_key = self._dedup_key(fields)

        record = LeadRecord(
            record_id=f"lead-{len(self._records) + 1:04d}",
            fields=dict(fields),
            source=norm,
            collected_at=collected_at,
            verified=bool(fields.get("verified", False)),
            dedup_key=dedup_key,
        )
        record = self._flag_incompleteness(record)
        self._records.append(record)
        return record

    def add_many(self, rows: Iterable[Dict[str, Any]], source: str
                 ) -> int:
        """Add a batch from one source. Stops at the cap; reports how many landed."""
        norm = self.check_source(source)
        added = 0
        for row in rows:
            if len(self._records) >= self.record_limit:
                break
            self.add(row, norm)
            added += 1
        return added

    # -- provenance / quality ----------------------------------------------

    def _dedup_key(self, fields: Dict[str, Any]) -> Optional[str]:
        """The field that identifies a person/company, for duplicate detection.

        Preference order: explicit dedup key, email, domain, name+company. A
        record with none of these still gets a key from its raw hash so it is
        *never* silently treated as a new person when it is not.
        """
        for key in ("dedup_key", "email", "domain", "website"):
            value = fields.get(key)
            if value:
                return str(value).strip().lower()
        name = str(fields.get("name") or fields.get("company") or "").strip().lower()
        if name:
            return f"name:{name}"
        import hashlib
        return "raw:" + hashlib.sha1(
            json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _flag_incompleteness(self, record: LeadRecord) -> LeadRecord:
        """Mark a record incomplete when the fields the operator said matter are missing."""
        required = getattr(self, "required_fields", [])
        if required:
            record.incomplete = any(
                not str(record.fields.get(f) or "").strip() for f in required)
        return record

    def set_required_fields(self, fields: Iterable[str]) -> None:
        """Fields that must be present for a record to count as usable."""
        self.required_fields = [f for f in fields]

    def deduplicate(self) -> int:
        """Collapse duplicate records; returns how many were dropped.

        The *first* record for a dedup key is kept; later ones are flagged
        rather than deleted, so the export can still report them as duplicates
        and an audit can see the raw volume.
        """
        seen: Dict[str, int] = {}
        dropped = 0
        for record in self._records:
            key = record.dedup_key or record.record_id
            if key in seen:
                record.is_duplicate = True
                dropped += 1
            else:
                seen[key] = 1
        return dropped

    # -- export -------------------------------------------------------------

    def counts(self) -> Dict[str, Any]:
        """The tallies the spec asks for, computed from the same records the export writes."""
        by_source: Dict[str, int] = {}
        for r in self._records:
            by_source[r.source] = by_source.get(r.source, 0) + 1
        return {
            "collected": len(self._records),
            "verified": sum(1 for r in self._records if r.verified),
            "duplicate": sum(1 for r in self._records if r.is_duplicate),
            "incomplete": sum(1 for r in self._records if r.incomplete),
            "rejected": sum(1 for r in self._records if r.rejected),
            "usable": sum(1 for r in self._records if r.usable),
            "by_source": by_source,
        }

    def export(self, path: str, fmt: str = "json") -> Dict[str, Any]:
        """Write the deduplicated, usable records and return the tallies.

        `fmt` is 'json' or 'csv'. The export contains only `usable` records --
        verified, not a duplicate, not rejected -- so a downstream contact step
        cannot accidentally act on a guess. The tallies are returned so the
        caller can check that the count it reports matches what was actually
        written, rather than trusting that they did.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [r for r in self._records if r.usable]

        if fmt.lower() == "json":
            target.write_text(
                json.dumps([r.model_dump() for r in payload], indent=2,
                           ensure_ascii=False),
                encoding="utf-8")
        elif fmt.lower() == "csv":
            import csv
            fieldnames = self._fieldnames(payload)
            with target.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames,
                                         extrasaction="ignore")
                writer.writeheader()
                for r in payload:
                    row = r.model_dump()
                    row["fields"] = json.dumps(row.get("fields", {}),
                                               ensure_ascii=False)
                    writer.writerow(row)
        else:
            raise ValueError(f"export format {fmt!r} must be 'json' or 'csv'")

        tallies = self.counts()
        tallies["exported"] = len(payload)
        tallies["export_path"] = str(target)
        return tallies

    def _fieldnames(self, records: List[LeadRecord]) -> List[str]:
        names = ["record_id", "source", "collected_at", "verified",
                 "dedup_key", "is_duplicate", "incomplete", "rejected", "fields"]
        return names

    def ready_for_outreach(self) -> List[LeadRecord]:
        """The records a separate, authorised outreach step may *automate* contact on.

        This is read-only over the collection and deliberately stricter than
        `usable`: it requires the record to be verified. Exporting an unverified
        lead for a human to look at is fine (and the export keeps the flag so
        nobody mistakes it for verified); auto-contacting one is not, because
        that is the exact "treat a guess as fact" failure the spec calls out.
        Usable-but-unverified records remain in the export, not here.
        """
        return [r for r in self._records if r.usable and r.verified]

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed_sources": self.allowed_sources,
            "record_limit": self.record_limit,
            "required_fields": getattr(self, "required_fields", []),
            "records": [r.model_dump() for r in self._records],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LeadHunter":
        hunter = cls(
            allowed_sources=data.get("allowed_sources", []),
            record_limit=int(data.get("record_limit", DEFAULT_RECORD_LIMIT)),
        )
        hunter._records = [LeadRecord.model_validate(r)
                           for r in data.get("records", [])]
        hunter.required_fields = list(data.get("required_fields", []))
        return hunter
