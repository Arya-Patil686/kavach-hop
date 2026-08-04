"""Tamper-evident decision log (Layer E).

Every recommendation KAVACH issues is appended to a hash chain. Each record
carries the hash of its predecessor, so altering or removing any earlier
record invalidates every hash after it. Verification is a single linear pass.

Why this and not a blockchain
-----------------------------
The property actually needed is *tamper evidence*: an operator, insurer or
regulator reviewing the log after an incident must be able to tell whether it
was edited after the fact. That requires a hash chain and nothing more.
Distributed consensus solves a different problem -- disagreement about who
holds the true copy -- which does not arise when a single operator runs the
system on their own infrastructure. Adding a ledger would import substantial
operational cost to buy a guarantee nobody in this workflow needs.

What this does and does not prove
---------------------------------
It proves the log is internally consistent and has not been edited in place.
It does not prove *when* the entries were made, and it does not stop someone
who controls the machine from discarding the whole chain and rebuilding it.
Defending against that needs an external anchor -- publishing the head hash
somewhere the operator does not control -- and :meth:`DecisionLog.head` exists
so an operator can do exactly that. We state this limit rather than implying
the chain is stronger than it is.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["DecisionRecord", "DecisionLog", "GENESIS_HASH"]

GENESIS_HASH = "0" * 64
"""Predecessor hash of the first record in a chain."""


def _canonical(payload: Any) -> str:
    """Deterministic JSON encoding.

    Hashing requires byte-for-byte reproducibility, so keys are sorted and
    separators fixed. Without this, two semantically identical records could
    hash differently depending on dictionary ordering and the chain would fail
    to verify for no real reason.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


@dataclass
class DecisionRecord:
    """One immutable entry in the decision log."""

    index: int
    timestamp: str
    event_id: str
    spacecraft_id: int
    action: str
    rationale: str
    payload: dict = field(default_factory=dict)
    previous_hash: str = GENESIS_HASH
    record_hash: str = ""

    def compute_hash(self) -> str:
        """Hash of this record's content plus its predecessor's hash."""
        body = {
            "index": self.index,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
            "spacecraft_id": self.spacecraft_id,
            "action": self.action,
            "rationale": self.rationale,
            "payload": self.payload,
            "previous_hash": self.previous_hash,
        }
        return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()

    def seal(self) -> DecisionRecord:
        """Fix the record's hash. Called once, at append time."""
        self.record_hash = self.compute_hash()
        return self

    def to_dict(self) -> dict:
        return asdict(self)


class DecisionLog:
    """An append-only, hash-chained sequence of decision records."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[DecisionRecord] = []
        if self.path and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        for line in self.path.read_text().splitlines():
            if line.strip():
                self.records.append(DecisionRecord(**json.loads(line)))

    @property
    def head(self) -> str:
        """Hash of the most recent record.

        Publishing this externally is what turns tamper *evidence* into tamper
        *proof* for everything preceding it.
        """
        return self.records[-1].record_hash if self.records else GENESIS_HASH

    def append(
        self,
        *,
        event_id: str,
        spacecraft_id: int,
        action: str,
        rationale: str,
        payload: dict | None = None,
        timestamp: datetime | None = None,
    ) -> DecisionRecord:
        """Append a sealed record to the chain."""
        record = DecisionRecord(
            index=len(self.records),
            timestamp=(timestamp or datetime.now(timezone.utc)).isoformat(),
            event_id=event_id,
            spacecraft_id=spacecraft_id,
            action=action,
            rationale=rationale,
            payload=payload or {},
            previous_hash=self.head,
        ).seal()

        self.records.append(record)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(json.dumps(record.to_dict(), default=str) + "\n")
        return record

    def verify(self) -> tuple[bool, list[str]]:
        """Check the whole chain. Returns ``(is_valid, problems)``.

        Reports *every* problem rather than stopping at the first, because an
        auditor needs to know the extent of the damage, not merely that damage
        exists.
        """
        problems: list[str] = []
        expected_previous = GENESIS_HASH

        for position, record in enumerate(self.records):
            if record.index != position:
                problems.append(
                    f"record at position {position} claims index {record.index}"
                )
            if record.previous_hash != expected_previous:
                problems.append(
                    f"record {record.index} points at {record.previous_hash[:12]}... "
                    f"but its predecessor hashes to {expected_previous[:12]}..."
                )
            recomputed = record.compute_hash()
            if recomputed != record.record_hash:
                problems.append(
                    f"record {record.index} content does not match its hash "
                    f"(stored {record.record_hash[:12]}..., recomputed {recomputed[:12]}...)"
                )
            expected_previous = record.record_hash

        return not problems, problems

    def __len__(self) -> int:
        return len(self.records)

    def merkle_root(self, *, from_content: bool = False) -> str:
        """Merkle root over all record hashes.

        A single value committing to the entire log, which is cheaper to
        publish or countersign than the full chain and lets any individual
        record be proved a member without revealing the others.

        ``from_content`` rebuilds the tree from each record's *recomputed*
        hash instead of its stored one. On an intact log the two roots are
        identical. They diverge exactly when some record's content no longer
        hashes to the value sealed beside it -- which is what tampering looks
        like when the tamperer edits the content but not the stored hash.
        Comparing the two is therefore a single-value integrity check, where
        the stored root alone would not move at all.
        """
        if not self.records:
            return GENESIS_HASH

        level = [
            record.compute_hash() if from_content else record.record_hash
            for record in self.records
        ]
        while len(level) > 1:
            if len(level) % 2:
                # Duplicate the final node so the level pairs up evenly.
                level.append(level[-1])
            level = [
                hashlib.sha256((left + right).encode("utf-8")).hexdigest()
                for left, right in zip(level[::2], level[1::2], strict=True)
            ]
        return level[0]
