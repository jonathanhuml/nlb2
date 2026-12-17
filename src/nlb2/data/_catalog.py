"""Offline lookup of the public recordings included in an NLB2 release."""

import csv
import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from itertools import zip_longest
from pathlib import Path
from types import MappingProxyType

from .transfer import S3File

CATALOGS = Path(__file__).with_name("catalogs")


@dataclass(frozen=True)
class Session:
    subject_id: str
    recorded_on: date
    protocol: str
    source_group: str
    files: tuple[S3File, ...]


@dataclass(frozen=True)
class Catalog:
    name: str
    sessions: Mapping[str, Session]

    def ordered_ids(self, seed: int) -> list[str]:
        """Take one session per subject each round, skipping exhausted subjects."""

        def rank(key):
            digest = hashlib.sha256(f"{self.name}:{seed}:{key}".encode()).digest()
            return digest, key

        by_subject = defaultdict(list)
        for sid, session in self.sessions.items():
            by_subject[session.subject_id].append(sid)
        queues = [sorted(by_subject[s], key=rank) for s in sorted(by_subject, key=rank)]
        return [sid for row in zip_longest(*queues) for sid in row if sid is not None]

    def files(self, session_ids: Iterable[str]) -> list[S3File]:
        """Return every file of each session in the requested order, offline."""
        if isinstance(session_ids, str):
            raise TypeError("Pass a list of session IDs")
        ids = list(session_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate session IDs")
        try:
            return [file for sid in ids for file in self.sessions[sid].files]
        except KeyError as exc:
            raise ValueError(f"Unknown {self.name} session: {exc.args[0]}") from exc


def catalog(name: str) -> Catalog:
    """Load a frozen recording inventory by dataset name."""
    tables = {p.stem: p for p in CATALOGS.glob("*.csv")}
    if name not in tables:
        raise ValueError(f"Unknown catalog {name!r}. Choose from {sorted(tables)}")
    sessions = {}
    with tables[name].open(encoding="utf-8", newline="") as stream:
        # One row per file. Rows of a session repeat its metadata.
        for row in csv.DictReader(stream):
            sid = row["session_id"]
            if not sid or not row["subject_id"]:
                raise ValueError(f"Missing identity in {name}: {sid}")
            file = S3File(
                row["bucket"],
                row["key"],
                int(row["size"]),
                row["etag"],
                row["directory"],
                row["path"] or None,
                int(row["part_size"]),
            )
            session = Session(
                row["subject_id"],
                date.fromisoformat(row["recorded_on"]),
                row["protocol"],
                row["source_group"],
                (file,),
            )
            if sid in sessions:
                first = sessions[sid]
                if replace(first, files=()) != replace(session, files=()):
                    raise ValueError(f"Conflicting metadata for {name} session {sid}")
                session = replace(first, files=first.files + (file,))
            sessions[sid] = session
    return Catalog(name, MappingProxyType(sessions))
