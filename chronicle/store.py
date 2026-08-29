"""Persist runbooks in SQLite so an incident record outlives the process.

SQLite rather than a service: the store has one writer, holds a few thousand rows
at most, and its most important property is that it keeps working when nothing else
is running. A runbook that is only in memory is not a record.

Writes are idempotent on ``runbook_id``, which is derived from the incident rather
than counted, so re-running a pipeline over the same event updates one row instead
of accumulating near-duplicates that a reviewer would have to tell apart.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import config
from chronicle.runbook import Runbook

DEFAULT_DB_PATH = config.REPO_ROOT / "docs" / "runbooks.sqlite3"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runbooks (
    runbook_id      TEXT PRIMARY KEY,
    satellite_id    TEXT NOT NULL,
    generated_at    TEXT NOT NULL,
    incident_status TEXT NOT NULL,
    anomaly_type    TEXT,
    severity        TEXT,
    root_cause      TEXT,
    closed          INTEGER NOT NULL,
    document        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runbooks_satellite ON runbooks (satellite_id, generated_at);
CREATE INDEX IF NOT EXISTS runbooks_anomaly ON runbooks (anomaly_type);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    target = Path(path or DEFAULT_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def save(runbook: Runbook, path: Path | None = None) -> str:
    """Insert or update, keyed on the runbook id. Returns the id."""
    root_cause = ""
    chain = runbook.diagnosis.get("causal_chain") or []
    if chain:
        root_cause = chain[0].get("source", "")

    with closing(connect(path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO runbooks (
                runbook_id, satellite_id, generated_at, incident_status,
                anomaly_type, severity, root_cause, closed, document
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(runbook_id) DO UPDATE SET
                generated_at    = excluded.generated_at,
                incident_status = excluded.incident_status,
                anomaly_type    = excluded.anomaly_type,
                severity        = excluded.severity,
                root_cause      = excluded.root_cause,
                closed          = excluded.closed,
                document        = excluded.document
            """,
            (
                runbook.runbook_id,
                runbook.satellite_id,
                runbook.generated_at,
                runbook.incident_status,
                runbook.anomaly_type,
                runbook.severity,
                root_cause,
                1 if runbook.verification.get("closed") else 0,
                json.dumps(runbook.as_dict()),
            ),
        )
    return runbook.runbook_id


def load(runbook_id: str, path: Path | None = None) -> dict[str, Any] | None:
    with closing(connect(path)) as connection:
        row = connection.execute(
            "SELECT document FROM runbooks WHERE runbook_id = ?", (runbook_id,)
        ).fetchone()
    return json.loads(row["document"]) if row else None


def recent(limit: int = 20, path: Path | None = None) -> list[dict[str, Any]]:
    """Index rows, newest first - enough for a list view without the full document."""
    with closing(connect(path)) as connection:
        rows = connection.execute(
            """
            SELECT runbook_id, satellite_id, generated_at, incident_status,
                   anomaly_type, severity, root_cause, closed
            FROM runbooks ORDER BY generated_at DESC, runbook_id DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def count(path: Path | None = None) -> int:
    with closing(connect(path)) as connection:
        return int(connection.execute("SELECT count(*) AS n FROM runbooks").fetchone()["n"])
