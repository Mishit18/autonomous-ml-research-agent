"""Transactional application-owned SQLite schema migrations."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime

CONTROL_SCHEMA_VERSION = 1

_MIGRATIONS: dict[int, Sequence[str]] = {
    1: (
        """
        CREATE TABLE IF NOT EXISTS experimentforge_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """,
    ),
}


def migrate_control_database(connection: sqlite3.Connection) -> int:
    """Apply ordered migrations atomically and reject unknown future schemas."""

    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experimentforge_schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """
        )
        versions = {
            int(row[0])
            for row in connection.execute(
                "SELECT version FROM experimentforge_schema_migrations ORDER BY version"
            )
        }
        unknown = versions - set(_MIGRATIONS)
        if unknown:
            raise RuntimeError(f"control database has unsupported migration versions: {unknown}")
        applied_at = datetime.now(UTC).isoformat()
        for version in sorted(_MIGRATIONS):
            if version in versions:
                continue
            for statement in _MIGRATIONS[version]:
                connection.execute(statement)
            connection.execute(
                "INSERT INTO experimentforge_schema_migrations(version, applied_at) VALUES (?, ?)",
                (version, applied_at),
            )
        connection.execute(
            """
            INSERT INTO experimentforge_metadata(key, value, updated_at)
            VALUES ('control_schema_version', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """,
            (str(CONTROL_SCHEMA_VERSION), applied_at),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return CONTROL_SCHEMA_VERSION
