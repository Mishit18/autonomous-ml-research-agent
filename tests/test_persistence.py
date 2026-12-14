from __future__ import annotations

import sqlite3

import pytest

from experimentforge.persistence import CONTROL_SCHEMA_VERSION, migrate_control_database


def test_control_migrations_are_transactional_and_idempotent() -> None:
    connection = sqlite3.connect(":memory:")
    assert migrate_control_database(connection) == CONTROL_SCHEMA_VERSION
    assert migrate_control_database(connection) == CONTROL_SCHEMA_VERSION
    versions = connection.execute(
        "SELECT version FROM experimentforge_schema_migrations ORDER BY version"
    ).fetchall()
    metadata = connection.execute(
        "SELECT value FROM experimentforge_metadata WHERE key='control_schema_version'"
    ).fetchone()
    assert versions == [(1,)]
    assert metadata == ("1",)


def test_control_migrations_reject_unknown_future_schema() -> None:
    connection = sqlite3.connect(":memory:")
    migrate_control_database(connection)
    connection.execute(
        "INSERT INTO experimentforge_schema_migrations(version, applied_at) VALUES (999, 'now')"
    )
    connection.commit()
    with pytest.raises(RuntimeError, match="unsupported migration"):
        migrate_control_database(connection)
