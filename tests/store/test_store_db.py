import sqlite3

import pytest

from reabasto.store.db import connect, init_db, schema_version, transaction, utc_now
from reabasto.store.repository import AuditRepository


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "state.sqlite"
    init_db(path)
    conn = connect(path)
    yield conn
    conn.close()


def test_schema_is_idempotent_and_versioned(tmp_path):
    path = tmp_path / "nested" / "state.sqlite"
    init_db(path)
    init_db(path)  # second start must not fail or duplicate anything
    conn = connect(path)
    assert schema_version(conn) == 1
    assert conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 1
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    expected = {"loads", "stock", "proposals", "explanations", "llm_calls", "decisions"}
    assert expected | {"audit_log", "schema_version"} <= tables


def test_wal_and_foreign_keys_are_on(conn):
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO decisions (proposal_id, action, cantidad_final, user, decided_at)"
            " VALUES (999, 'approve', 1, 'ana', '2017-05-24')"
        )


def test_audit_log_is_append_only(conn):
    audit = AuditRepository(conn)
    entry_id = audit.append(at=utc_now(), user="ana", action="x", entity="test", detail={"a": 1})

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE audit_log SET user = 'mallory' WHERE id = ?", (entry_id,))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM audit_log WHERE id = ?", (entry_id,))

    [entry] = audit.recent()
    assert entry.user == "ana" and entry.detail == {"a": 1}


def test_transaction_rolls_back_on_error(conn):
    audit = AuditRepository(conn)
    with pytest.raises(RuntimeError), transaction(conn):
        audit.append(at=utc_now(), user="ana", action="x", entity="test")
        raise RuntimeError("boom")
    assert audit.recent() == []
