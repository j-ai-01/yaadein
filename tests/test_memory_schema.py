import sqlite3
from yaadein.schema import MIGRATIONS, connect, migrate, schema_version


def _tables(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    return {r["name"] for r in rows}


def test_connect_creates_parent_dirs_and_db(tmp_path):
    db_path = tmp_path / "nested" / "memories.db"
    conn = connect(db_path)
    assert db_path.exists()
    conn.close()


def test_migrate_creates_tables_and_sets_version(tmp_path):
    conn = connect(tmp_path / "memories.db")
    migrate(conn)
    assert {"memories", "audit_log", "schema_version"} <= _tables(conn)
    assert schema_version(conn) == len(MIGRATIONS)
    conn.close()


def test_migrate_is_idempotent(tmp_path):
    conn = connect(tmp_path / "memories.db")
    migrate(conn)
    migrate(conn)
    assert schema_version(conn) == len(MIGRATIONS)
    conn.close()


def test_category_check_constraint_rejects_bad_value(tmp_path):
    conn = connect(tmp_path / "memories.db")
    migrate(conn)
    import pytest
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO memories (id, content, category, scope_type, scope_key, created_at) "
            "VALUES ('m1', 'x', 'nonsense', 'user', '*', '2026-07-03T00:00:00')"
        )
    conn.close()


def test_upgrade_keeps_every_existing_memory_and_accepts_goals(tmp_path):
    conn = connect(tmp_path / "memories.db")
    conn.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
    for migration in MIGRATIONS[:2]:
        conn.executescript(migration)
    conn.execute("INSERT INTO schema_version (version) VALUES (2)")
    conn.execute(
        "INSERT INTO memories (id, content, category, scope_type, scope_key, status, confidence,"
        " source_harness, source_session, evidence, created_at, times_retrieved, episode_id)"
        " VALUES ('m1', 'User prefers pytest', 'preference', 'project', 'repo', 'confirmed', 0.8,"
        " 'codex', 's1', 'pytest please', '2026-09-01T00:00:00', 4, 'ep_1')"
    )
    conn.commit()
    before = dict(conn.execute("SELECT * FROM memories").fetchone())

    migrate(conn)

    assert schema_version(conn) == len(MIGRATIONS)
    assert [dict(row) for row in conn.execute("SELECT * FROM memories")] == [{**before, "said_by": None}]
    conn.execute(
        "INSERT INTO memories (id, content, category, scope_type, scope_key, created_at) "
        "VALUES ('m2', 'Land an Acme SWE III offer', 'goal', 'user', '*', '2026-09-25T00:00:00')"
    )
    indexes = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"idx_memories_scope", "idx_memories_status", "idx_memories_episode"} <= indexes
    conn.close()
