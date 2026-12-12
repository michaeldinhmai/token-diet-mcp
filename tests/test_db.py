from __future__ import annotations

import sqlite3
import threading

from tokendiet.db import SCHEMA_VERSION, Database, DatabaseError, ToolCallRecord

from tests._util import temp_settings


def _rec(**kw):
    base = dict(module="core", tool="t", input_tokens=5, output_tokens=100, baseline_tokens=1000,
                duration_ms=1.5, ok=True, tokenizer="heuristic-v1")
    base.update(kw)
    return ToolCallRecord(**base)


def test_schema_created_with_expected_tables():
    with temp_settings() as s:
        db = Database(s.db_path)
        assert db.schema_version() == SCHEMA_VERSION
        names = {r[0] for r in db.query("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
        for t in ("tool_calls", "memories", "memories_fts", "command_runs", "ast_cache",
                  "result_cache", "v_savings_by_module"):
            assert t in names, t
        assert db.query_one("PRAGMA journal_mode")[0] == "wal"
        db.close()


def test_init_is_idempotent_and_reopenable():
    with temp_settings() as s:
        Database(s.db_path).connection()
        db = Database(s.db_path)
        assert db.schema_version() == SCHEMA_VERSION
        db.close()


def test_refuses_newer_schema():
    with temp_settings() as s:
        s.db_path.parent.mkdir(parents=True)
        raw = sqlite3.connect(s.db_path)
        raw.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        raw.close()
        try:
            Database(s.db_path).connection()
        except DatabaseError as exc:
            assert "newer" in str(exc)
            return
        raise AssertionError("opened a future schema")


def test_log_tool_call_and_generated_savings():
    with temp_settings() as s:
        db = Database(s.db_path)
        db.log_tool_call(_rec())
        db.log_tool_call(_rec(baseline_tokens=None, output_tokens=40))     # no claim -> 0 saved
        db.log_tool_call(_rec(baseline_tokens=50, output_tokens=80))       # worse than baseline -> negative
        db.log_tool_call(_rec(module="log_distiller", ok=False, error="x" * 5000))
        saved = [r[0] for r in db.query("SELECT tokens_saved FROM tool_calls ORDER BY id")]
        assert saved == [900, 0, -30, 900], saved
        err = db.query_one("SELECT error FROM tool_calls WHERE ok = 0")[0]
        assert len(err) == 2000
        by = {r["module"]: r for r in db.savings_by_module(30)}
        assert by["core"]["tokens_saved"] == 870
        assert by["log_distiller"]["errors"] == 1
        db.close()


def test_savings_by_module_rejects_bad_window():
    with temp_settings() as s:
        db = Database(s.db_path)
        try:
            db.savings_by_module(0)
        except ValueError:
            return
        finally:
            db.close()
        raise AssertionError("accepted days=0")


def test_transaction_rolls_back():
    with temp_settings() as s:
        db = Database(s.db_path)
        try:
            with db.transaction() as conn:
                conn.execute("INSERT INTO memories (scope, category, key, value) VALUES ('global','rule','k','v')")
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert db.query_one("SELECT COUNT(*) FROM memories")[0] == 0
        db.close()


def test_memory_constraints_and_fts_triggers():
    with temp_settings() as s:
        db = Database(s.db_path)
        db.execute("INSERT INTO memories (scope, category, key, value) VALUES "
                   "('project:token-diet','architecture','db','SQLite WAL with FTS5 search')")
        hits = db.query("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'searching'")  # porter stem
        assert len(hits) == 1
        db.execute("UPDATE memories SET value = 'Postgres' WHERE key = 'db'")
        assert db.query("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'sqlite'") == []
        assert len(db.query("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'postgres'")) == 1
        db.execute("DELETE FROM memories")
        assert db.query("SELECT rowid FROM memories_fts WHERE memories_fts MATCH 'postgres'") == []
        for bad in (("bogus", "rule"), ("global", "opinion"), ("project:", "rule")):
            try:
                db.execute("INSERT INTO memories (scope, category, key, value) VALUES (?,?,'k','v')", bad)
            except sqlite3.IntegrityError:
                continue
            raise AssertionError(f"accepted {bad}")
        db.close()


def test_concurrent_threads_share_db():
    with temp_settings() as s:
        db = Database(s.db_path)
        db.connection()
        errors: list[BaseException] = []

        def worker():
            try:
                for _ in range(25):
                    db.log_tool_call(_rec())
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        assert db.query_one("SELECT COUNT(*) FROM tool_calls")[0] == 200
        db.close()


def test_concurrent_first_open_from_two_handles():
    # Simulates Claude Desktop and Cursor starting at the same moment.
    with temp_settings() as s:
        errors: list[BaseException] = []

        def opener():
            try:
                Database(s.db_path).connection()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=opener) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors


def test_migrates_v1_database_to_current():
    with temp_settings() as s:
        db = Database(s.db_path)
        db.connection()
        db.execute("DROP TABLE cache_events")
        db.execute("ALTER TABLE result_cache DROP COLUMN cost_tokens")
        db.execute("PRAGMA user_version = 1")
        db.close()
        db = Database(s.db_path)
        assert db.schema_version() == SCHEMA_VERSION == 2
        cols = {r[1] for r in db.query("PRAGMA table_info(result_cache)")}
        assert "cost_tokens" in cols
        db.execute("INSERT INTO cache_events (namespace, tier) VALUES ('default', 'miss')")
        db.close()
