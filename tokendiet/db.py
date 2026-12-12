"""SQLite foundation: one state database shared by every module and every client.

Claude Desktop, Claude Code and Cursor each spawn their own stdio server
process against the same file, and the MCP SDK runs sync tools on worker
threads. So:

* WAL mode + busy_timeout let readers and one writer coexist across processes.
* Connections are per-thread (sqlite3 objects must not cross threads).
* Schema init runs under BEGIN IMMEDIATE and is idempotent, so concurrent
  first starts don't race.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2
BUSY_TIMEOUT_MS = 5_000
_ERROR_MAX_CHARS = 2_000


class DatabaseError(RuntimeError):
    """The state database can't be opened, migrated or written."""


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    module: str
    tool: str
    input_tokens: int
    output_tokens: int
    baseline_tokens: int | None
    duration_ms: float
    ok: bool
    tokenizer: str
    error: str | None = None


def _load_schema() -> str:
    return resources.files("tokendiet").joinpath("schema.sql").read_text(encoding="utf-8")


def _load_migrations() -> dict[int, str]:
    """tokendiet/migrations/NNNN_name.sql -> {NNNN: sql}. Each upgrades NNNN-1 to NNNN."""
    out: dict[int, str] = {}
    folder = resources.files("tokendiet").joinpath("migrations")
    for item in folder.iterdir():
        name = item.name
        if name.endswith(".sql") and name[:4].isdigit():
            out[int(name[:4])] = item.read_text(encoding="utf-8")
    return out


def _check_sqlite_features(conn: sqlite3.Connection) -> None:
    major, minor, _ = sqlite3.sqlite_version_info
    if (major, minor) < (3, 31):
        # Generated columns (tool_calls.tokens_saved) need 3.31+.
        raise DatabaseError(f"SQLite {sqlite3.sqlite_version} is too old; token-diet needs 3.31 or newer")
    try:
        conn.execute("CREATE VIRTUAL TABLE temp.__fts5_probe USING fts5(x)")
        conn.execute("DROP TABLE temp.__fts5_probe")
    except sqlite3.OperationalError as exc:
        raise DatabaseError(
            "This Python's sqlite3 was built without FTS5, which memory_hub needs. "
            "Use a python.org, Homebrew or uv-managed Python."
        ) from exc


class Database:
    """Thread-safe handle on the state database. Cheap to share; open once per process."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._local = threading.local()
        self._init_lock = threading.Lock()
        self._initialized = False
        self._closed = False
        self._all_conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()

    # -- connections ---------------------------------------------------------

    def _open(self) -> sqlite3.Connection:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self.path,
                timeout=BUSY_TIMEOUT_MS / 1000,
                isolation_level=None,  # autocommit; transactions are explicit via transaction()
                check_same_thread=True,
            )
        except (OSError, sqlite3.Error) as exc:
            raise DatabaseError(f"cannot open state database at {self.path}: {exc}") from exc

        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            mode = self._enable_wal(conn)
            if str(mode).lower() != "wal":
                # Network filesystems can refuse WAL. Still works, with more lock contention.
                log.warning("SQLite refused WAL mode for %s (got %s)", self.path, mode)
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
        except sqlite3.Error as exc:
            conn.close()
            raise DatabaseError(f"cannot configure state database at {self.path}: {exc}") from exc
        return conn

    @staticmethod
    def _enable_wal(conn: sqlite3.Connection) -> str:
        """Switch to WAL, retrying: on a brand-new file, two processes converting it
        at once get SQLITE_BUSY immediately (the busy handler doesn't cover it)."""
        deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
        delay = 0.01
        while True:
            try:
                return str(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0])
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" not in msg and "busy" not in msg) or time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.25)

    def connection(self) -> sqlite3.Connection:
        """This thread's connection, opened (and the schema ensured) on first use."""
        if self._closed:
            raise DatabaseError("database handle is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open()
            self._local.conn = conn
            with self._conns_lock:
                self._all_conns.append(conn)
        if not self._initialized:
            self._ensure_schema(conn)
        return conn

    def close(self) -> None:
        """Close every connection this handle opened, from any thread."""
        self._closed = True
        with self._conns_lock:
            conns, self._all_conns = self._all_conns, []
        for conn in conns:
            try:
                conn.close()
            except sqlite3.ProgrammingError:
                # Owned by a worker thread; sqlite3 refuses cross-thread close.
                # The OS reclaims it at exit and WAL keeps the file consistent.
                pass
        self._local = threading.local()

    # -- schema --------------------------------------------------------------

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        with self._init_lock:
            if self._initialized:
                return
            _check_sqlite_features(conn)
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            if current > SCHEMA_VERSION:
                raise DatabaseError(
                    f"{self.path} has schema v{current}, newer than this token-diet (v{SCHEMA_VERSION}). "
                    "Upgrade the package, or point TOKENDIET_DB at another file."
                )
            if current == 0:
                self._run_script(conn, _load_schema(), SCHEMA_VERSION)
                log.info("initialized %s at schema v%d", self.path, SCHEMA_VERSION)
            elif current < SCHEMA_VERSION:
                migrations = _load_migrations()
                for version in range(current + 1, SCHEMA_VERSION + 1):
                    if version not in migrations:
                        raise DatabaseError(f"no migration to schema v{version}; reinstall token-diet")
                    self._run_script(conn, migrations[version], version)
                    log.info("migrated %s to schema v%d", self.path, version)
            self._initialized = True

    def _run_script(self, conn: sqlite3.Connection, sql: str, version: int) -> None:
        """Apply `sql` and set user_version atomically. If another process got there
        first (e.g. ALTER TABLE fails with a duplicate column), accept its result."""
        script = f"BEGIN IMMEDIATE;\n{sql}\nPRAGMA user_version = {version};\nCOMMIT;\n"
        try:
            conn.executescript(script)
        except sqlite3.Error as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            if conn.execute("PRAGMA user_version").fetchone()[0] >= version:
                return
            raise DatabaseError(f"schema v{version} failed for {self.path}: {exc}") from exc

    def schema_version(self) -> int:
        return int(self.connection().execute("PRAGMA user_version").fetchone()[0])

    # -- query helpers -------------------------------------------------------

    @contextmanager
    def transaction(self, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """BEGIN [IMMEDIATE] ... COMMIT, rolling back on any exception."""
        conn = self.connection()
        conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    def execute(self, sql: str, params: Sequence[Any] | dict[str, Any] = ()) -> sqlite3.Cursor:
        return self.connection().execute(sql, params)

    def query(self, sql: str, params: Sequence[Any] | dict[str, Any] = ()) -> list[sqlite3.Row]:
        return self.connection().execute(sql, params).fetchall()

    def query_one(self, sql: str, params: Sequence[Any] | dict[str, Any] = ()) -> sqlite3.Row | None:
        return self.connection().execute(sql, params).fetchone()

    # -- instrumentation -----------------------------------------------------

    def log_tool_call(self, rec: ToolCallRecord) -> int:
        """Insert one tool_calls row and return its id."""
        error = rec.error[:_ERROR_MAX_CHARS] if rec.error else None
        cur = self.execute(
            """
            INSERT INTO tool_calls
                (module, tool, input_tokens, output_tokens, baseline_tokens,
                 duration_ms, ok, error, tokenizer)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.module,
                rec.tool,
                max(0, rec.input_tokens),
                max(0, rec.output_tokens),
                None if rec.baseline_tokens is None else max(0, rec.baseline_tokens),
                round(rec.duration_ms, 3),
                1 if rec.ok else 0,
                error,
                rec.tokenizer,
            ),
        )
        return int(cur.lastrowid or 0)

    def savings_by_module(self, days: int | None = None) -> list[dict[str, Any]]:
        """Per-module totals, optionally limited to the last `days` days."""
        where, params = "", ()
        if days is not None:
            if days <= 0:
                raise ValueError("days must be positive")
            where = "WHERE ts >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)"
            params = (f"-{int(days)} days",)
        rows = self.query(
            f"""
            SELECT module,
                   COUNT(*)                         AS calls,
                   SUM(ok = 0)                      AS errors,
                   SUM(output_tokens)               AS output_tokens,
                   SUM(COALESCE(baseline_tokens,0)) AS baseline_tokens,
                   SUM(tokens_saved)                AS tokens_saved,
                   ROUND(AVG(duration_ms), 2)       AS avg_ms
            FROM tool_calls {where}
            GROUP BY module
            ORDER BY tokens_saved DESC, module
            """,
            params,
        )
        return [dict(r) for r in rows]
