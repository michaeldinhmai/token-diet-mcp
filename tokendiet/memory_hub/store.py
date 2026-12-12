"""Memory storage and retrieval on top of the shared state DB (tables in schema.sql)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tokendiet.db import Database
from tokendiet.tokens import TokenCounter

CATEGORIES = ("rule", "preference", "architecture", "active_state")
CATEGORY_TITLES = {
    "rule": "Rules",
    "preference": "Preferences",
    "architecture": "Architecture",
    "active_state": "Active state",
}
MAX_VALUE_CHARS = 2000
DIGEST_VALUE_CHARS = 240
DEFAULT_DIGEST_TOKENS = 450  # spec: < 500

_PROJECT_NAME = re.compile(r"^[A-Za-z0-9][\w.\-]{0,99}$")
_FTS_TERM = re.compile(r"\w[\w\-.]*", re.UNICODE)
_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"


class MemoryError_(ValueError):
    """Bad input or missing entry; message is safe to show the model."""


@dataclass(frozen=True, slots=True)
class Memory:
    id: int
    scope: str
    category: str
    key: str
    value: str
    updated_at: str

    def label(self) -> str:
        return f"#{self.id} {self.scope}/{self.category} {self.key}"


def normalize_scope(scope: str | None) -> str:
    """'global', 'project:<name>' or a bare project name -> canonical scope."""
    raw = (scope or "global").strip()
    if raw.lower() == "global":
        return "global"
    name = raw[len("project:"):] if raw.lower().startswith("project:") else raw
    name = name.strip()
    if not _PROJECT_NAME.match(name):
        raise MemoryError_(
            f"invalid scope {scope!r}: use 'global' or 'project:<name>' "
            "(name: letters, digits, '.', '_', '-', max 100 chars)"
        )
    return f"project:{name}"


def normalize_key(key: str) -> str:
    """Case- and whitespace-insensitive keys, so 'Test Runner' and 'test_runner' collide."""
    norm = re.sub(r"\s+", "_", (key or "").strip().lower())
    if not norm:
        raise MemoryError_("key must not be empty")
    if len(norm) > 200:
        raise MemoryError_("key must be at most 200 characters")
    return norm


def normalize_category(category: str) -> str:
    cat = (category or "").strip().lower().replace(" ", "_").replace("-", "_")
    if cat not in CATEGORIES:
        raise MemoryError_(f"invalid category {category!r}: use one of {', '.join(CATEGORIES)}")
    return cat


def _row(r) -> Memory:
    return Memory(r["id"], r["scope"], r["category"], r["key"], r["value"], r["updated_at"])


class MemoryStore:
    def __init__(self, db: Database):
        self.db = db

    # -- writes ----------------------------------------------------------------

    def upsert(self, scope: str, category: str, key: str, value: str) -> tuple[Memory, str]:
        """Insert or update; returns (memory, 'created' | 'updated' | 'unchanged')."""
        scope, category, key = normalize_scope(scope), normalize_category(category), normalize_key(key)
        value = (value or "").strip()
        if not value:
            raise MemoryError_("value must not be empty (use forget_memory to delete)")
        if len(value) > MAX_VALUE_CHARS:
            raise MemoryError_(
                f"value is {len(value)} chars; max is {MAX_VALUE_CHARS}. Store a summary, not a document."
            )
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM memories WHERE scope = ? AND key = ?", (scope, key)
            ).fetchone()
            if existing is None:
                cur = conn.execute(
                    "INSERT INTO memories (scope, category, key, value) VALUES (?, ?, ?, ?)",
                    (scope, category, key, value),
                )
                status, mem_id = "created", int(cur.lastrowid or 0)
            elif existing["value"] == value and existing["category"] == category:
                status, mem_id = "unchanged", int(existing["id"])
            else:
                conn.execute(
                    f"UPDATE memories SET category = ?, value = ?, updated_at = {_NOW} WHERE id = ?",
                    (category, value, existing["id"]),
                )
                status, mem_id = "updated", int(existing["id"])
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return _row(row), status

    def forget(self, id_or_key: str, scope: str | None = None) -> list[Memory]:
        """Delete by '#12' / '12', or by key (optionally scoped). Returns what was deleted."""
        ident = (id_or_key or "").strip()
        if not ident:
            raise MemoryError_("id_or_key must not be empty")
        with self.db.transaction() as conn:
            if re.fullmatch(r"#?\d+", ident):
                rows = conn.execute("SELECT * FROM memories WHERE id = ?", (int(ident.lstrip("#")),)).fetchall()
            else:
                key = normalize_key(ident)
                if scope:
                    rows = conn.execute(
                        "SELECT * FROM memories WHERE key = ? AND scope = ?", (key, normalize_scope(scope))
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT * FROM memories WHERE key = ?", (key,)).fetchall()
                    if len(rows) > 1:
                        where = ", ".join(f"#{r['id']} ({r['scope']})" for r in rows)
                        raise MemoryError_(f"key {key!r} exists in several scopes: {where}. Pass scope or an id.")
            if not rows:
                raise MemoryError_(f"no memory matches {ident!r}" + (f" in {scope}" if scope else ""))
            conn.executemany("DELETE FROM memories WHERE id = ?", [(r["id"],) for r in rows])
        return [_row(r) for r in rows]

    # -- reads -----------------------------------------------------------------

    def get(self, mem_id: int) -> Memory | None:
        r = self.db.query_one("SELECT * FROM memories WHERE id = ?", (mem_id,))
        return _row(r) if r else None

    def search(
        self, query: str, scope: str | None = None, category: str | None = None, limit: int = 10
    ) -> list[tuple[Memory, str]]:
        """FTS5 search, AND of terms first, OR as fallback. Returns (memory, snippet)."""
        terms = _FTS_TERM.findall(query or "")
        if not terms:
            raise MemoryError_("query has no searchable words")
        if not 1 <= limit <= 50:
            raise MemoryError_("limit must be between 1 and 50")
        quoted = ['"' + t.replace('"', '""') + '"' for t in terms[:20]]
        filters, params = [], []
        if scope:
            filters.append("m.scope = ?")
            params.append(normalize_scope(scope))
        if category:
            filters.append("m.category = ?")
            params.append(normalize_category(category))
        extra = "".join(f" AND {f}" for f in filters)
        sql = f"""
            SELECT m.*, snippet(memories_fts, 1, '[', ']', '…', 16) AS snip
            FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid
            WHERE memories_fts MATCH ? {extra}
            ORDER BY bm25(memories_fts, 4.0, 1.0, 0.5, 0.5), m.updated_at DESC
            LIMIT ?
        """
        for joiner in (" ", " OR "):
            rows = self.db.query(sql, (joiner.join(quoted), *params, limit))
            if rows or len(quoted) == 1:
                break
        return [(_row(r), r["snip"]) for r in rows]

    def for_context(self, project: str | None) -> list[Memory]:
        scopes = ["global"]
        if project:
            scopes.append(normalize_scope(project))
        marks = ",".join("?" * len(scopes))
        rows = self.db.query(
            f"SELECT * FROM memories WHERE scope IN ({marks}) ORDER BY updated_at DESC, id DESC", scopes
        )
        return [_row(r) for r in rows]

    # -- digest ----------------------------------------------------------------

    def working_context(
        self, project: str | None, counter: TokenCounter, max_tokens: int = DEFAULT_DIGEST_TOKENS
    ) -> tuple[str, str]:
        """Budgeted markdown digest. Returns (digest, full_unbudgeted_render) for savings accounting."""
        if not 50 <= max_tokens <= 4000:
            raise MemoryError_("max_tokens must be between 50 and 4000")
        project_scope = normalize_scope(project) if project else None
        memories = self.for_context(project)

        # Project entries override global entries with the same key.
        project_keys = {m.key for m in memories if m.scope == project_scope}
        memories = [m for m in memories if m.scope != "global" or m.key not in project_keys]

        def priority(m: Memory) -> int:
            is_proj = m.scope == project_scope
            order = {
                ("rule", True): 0, ("rule", False): 1, ("architecture", True): 2,
                ("active_state", True): 3, ("preference", True): 4, ("preference", False): 5,
                ("architecture", False): 6, ("active_state", False): 7,
            }
            return order[(m.category, is_proj)]

        def line(m: Memory, full: bool) -> str:
            value = " ".join(m.value.split())
            if not full and len(value) > DIGEST_VALUE_CHARS:
                value = value[: DIGEST_VALUE_CHARS - 1].rstrip() + "…"
            return f"- {m.key}: {value}"

        title = f"# Working context: {project_scope[8:]}" if project_scope else "# Working context (global)"
        full = _render(title, [(m, line(m, True)) for m in memories], project_scope)
        if not memories:
            hint = "No memories yet. Save conventions with upsert_memory(scope, category, key, value)."
            return f"{title}\n{hint}", ""

        budget = max_tokens - counter.count(title) - 20  # headings + footer allowance
        # Pass 1: fit as many memories as possible, long values shortened to DIGEST_VALUE_CHARS.
        chosen: list[tuple[Memory, str]] = []
        used = 0
        for m in sorted(memories, key=priority):  # stable: newest first within a priority
            text = line(m, False)
            cost = counter.count(text) + 1
            if used + cost > budget:
                continue
            chosen.append((m, text))
            used += cost
        # Pass 2: restore full values, highest priority first, wherever the leftover budget allows.
        # A memory is only shortened when keeping it whole would push something else out.
        for idx, (m, short) in enumerate(chosen):
            whole = line(m, True)
            if whole == short:
                continue
            extra = counter.count(whole) - counter.count(short)
            if used + extra <= budget:
                chosen[idx] = (m, whole)
                used += extra
        digest = _render(title, chosen, project_scope)
        dropped = len(memories) - len(chosen)
        if dropped:
            digest += f"\n(+{dropped} more; search_memory to see them)"
        return digest, full


def _render(title: str, items: list[tuple[Memory, str]], project_scope: str | None) -> str:
    out = [title]
    for cat in CATEGORIES:
        for scope_is_proj in (False, True):
            group = [t for m, t in items if m.category == cat and (m.scope == project_scope) == scope_is_proj]
            if not group:
                continue
            suffix = " (project)" if scope_is_proj else (" (global)" if project_scope else "")
            out.append(f"## {CATEGORY_TITLES[cat]}{suffix}")
            out.extend(group)
    return "\n".join(out)
