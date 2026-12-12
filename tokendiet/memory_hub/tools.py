"""MCP tools for memory_hub."""

from __future__ import annotations

from mcp.server.mcpserver.exceptions import ToolError

from tokendiet.memory_hub.store import DEFAULT_DIGEST_TOKENS, MemoryError_, MemoryStore
from tokendiet.mcp_server import DietResult, TokenDietServer

MODULE = "memory_hub"


def register(server: TokenDietServer) -> None:
    store = MemoryStore(server.runtime.db)
    counter = server.runtime.counter

    @server.tool(MODULE, read_only=True)
    def get_working_context(project_name: str = "", max_tokens: int = DEFAULT_DIGEST_TOKENS) -> DietResult:
        """Compact markdown digest of global rules/preferences plus this project's rules, architecture
        and active state, under max_tokens (default 450). Call once at the start of a session.
        project_name: repo or project name (e.g. "token-diet"); empty for global only."""
        try:
            digest, full = store.working_context(project_name.strip() or None, counter, max_tokens)
        except MemoryError_ as exc:
            raise ToolError(str(exc)) from exc
        return DietResult(digest, baseline_text=full or None)

    @server.tool(MODULE, read_only=False, idempotent=True)
    def upsert_memory(scope: str, category: str, key: str, value: str) -> str:
        """Save or update one durable fact.
        scope: "global" or "project:<name>". category: rule | preference | architecture | active_state.
        key: short id, case/space-insensitive (e.g. "test_runner"); the same scope+key overwrites.
        value: the fact itself, concise (max 2000 chars)."""
        try:
            mem, status = store.upsert(scope, category, key, value)
        except MemoryError_ as exc:
            raise ToolError(str(exc)) from exc
        return f"{status} {mem.label()}"

    @server.tool(MODULE, read_only=True)
    def search_memory(query: str, scope: str = "", category: str = "", limit: int = 10) -> DietResult:
        """Keyword search (FTS5, stemmed) over saved memories. Returns id, scope, key and a snippet.
        Optional filters: scope ("global" / "project:<name>"), category."""
        try:
            hits = store.search(query, scope or None, category or None, limit)
        except MemoryError_ as exc:
            raise ToolError(str(exc)) from exc
        if not hits:
            return DietResult(f"no memories match {query!r}")
        # Retrieval, not compression: no savings claimed (get_working_context carries those).
        return DietResult("\n".join(f"{m.label()}: {' '.join(snip.split())}" for m, snip in hits))

    @server.tool(MODULE, read_only=False, destructive=True)
    def forget_memory(id_or_key: str, scope: str = "") -> str:
        """Delete a memory by id ("12" or "#12") or by key. If the key exists in several scopes,
        pass scope too."""
        try:
            gone = store.forget(id_or_key, scope or None)
        except MemoryError_ as exc:
            raise ToolError(str(exc)) from exc
        return "deleted " + ", ".join(m.label() for m in gone)
