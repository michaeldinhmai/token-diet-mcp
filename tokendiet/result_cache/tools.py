"""MCP tools for result_cache."""

from __future__ import annotations

import threading

from mcp.server.mcpserver.exceptions import ToolError

from tokendiet.mcp_server import DietResult, TokenDietServer
from tokendiet.result_cache.embeddings import EmbedderRegistry
from tokendiet.result_cache.store import DEFAULT_TTL_HOURS, CacheError, ResultCache

MODULE = "result_cache"


def build_cache(server: TokenDietServer) -> ResultCache:
    st = server.runtime.settings
    registry = EmbedderRegistry(st.embedder, st.embed_model, st.home / "models")
    return ResultCache(server.runtime.db, server.runtime.counter, registry, st.similarity)


def register(server: TokenDietServer) -> None:
    cache = build_cache(server)
    if cache.embedders.mode in ("auto", "fastembed"):
        # Load (and on first run, download) the model in the background so the first
        # cache_get doesn't stall the client. get() is idempotent and locked.
        threading.Thread(target=cache.embedders.get, name="tokendiet-embed-warmup", daemon=True).start()
    counter = server.runtime.counter
    settings = server.runtime.settings

    @server.tool(MODULE, read_only=False)
    def cache_get(query: str, namespace: str = "default", min_similarity: float = 0.0) -> DietResult:
        """Look up a cached result before repeating a web fetch, docs lookup or research task.
        Tier 1: exact match on the normalized query/URL. Tier 2: local embedding similarity
        >= min_similarity (0 = server default: 0.92 with the fastembed model, 0.90 with the
        fallback hashing embedder; 1.0 = exact only). Returns the cached content
        with where it came from, or a miss."""
        try:
            hit = cache.get(query, namespace, min_similarity or None)
        except CacheError as exc:
            raise ToolError(str(exc)) from exc
        if hit is None:
            return DietResult(f"[cache miss: {namespace}] fetch it, then cache_put the result")
        header = (
            f"[cache hit: {hit.tier}"
            + (f" {hit.similarity:.2f} for {hit.query!r}" if hit.tier == "semantic" else "")
            + f" | cached {hit.created_at[:16]}Z"
            + (f" | {hit.source}" if hit.source else "")
            + (f" | expires {hit.expires_at[:16]}Z" if hit.expires_at else "")
            + "]"
        )
        text = f"{header}\n{hit.content}"
        cache.record_hit(hit, namespace, hit.cost_tokens - counter.count(text))
        return DietResult(text, baseline_tokens=hit.cost_tokens)

    @server.tool(MODULE, read_only=False, idempotent=True)
    def cache_put(
        query: str,
        content: str,
        namespace: str = "default",
        ttl_hours: float = DEFAULT_TTL_HOURS,
        source: str = "",
        cost_tokens: int = 0,
    ) -> str:
        """Cache a result for later sessions and clients. query: the URL or question; content: the
        result worth keeping (ideally already summarized). ttl_hours: 168 by default, 0 = never
        expires. cost_tokens: tokens it took to produce this (e.g. a sub-agent's total); a future hit
        counts that as saved. 0 means the content's own size."""
        try:
            entry_id, status, tokens = cache.put(query, content, namespace, ttl_hours, source or None,
                                                 cost_tokens or None)
        except CacheError as exc:
            raise ToolError(str(exc)) from exc
        expiry = "never expires" if ttl_hours == 0 else f"expires in {ttl_hours:g}h"
        return f"cached #{entry_id} in {namespace} ({status}, {tokens} tokens, {expiry})"

    @server.tool(MODULE, read_only=True, idempotent=True)
    def cache_stats(days: int = 30) -> str:
        """Cache entries per namespace, lookup hit rate by tier (exact/semantic/miss), tokens and
        estimated dollars saved over the last `days` days, and which embedder is active."""
        if not 1 <= days <= 3650:
            raise ToolError("days must be between 1 and 3650")
        return render_cache_stats(cache.stats(days), days, settings.usd_per_mtok, cache.embedders.describe())


def render_cache_stats(data: dict, days: int, usd_per_mtok: float, embedder: str) -> str:
    lines = [f"result_cache (last {days}d) — embedder: {embedder}"]
    by_tier = {"exact": 0, "semantic": 0, "miss": 0}
    saved = 0
    for ev in data["events"]:
        by_tier[ev["tier"]] += ev["n"]
        saved += ev["saved"] or 0
    lookups = sum(by_tier.values())
    if lookups:
        hits = by_tier["exact"] + by_tier["semantic"]
        lines.append(
            f"lookups {lookups}: {by_tier['exact']} exact, {by_tier['semantic']} semantic, {by_tier['miss']} miss "
            f"(hit rate {hits / lookups:.0%})"
        )
    else:
        lines.append("no lookups yet")
    lines.append(f"tokens saved {saved:,} (~${saved / 1_000_000 * usd_per_mtok:.2f})")
    if data["entries"]:
        lines.append(f"{'namespace':<24}{'entries':>8}{'tokens':>10}{'hits':>7}")
        for e in data["entries"]:
            lines.append(f"{e['namespace'][:23]:<24}{e['entries']:>8}{e['stored_tokens'] or 0:>10}{e['hits'] or 0:>7}")
    else:
        lines.append("cache is empty")
    if data["expired_pending"]:
        lines.append(f"{data['expired_pending']} expired entries awaiting purge")
    return "\n".join(lines)
