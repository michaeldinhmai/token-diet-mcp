"""Two-tier result cache: exact normalized-key lookup, then local embedding similarity."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from tokendiet.db import Database
from tokendiet.result_cache.embeddings import EmbedderRegistry, cosine_top, to_blob
from tokendiet.tokens import TokenCounter

MAX_CONTENT_CHARS = 2_000_000
MAX_TTL_HOURS = 24 * 365
DEFAULT_TTL_HOURS = 168
SEMANTIC_SCAN_LIMIT = 20_000
# Measured with `python -m tokendiet cache-calibrate` (CI runs it with the real model). For
# bge-small-en-v1.5, paraphrases score 0.85-0.98 but near misses that need a different answer
# ("undo last git commit" vs "undo last git push") reach 0.908; 0.92 is the lowest value that
# served none of them. The hashing embedder scores both lower; 0.90 served no near miss there.
DEFAULT_SIMILARITY = {"fastembed": 0.92, "hashing": 0.90}
_NAMESPACE = re.compile(r"^[\w.\-:/]{1,64}$")
_TRACKING = re.compile(r"^(utm_\w+|gclid|fbclid|mc_cid|mc_eid|ref_src)$", re.IGNORECASE)
_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_LIVE = f"(expires_at IS NULL OR expires_at > {_NOW})"


class CacheError(ValueError):
    """Bad input; message is safe to show the model."""


@dataclass(frozen=True, slots=True)
class CacheHit:
    entry_id: int
    tier: str            # exact | semantic
    similarity: float
    query: str           # the query the entry was stored under
    content: str
    source: str | None
    created_at: str
    expires_at: str | None
    token_count: int
    cost_tokens: int


# Edge punctuation that doesn't change what is being asked. Trailing + and # stay (C++, C#),
# and so does anything inside the text (node.js, v2.3, "a, b").
_EDGE_PUNCT = "?!.,;:…？！。、'\"`“”‘’«»¿¡()[]{}<>*_~ \t\r\n"


def normalize_query(query: str) -> str:
    """URLs: lowercase scheme/host, drop fragment + tracking params, sort params, trim trailing '/'.
    Text: casefold, collapse whitespace, strip punctuation at either end ("What is X?" == "what is x")."""
    q = (query or "").strip()
    if re.match(r"^https?://", q, re.IGNORECASE):
        parts = urlsplit(q)
        params = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k))
        path = parts.path.rstrip("/") or "/"
        netloc = parts.netloc.lower().removesuffix(":443").removesuffix(":80")
        return urlunsplit((parts.scheme.lower(), netloc, path, urlencode(params), ""))
    text = " ".join(q.casefold().split())
    return text.strip(_EDGE_PUNCT) or text  # a query that is all punctuation keeps it


def _legacy_normalize(query: str) -> str:
    """Key normalization before edge punctuation was stripped; still looked up so old entries hit."""
    q = (query or "").strip()
    return q if re.match(r"^https?://", q, re.IGNORECASE) else " ".join(q.casefold().split())


def key_hash(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def check_namespace(namespace: str) -> str:
    ns = (namespace or "default").strip()
    if not _NAMESPACE.match(ns):
        raise CacheError("namespace: 1-64 chars of letters, digits, '_', '-', '.', ':', '/'")
    return ns


class ResultCache:
    def __init__(self, db: Database, counter: TokenCounter, embedders: EmbedderRegistry,
                 default_similarity: float | None = None):
        self.db = db
        self.counter = counter
        self.embedders = embedders
        self.default_similarity = default_similarity  # None: pick by active embedder

    def put(self, query: str, content: str, namespace: str = "default", ttl_hours: float = DEFAULT_TTL_HOURS,
            source: str | None = None, cost_tokens: int | None = None) -> tuple[int, str, int]:
        """Store or replace. Returns (id, 'created'|'replaced', token_count)."""
        ns = check_namespace(namespace)
        norm = normalize_query(query)
        if not norm:
            raise CacheError("query must not be empty")
        if not content:
            raise CacheError("content must not be empty")
        if len(content) > MAX_CONTENT_CHARS:
            raise CacheError(f"content is {len(content)} chars; max is {MAX_CONTENT_CHARS}")
        if not 0 <= ttl_hours <= MAX_TTL_HOURS:
            raise CacheError(f"ttl_hours must be between 0 (never expires) and {MAX_TTL_HOURS}")
        if cost_tokens is not None and cost_tokens < 0:
            raise CacheError("cost_tokens must be >= 0")

        tokens = self.counter.count(content)
        embedder = self.embedders.get()
        blob = model = dim = None
        if embedder is not None:
            vec = embedder.embed([query.strip()])[0]
            blob, model, dim = to_blob(vec), embedder.model, len(vec)
        # ttl_hours is validated numeric above, so interpolating the seconds count is safe.
        expires_sql = "NULL" if ttl_hours == 0 else f"strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '+{int(round(ttl_hours * 3600))} seconds')"
        with self.db.transaction() as conn:
            # Lazy purge keeps the table bounded without a background job.
            conn.execute(
                f"DELETE FROM result_cache WHERE id IN (SELECT id FROM result_cache WHERE expires_at <= {_NOW} LIMIT 500)"
            )
            legacy = _legacy_normalize(query)
            if legacy != norm:
                # Re-storing an entry saved under the old key normalization replaces it.
                conn.execute("DELETE FROM result_cache WHERE namespace = ? AND key_hash = ?", (ns, key_hash(legacy)))
            existing = conn.execute(
                "SELECT id FROM result_cache WHERE namespace = ? AND key_hash = ?", (ns, key_hash(norm))
            ).fetchone()
            conn.execute(
                f"""INSERT INTO result_cache
                      (namespace, query, key_hash, content, source, token_count, cost_tokens,
                       embedding, embedding_model, embedding_dim, expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, {expires_sql})
                    ON CONFLICT (namespace, key_hash) DO UPDATE SET
                      query = excluded.query, content = excluded.content, source = excluded.source,
                      token_count = excluded.token_count, cost_tokens = excluded.cost_tokens,
                      embedding = excluded.embedding, embedding_model = excluded.embedding_model,
                      embedding_dim = excluded.embedding_dim, expires_at = excluded.expires_at,
                      created_at = {_NOW}, hit_count = 0, last_hit_at = NULL""",
                (ns, query.strip(), key_hash(norm), content, source, tokens, cost_tokens, blob, model, dim),
            )
            row = conn.execute("SELECT id FROM result_cache WHERE namespace = ? AND key_hash = ?",
                               (ns, key_hash(norm))).fetchone()
        return int(row["id"]), ("replaced" if existing else "created"), tokens

    def threshold(self) -> float:
        """Default semantic threshold: TOKENDIET_SIMILARITY if set, else the active embedder's."""
        if self.default_similarity is not None:
            return self.default_similarity
        embedder = self.embedders.get()
        kind = "fastembed" if embedder is not None and embedder.model.startswith("fastembed:") else "hashing"
        return DEFAULT_SIMILARITY[kind]

    def get(self, query: str, namespace: str = "default", min_similarity: float | None = None) -> CacheHit | None:
        ns = check_namespace(namespace)
        norm = normalize_query(query)
        if not norm:
            raise CacheError("query must not be empty")
        if min_similarity is not None and not 0.5 <= min_similarity <= 1.0:
            raise CacheError("min_similarity must be between 0.5 and 1.0")

        row = self.db.query_one(
            f"SELECT * FROM result_cache WHERE namespace = ? AND key_hash = ? AND {_LIVE}", (ns, key_hash(norm))
        )
        legacy = _legacy_normalize(query)
        if row is None and legacy != norm:
            row = self.db.query_one(
                f"SELECT * FROM result_cache WHERE namespace = ? AND key_hash = ? AND {_LIVE}", (ns, key_hash(legacy))
            )
        tier, sim = "exact", 1.0
        # Resolved only on an exact miss, so an exact hit never waits for the model to load.
        threshold = (self.threshold() if min_similarity is None else min_similarity) if row is None else 1.0
        if row is None and threshold < 1.0:
            embedder = self.embedders.get()
            if embedder is not None:
                qvec = embedder.embed([query.strip()])[0]
                cands = self.db.query(
                    f"""SELECT id, embedding FROM result_cache
                        WHERE namespace = ? AND embedding_model = ? AND embedding_dim = ? AND {_LIVE}
                        ORDER BY id DESC LIMIT {SEMANTIC_SCAN_LIMIT}""",
                    (ns, embedder.model, len(qvec)),
                )
                best = cosine_top(qvec, [(r["id"], r["embedding"]) for r in cands])
                if best is not None and best[1] >= threshold:
                    row = self.db.query_one("SELECT * FROM result_cache WHERE id = ?", (best[0],))
                    tier, sim = "semantic", best[1]
        if row is None:
            self._event(ns, "miss", None, None, 0)
            return None
        hit = CacheHit(
            entry_id=row["id"], tier=tier, similarity=round(sim, 4), query=row["query"], content=row["content"],
            source=row["source"], created_at=row["created_at"], expires_at=row["expires_at"],
            token_count=row["token_count"], cost_tokens=row["cost_tokens"] or row["token_count"],
        )
        self.db.execute(f"UPDATE result_cache SET hit_count = hit_count + 1, last_hit_at = {_NOW} WHERE id = ?", (hit.entry_id,))
        return hit

    def record_hit(self, hit: CacheHit, namespace: str, tokens_saved: int) -> None:
        self._event(check_namespace(namespace), hit.tier, hit.similarity, hit.entry_id, tokens_saved)

    def _event(self, ns: str, tier: str, sim: float | None, entry_id: int | None, saved: int) -> None:
        self.db.execute(
            "INSERT INTO cache_events (namespace, tier, similarity, entry_id, tokens_saved) VALUES (?, ?, ?, ?, ?)",
            (ns, tier, sim, entry_id, saved),
        )

    def stats(self, days: int = 30) -> dict:
        window = (f"-{int(days)} days",)
        entries = self.db.query(
            f"""SELECT namespace, COUNT(*) AS entries, SUM(token_count) AS stored_tokens, SUM(hit_count) AS hits,
                       SUM(embedding IS NOT NULL) AS embedded
                FROM result_cache WHERE {_LIVE} GROUP BY namespace ORDER BY entries DESC"""
        )
        events = self.db.query(
            """SELECT namespace, tier, COUNT(*) AS n, SUM(tokens_saved) AS saved, AVG(similarity) AS avg_sim
               FROM cache_events WHERE ts >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)
               GROUP BY namespace, tier""",
            window,
        )
        expired = self.db.query_one(f"SELECT COUNT(*) FROM result_cache WHERE NOT {_LIVE}")[0]
        return {"entries": [dict(r) for r in entries], "events": [dict(r) for r in events], "expired_pending": expired}
