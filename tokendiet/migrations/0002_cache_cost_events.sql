-- v1 -> v2: what a cached result cost to produce, and a per-lookup event log
-- (exact / semantic / miss) for hit-rate stats. Runs inside BEGIN IMMEDIATE.
ALTER TABLE result_cache ADD COLUMN cost_tokens INTEGER CHECK (cost_tokens IS NULL OR cost_tokens >= 0);

CREATE TABLE IF NOT EXISTS cache_events (
    id           INTEGER PRIMARY KEY,
    ts           TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    namespace    TEXT    NOT NULL,
    tier         TEXT    NOT NULL CHECK (tier IN ('exact', 'semantic', 'miss')),
    similarity   REAL,
    entry_id     INTEGER,
    tokens_saved INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_cache_events_ts ON cache_events (ts);
