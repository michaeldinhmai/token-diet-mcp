-- token-diet-mcp unified state database (~/.tokendiet/state.db)
-- Full schema at version 2 (fresh databases). Existing databases are upgraded
-- by tokendiet/migrations/NNNN_*.sql instead. Applied by tokendiet/db.py inside BEGIN IMMEDIATE, so
-- several MCP server processes (Claude Desktop, Claude Code, Cursor) can start
-- against the same file at once. Every statement must stay idempotent.
--
-- Timestamps are ISO-8601 UTC text with millisecond precision.

------------------------------------------------------------------------------
-- Instrumentation: one row per MCP tool invocation, written by mcp_server.py
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tool_calls (
    id               INTEGER PRIMARY KEY,
    ts               TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    module           TEXT    NOT NULL,          -- core | memory_hub | log_distiller | context_pruner | result_cache
    tool             TEXT    NOT NULL,
    input_tokens     INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens    INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    -- Tokens the agent would have consumed without this tool (full file, raw
    -- log, uncached fetch). NULL means the tool makes no savings claim.
    baseline_tokens  INTEGER          CHECK (baseline_tokens IS NULL OR baseline_tokens >= 0),
    -- Can be negative: a tool that returns more than the baseline is reported honestly.
    tokens_saved     INTEGER GENERATED ALWAYS AS (
                         CASE WHEN baseline_tokens IS NULL THEN 0
                              ELSE baseline_tokens - output_tokens END
                     ) STORED,
    duration_ms      REAL    NOT NULL DEFAULT 0,
    ok               INTEGER NOT NULL DEFAULT 1 CHECK (ok IN (0, 1)),
    error            TEXT,
    tokenizer        TEXT    NOT NULL           -- heuristic-v1 | tiktoken:cl100k_base
);
CREATE INDEX IF NOT EXISTS idx_tool_calls_ts          ON tool_calls (ts);
CREATE INDEX IF NOT EXISTS idx_tool_calls_module_tool ON tool_calls (module, tool);

CREATE VIEW IF NOT EXISTS v_savings_by_module AS
SELECT module,
       COUNT(*)                         AS calls,
       SUM(ok = 0)                      AS errors,
       SUM(input_tokens)                AS input_tokens,
       SUM(output_tokens)               AS output_tokens,
       SUM(COALESCE(baseline_tokens,0)) AS baseline_tokens,
       SUM(tokens_saved)                AS tokens_saved,
       ROUND(AVG(duration_ms), 2)       AS avg_ms,
       MIN(ts)                          AS first_call,
       MAX(ts)                          AS last_call
FROM tool_calls
GROUP BY module;

------------------------------------------------------------------------------
-- Module 3: memory_hub (Phase 2)
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY,
    scope       TEXT NOT NULL CHECK (scope = 'global' OR (scope LIKE 'project:_%')),
    category    TEXT NOT NULL CHECK (category IN ('rule', 'architecture', 'preference', 'active_state')),
    key         TEXT NOT NULL CHECK (length(key) BETWEEN 1 AND 200),
    value       TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (scope, key)
);
CREATE INDEX IF NOT EXISTS idx_memories_scope_cat ON memories (scope, category);

-- External-content FTS5 index kept in sync by triggers below.
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5 (
    key, value, category, scope,
    content = 'memories',
    content_rowid = 'id',
    tokenize = 'porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts (rowid, key, value, category, scope)
    VALUES (new.id, new.key, new.value, new.category, new.scope);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts (memories_fts, rowid, key, value, category, scope)
    VALUES ('delete', old.id, old.key, old.value, old.category, old.scope);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts (memories_fts, rowid, key, value, category, scope)
    VALUES ('delete', old.id, old.key, old.value, old.category, old.scope);
    INSERT INTO memories_fts (rowid, key, value, category, scope)
    VALUES (new.id, new.key, new.value, new.category, new.scope);
END;

------------------------------------------------------------------------------
-- Module 4: log_distiller (Phase 2) - audit trail for run_and_distill
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS command_runs (
    id                INTEGER PRIMARY KEY,
    ts                TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    command           TEXT    NOT NULL,
    cwd               TEXT    NOT NULL,
    allowed           INTEGER NOT NULL CHECK (allowed IN (0, 1)),
    deny_reason       TEXT,
    exit_code         INTEGER,
    duration_ms       REAL,
    format_detected   TEXT,
    raw_tokens        INTEGER CHECK (raw_tokens IS NULL OR raw_tokens >= 0),
    distilled_tokens  INTEGER CHECK (distilled_tokens IS NULL OR distilled_tokens >= 0)
);
CREATE INDEX IF NOT EXISTS idx_command_runs_ts ON command_runs (ts);

------------------------------------------------------------------------------
-- Module 1: context_pruner (Phase 3) - AST symbol tables
------------------------------------------------------------------------------
-- Keyed by path + content hash: an edited file misses the cache, a renamed or
-- copied file can reuse a parse via idx_ast_cache_sha.
CREATE TABLE IF NOT EXISTS ast_cache (
    file_path       TEXT    NOT NULL,           -- absolute, resolved path
    content_sha256  TEXT    NOT NULL CHECK (length(content_sha256) = 64),
    language        TEXT    NOT NULL,
    symbols_json    TEXT    NOT NULL CHECK (json_valid(symbols_json)),
    source_tokens   INTEGER NOT NULL CHECK (source_tokens >= 0),
    parser_version  TEXT    NOT NULL,           -- grammar/extractor version; bump to invalidate
    parsed_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (file_path, content_sha256)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_ast_cache_sha ON ast_cache (content_sha256);

------------------------------------------------------------------------------
-- Module 2: result_cache (Phase 4) - exact + semantic tool-result cache
------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS result_cache (
    id               INTEGER PRIMARY KEY,
    namespace        TEXT    NOT NULL DEFAULT 'default',
    query            TEXT    NOT NULL,          -- original query/URL as given
    key_hash         TEXT    NOT NULL CHECK (length(key_hash) = 64),  -- sha256 of normalized query
    content          TEXT    NOT NULL,
    source           TEXT,                      -- e.g. web_fetch, docs, subagent
    token_count      INTEGER NOT NULL CHECK (token_count >= 0),
    -- Tokens spent producing the content (sub-agent run, raw page before summarizing).
    -- A hit saves this much; NULL means "same as token_count".
    cost_tokens      INTEGER CHECK (cost_tokens IS NULL OR cost_tokens >= 0),
    embedding        BLOB,                      -- float32 little-endian vector; NULL until embedded
    embedding_model  TEXT,
    embedding_dim    INTEGER CHECK (embedding_dim IS NULL OR embedding_dim > 0),
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    expires_at       TEXT,                      -- NULL = never expires
    hit_count        INTEGER NOT NULL DEFAULT 0 CHECK (hit_count >= 0),
    last_hit_at      TEXT,
    UNIQUE (namespace, key_hash)
);
CREATE INDEX IF NOT EXISTS idx_result_cache_ns_exp ON result_cache (namespace, expires_at);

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
