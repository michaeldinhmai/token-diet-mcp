# token-diet-mcp

Local-first MCP server that cuts the tokens Claude Desktop, Claude Code and Cursor spend on
whole-file reads, raw logs, repeated lookups and re-explained conventions. Runs over stdio,
stores everything in `~/.tokendiet/state.db`, sends nothing off the machine.

## Layout

```
token-diet-mcp/
├── pyproject.toml            # package metadata, deps, console scripts
├── requirements.txt
├── README.md
├── tokendiet/
│   ├── __init__.py           # __version__
│   ├── __main__.py           # CLI: mcp | init | stats | mcp-setup
│   ├── config.py             # Settings from TOKENDIET_* env vars
│   ├── db.py                 # SQLite: WAL, per-thread connections, schema init, tool_calls logging
│   ├── schema.sql            # schema v1 for all four modules
│   ├── tokens.py             # heuristic counter, optional tiktoken
│   ├── mcp_server.py         # MCPServer + instrumented tool decorator + core tools
│   ├── setup_clients.py      # config for Claude Desktop / Claude Code / Cursor
│   ├── memory_hub/
│   │   ├── store.py          # upsert/search/forget, budgeted working-context digest
│   │   └── tools.py          # get_working_context, upsert_memory, search_memory, forget_memory
│   ├── log_distiller/
│   │   ├── text.py           # ANSI/\r/timestamp cleanup, repeat + frame collapsing
│   │   ├── detect.py         # weighted signature scoring per format
│   │   ├── pipelines.py      # python_traceback, pytest, playwright, gradle_java, node_ts, docker_ci, status_lines, generic_log
│   │   ├── core.py           # distill(): detect -> extract -> fit to max_lines
│   │   ├── runner.py         # guarded subprocess runner (allowlist, no shell, timeout)
│   │   └── tools.py          # distill_log, run_and_distill
│   ├── context_pruner/
│   │   ├── languages.py      # grammar registry (lazy, optional per language)
│   │   ├── symbols.py        # tree-sitter extraction + ast_cache (path + SHA-256 + parser version)
│   │   ├── skeleton.py       # repo_skeleton tree, read_symbol rendering with minimal imports
│   │   ├── diff.py           # smart_diff noise filtering
│   │   └── tools.py          # repo_skeleton, read_symbol, smart_diff
│   ├── result_cache/
│   │   ├── embeddings.py     # fastembed (local ONNX) or dependency-free hashing embedder
│   │   ├── store.py          # exact + semantic lookup, TTL, lazy purge, lookup events
│   │   └── tools.py          # cache_get, cache_put, cache_stats
│   ├── dashboard.py          # `stats` CLI + diet_stats tool
│   └── migrations/           # NNNN_*.sql upgrades for existing state.db files
└── tests/
    ├── run_tests.py          # plain-assert runner, no pytest needed
    ├── _util.py
    ├── test_config_tokens.py
    ├── test_db.py
    ├── test_server.py        # in-memory client + real stdio handshake
    ├── test_setup_cli.py
    ├── test_memory_hub.py
    ├── test_log_distiller.py # runs every fixture, asserts root cause kept and noise dropped
    ├── test_runner.py        # guardrails, real subprocess, timeout kill
    ├── test_context_pruner.py
    ├── test_result_cache.py
    └── fixtures/             # pytest/tsc/jest/traceback logs from real runs; gradle/maven/playwright/docker/GHA/service hand-built
```

Module folders appear in their phase. The server imports `tokendiet.<module>.tools` and calls
`register(server)` for each one present, so adding a module needs no server edits. A module
whose optional dependency is missing (tree-sitter, fastembed) is skipped with a warning
instead of taking the whole server down.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # 3.11+; sqlite3 must have FTS5
pip install -e '.[ast,semantic]'          # tree-sitter grammars + fastembed (both optional)
python -m tokendiet embed-warmup          # one-time ~67 MB model download, so the first cache_get isn't slow
python -m tokendiet cache-calibrate       # paraphrase vs near-miss similarity for your embedder
python -m tokendiet init                  # creates ~/.tokendiet/state.db
python -m tests.run_tests                 # plain-assert tests
python -m tokendiet mcp-setup             # print config for all three clients
python -m tokendiet mcp-setup --client claude-desktop --write   # or install it (backs up first)
python -m tokendiet install-hooks         # make Claude Code use it automatically (below)
python -m tokendiet stats
```

## Run it automatically in Claude Code

```bash
python -m tokendiet install-hooks        # --dry-run to preview; uninstall-hooks to undo
```

Run it with the venv's python (on Windows: `.venv\Scripts\python.exe -m tokendiet install-hooks`);
the hooks call that interpreter by absolute path. It backs up and merges `~/.claude/settings.json`,
adds a short block to `~/.claude/CLAUDE.md`, and registers the MCP server at user scope. Re-running
replaces only token-diet's entries. After that, nothing needs to be called by name:

| Hook | What happens |
| --- | --- |
| SessionStart | Your saved global rules plus this repo's (`project:<git folder name>`) are injected, under 450 tokens. Nothing is injected when there are none. |
| PreToolUse `Read` | A whole-file read of a code file over 200 lines is answered with a line-numbered outline instead. Claude then reads the lines it needs with offset/limit. Reading the whole file a second time in the same session goes through. |
| PreToolUse `Bash` | A plain test/build command (same allowlist as `run_and_distill`) that your permission rules **already allow** is rewritten to `python -m tokendiet wrap -- '<command>'`, which runs it in bash, keeps the exit code, prints the distilled log and saves the full log under `~/.tokendiet/runs/`. Commands that would prompt you, match a deny/ask rule, use pipes/`&&`, or run in the background are left alone. |
| PostToolUse `Bash` | Output of a *successful* command over 80 lines that looks like a known build/test/CI format is replaced by its distilled form (full log saved). Unrecognised output (git log, cat, ls) is never touched. |

Why the Bash wrapper: Claude Code lets PostToolUse replace output only for commands that succeed.
Failing runs go to PostToolUseFailure, which can't change what Claude sees, and those are the long
ones. A PreToolUse rewrite only takes effect with `permissionDecision: "allow"`, so the hook gives
that only when your own rules already allow the original command.

Every hook fails open: on any error the tool call runs untouched and the traceback goes to
`~/.tokendiet/hooks.log`. Savings show up in `python -m tokendiet stats` as `hook:*` rows;
follow-up partial reads of an outlined file are charged back against its savings.

Turn parts off with `install-hooks --no-session/--no-read/--no-bash`, or per environment with
`TOKENDIET_HOOK_SESSION=0`, `TOKENDIET_HOOK_READ=0`, `TOKENDIET_HOOK_BASH=0`, `TOKENDIET_HOOK_WRAP=0`.
Thresholds: `TOKENDIET_READ_MIN_LINES` (200), `TOKENDIET_POST_MIN_LINES` (80),
`TOKENDIET_WRAP_MIN_LINES` (40), `TOKENDIET_CONTEXT_TOKENS` (450).

## Writing a tool

```python
from tokendiet.mcp_server import DietResult, TokenDietServer

def register(server: TokenDietServer) -> None:
    @server.tool("log_distiller")
    def distill_log(raw_text_or_file_path: str, max_lines: int = 60) -> DietResult:
        """Docstring becomes the tool description."""
        raw = ...
        return DietResult(distilled, baseline_text=raw)
```

Each call writes a `tool_calls` row (input, output and baseline tokens, duration, error) and
logs `module.tool out=… baseline=… saved=… (n%)` to stderr. Return a plain `str` when the
tool makes no savings claim. Raise `ToolError` for messages the model should see.

## Settings

| env var | default | |
|---|---|---|
| `TOKENDIET_HOME` | `~/.tokendiet` | state directory |
| `TOKENDIET_DB` | `$TOKENDIET_HOME/state.db` | |
| `TOKENDIET_TOKENIZER` | `heuristic` | `tiktoken` needs `pip install -e .[tiktoken]` and downloads cl100k_base once |
| `TOKENDIET_USD_PER_MTOK` | `3.00` | price used for $ estimates |
| `TOKENDIET_LOG_LEVEL` | `INFO` | stderr only; stdout is the MCP channel |
| `TOKENDIET_RUN_ALLOW` | | extra executables `run_and_distill` may launch, comma-separated |
| `TOKENDIET_RUN_TIMEOUT` | `300` | default `run_and_distill` timeout, seconds |
| `TOKENDIET_EMBEDDER` | `auto` | `fastembed`, `hashing` (offline, lexical), or `off` (exact tier only) |
| `TOKENDIET_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | any fastembed text model |
| `TOKENDIET_SIMILARITY` | `0.92` fastembed, `0.90` hashing | default semantic-hit threshold; run `cache-calibrate` to check it for your model |

## context_pruner

`repo_skeleton` lists files (git-tracked plus untracked-not-ignored, so `.gitignore` applies) with
one-line signatures and first docstring lines; private `_names` are hidden unless asked. `read_symbol`
returns one definition with its enclosing class header and only the imports its body references.
Parses are cached in `ast_cache` by path + SHA-256 + extractor/grammar version, and identical content
under another path reuses the parse. `smart_diff` runs `git diff -w --ignore-blank-lines` and lists
lockfiles, generated/minified/vendored files (including `linguist-generated` in `.gitattributes`),
binaries and whitespace-only files by name with their +/- counts instead of their content. Output is
capped at `max_total_lines` (default 600) and 120 lines per file; files past the cap are listed under
"not shown" with their counts so you can diff them one at a time.

## result_cache

`cache_get` tries an exact match on the normalized query first (URLs lose fragments and `utm_*`
params, query strings are sorted, text is casefolded with punctuation at either end dropped, so
"What is X?" and "what is x" are the same key), then compares a local embedding against live
entries in the same namespace and model. A hit counts `cost_tokens` as saved: what producing the
result took (a sub-agent run, a raw page before summarizing), defaulting to the content's own size.
Every lookup is logged in `cache_events` (exact / semantic / miss) for hit-rate stats. With fastembed
installed the model loads in a background thread at server start; if it can't load (offline first run)
the cache falls back to the hashing embedder, which matches reworded queries that share most words but
not synonyms.

The fastembed default is 0.92, measured with `python -m tokendiet cache-calibrate` (CI runs it against
the real bge-small model). Reworded questions scored 0.85 to 0.98, but questions that share most words
and need a different answer scored up to 0.91 ("undo the last git commit" vs "undo the last git push").
At 0.90 two of those twelve came back as wrong cached answers; at 0.92 none did, while 9 of 12
paraphrases still hit. A miss costs one fetch; a wrong hit costs a wrong answer, so the default leans strict.

## run_and_distill guardrails

No shell (pipes, `&&`, redirection are rejected, not passed through). The executable must be on an
allowlist of build/test/lint tools, and general-purpose ones are pinned to safe subcommands
(`python -m pytest`, `npm test|run`, `go test|build|vet`, `docker build`…). `python <script>.py` is
allowed when the script resolves (symlinks followed) to a file inside `cwd`; `python -c` and scripts
elsewhere are not. `./gradlew`-style paths must sit inside `cwd`. Timeout kills the whole process group; output is captured to a temp file and
capped at 16 MB. Every attempt, allowed or denied, lands in `command_runs`. The tool is annotated
destructive, so clients ask before each call. This blocks casual `rm`/`curl`/`git push`; it is not a
sandbox, since `npm run x` and `make` run whatever the project defines.

Bare executables resolve in the project's virtualenv first: a `.venv`, `venv` or `env` directory with
a `pyvenv.cfg`, in `cwd` or a parent up to the git root (`bin/` on macOS/Linux, `Scripts\` on Windows).
`python`, `python3` and `py` all map to that venv's python, and the child process gets `VIRTUAL_ENV`
and the venv on `PATH`, so a runner that calls `python` itself stays in the venv too. With no venv,
the MCP server's own `PATH` decides. The output header says `[venv: .venv]` when one was used.

`status_lines` handles runners that print one `ok <name>` / `FAIL <name>` line per check (a
hand-rolled `tests/run_all.py`, TAP, shell harnesses): passing lines collapse to a count, and each
FAIL keeps the lines printed right after it, grouped under the test file that produced it.

`distill_log` only claims token savings when given a file path: text pasted into the call was already
paid for when the model wrote it.

Neither counter is Claude's tokenizer. Savings are reported as baseline minus output measured
with the same counter, so the ratio holds even where absolute counts drift.
