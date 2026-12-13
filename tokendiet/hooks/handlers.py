"""`python -m tokendiet hook`: one entry point for every Claude Code hook event.

Reads the event JSON on stdin, prints the hook's JSON (or context text) on stdout,
always exits 0. Errors go to ~/.tokendiet/hooks.log and the tool call proceeds
untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from tokendiet.hooks.common import HookContext, display_path, env_flag, env_int

OUTLINE_MAX_LINES = 120
READ_DEFAULT_LIMIT = 2000  # Claude Code's Read returns at most this many lines without a limit


def main(stream: Any = None) -> int:
    stream = stream or sys.stdin
    try:
        raw = stream.buffer.read() if hasattr(stream, "buffer") else stream.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        event = json.loads(raw) if raw.strip() else {}
    except (OSError, ValueError):
        return 0
    if not isinstance(event, dict):
        return 0
    try:
        ctx = HookContext.from_env()
    except Exception:
        return 0  # bad TOKENDIET_* config: stay out of the way
    try:
        out = dispatch(ctx, event)
    except Exception:
        ctx.log_error(f"hook {event.get('hook_event_name')}/{event.get('tool_name')}")
        out = None
    finally:
        ctx.close()
    if out is None:
        return 0
    text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=True)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
    return 0


def dispatch(ctx: HookContext, event: dict[str, Any]) -> dict[str, Any] | str | None:
    name = event.get("hook_event_name")
    tool = event.get("tool_name")
    if name == "SessionStart" and env_flag("TOKENDIET_HOOK_SESSION"):
        return session_start(ctx, event)
    if name == "PreToolUse" and tool == "Read" and env_flag("TOKENDIET_HOOK_READ"):
        return pre_read(ctx, event)
    if name == "PreToolUse" and tool == "Bash" and env_flag("TOKENDIET_HOOK_BASH"):
        return pre_bash(ctx, event)
    if name == "PostToolUse" and tool == "Bash" and env_flag("TOKENDIET_HOOK_BASH"):
        return post_bash(ctx, event)
    return None


# -- SessionStart ------------------------------------------------------------------


def project_name(cwd: Path) -> str:
    """Repo folder name (git root), else the folder itself. Matches the scope Claude is told to use."""
    d = cwd
    for _ in range(40):
        if (d / ".git").exists():
            return d.name
        if d.parent == d:
            break
        d = d.parent
    return cwd.name


def session_start(ctx: HookContext, event: dict[str, Any]) -> str | None:
    from tokendiet.memory_hub.store import MemoryError_, MemoryStore, normalize_scope

    started = time.perf_counter()
    cwd = Path(event.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    name: str | None = project_name(cwd)
    try:
        normalize_scope(name)
    except MemoryError_:
        name = None
    store = MemoryStore(ctx.db)
    digest, full = store.working_context(name, ctx.counter, env_int("TOKENDIET_CONTEXT_TOKENS", 450, 50, 4000))
    if not full:
        return None  # nothing saved yet: inject nothing rather than a hint every session
    ctx.record("memory_hub", "hook:session_context", ctx.counter.count(digest), ctx.counter.count(full), started)
    scope = f"project:{name}" if name else "global"
    return f"{digest}\n(token-diet memory; save new conventions with upsert_memory, scope \"{scope}\" or \"global\")"


# -- PreToolUse Read ---------------------------------------------------------------


def _session_file(ctx: HookContext, session_id: str) -> Path:
    safe = hashlib.sha256(session_id.encode()).hexdigest()[:24]
    return ctx.session_dir() / f"{safe}.json"


def _load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, path)
    cutoff = time.time() - 3 * 86400
    for p in path.parent.glob("*.json"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass


def render_outline(fs: Any, total_lines: int) -> list[str]:
    lines: list[str] = []
    if fs.imports:
        first = min(i.start_line for i in fs.imports)
        last = max(i.start_line for i in fs.imports)
        lines.append(f"L{first}-{last} imports ({len(fs.imports)})")
    for sym in fs.symbols:
        doc = f"  # {sym.doc}" if sym.doc else ""
        lines.append(f"{'  ' * sym.depth}L{sym.start_line}-{sym.end_line} {sym.signature}{doc}")
    if len(lines) > OUTLINE_MAX_LINES:
        extra = len(lines) - OUTLINE_MAX_LINES
        lines = lines[:OUTLINE_MAX_LINES] + [f"… {extra} more symbols (Grep for a name, or read_symbol)"]
    return lines


def pre_read(ctx: HookContext, event: dict[str, Any]) -> dict[str, Any] | None:
    from tokendiet.context_pruner.languages import GrammarUnavailable, language_for
    from tokendiet.context_pruner.symbols import MAX_PARSE_BYTES, SymbolIndex, UnsupportedFile

    started = time.perf_counter()
    tool_input = event.get("tool_input") or {}
    raw_path = tool_input.get("file_path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    path = Path(os.path.expanduser(raw_path))
    if not path.is_absolute():
        path = Path(event.get("cwd") or os.getcwd()) / path
    if language_for(path) is None or not path.is_file():
        return None
    size = path.stat().st_size
    if size > MAX_PARSE_BYTES:
        return None
    session_id = str(event.get("session_id") or "")
    state_path = _session_file(ctx, session_id) if session_id else None
    state = _load_state(state_path) if state_path else {}
    outlined: dict[str, str] = state.setdefault("outlined", {})
    key = str(path.resolve())
    partial = tool_input.get("offset") is not None or tool_input.get("limit") is not None

    if partial or key in outlined:
        if key in outlined:
            # Charge follow-up reads of an outlined file against the outline's savings.
            text = path.read_bytes().decode("utf-8", errors="replace")
            if partial:
                lines = text.splitlines()
                start = max(int(tool_input.get("offset") or 1) - 1, 0)
                count = int(tool_input.get("limit") or READ_DEFAULT_LIMIT)
                text = "\n".join(lines[start:start + count])
            ctx.record("context_pruner", "hook:read_followup", ctx.counter.count(text), 0, started)
        return None

    min_lines = env_int("TOKENDIET_READ_MIN_LINES", 200, 20, 100_000)
    data = path.read_bytes()
    total_lines = data.count(b"\n") + 1
    if total_lines < min_lines:
        return None
    try:
        fs, _ = SymbolIndex(ctx.db, ctx.counter).load(path, data)
    except (UnsupportedFile, GrammarUnavailable):
        return None
    if len(fs.symbols) < 2:
        return None

    outline = render_outline(fs, total_lines)
    kt = f"{fs.source_tokens / 1000:.1f}k" if fs.source_tokens >= 1000 else str(fs.source_tokens)
    header = (
        f"token-diet: {display_path(path)} is {total_lines} lines (~{kt} tokens), so here is its outline "
        "instead of the whole file. Read only the lines you need with offset/limit (or read_symbol). "
        "If you really need the whole file, Read it again without offset/limit and it will go through."
    )
    reason = "\n".join([header, *outline])
    if state_path is not None:
        outlined[key] = fs.sha256
        _save_state(state_path, state)
    ctx.record("context_pruner", "hook:read_outline", ctx.counter.count(reason), fs.source_tokens, started)
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


# -- Bash ----------------------------------------------------------------------------


def pre_bash(ctx: HookContext, event: dict[str, Any]) -> dict[str, Any] | None:
    from tokendiet.hooks.bash import WRAP_MARKER, already_allowed, find_bash, runner_argv, wrap_command

    tool_input = event.get("tool_input") or {}
    command = tool_input.get("command")
    if not isinstance(command, str) or WRAP_MARKER in command or tool_input.get("run_in_background"):
        return None
    if not env_flag("TOKENDIET_HOOK_WRAP"):
        return None
    cwd = Path(event.get("cwd") or os.getcwd())
    if runner_argv(command, cwd, ctx.settings.run_allow_extra) is None:
        return None
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    if not already_allowed(command, str(event.get("permission_mode") or "default"),
                           Path(project) if project else cwd):
        return None
    if find_bash() is None:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "permissionDecisionReason": "token-diet: output will be distilled (command already allowed)",
            "updatedInput": {**tool_input, "command": wrap_command(command)},
        }
    }


def post_bash(ctx: HookContext, event: dict[str, Any]) -> dict[str, Any] | None:
    from tokendiet.hooks.bash import WRAP_MARKER
    from tokendiet.log_distiller.core import distill
    from tokendiet.log_distiller.detect import detect

    started = time.perf_counter()
    command = str((event.get("tool_input") or {}).get("command") or "")
    resp = event.get("tool_response")
    if WRAP_MARKER in command or not isinstance(resp, dict):
        return None
    stdout, stderr = resp.get("stdout"), resp.get("stderr")
    if not isinstance(stdout, str) or not isinstance(stderr or "", str) or resp.get("isImage"):
        return None
    raw = stdout + (("\n" + stderr) if stderr else "")
    if raw.count("\n") + 1 < env_int("TOKENDIET_POST_MIN_LINES", 80, 10, 100_000):
        return None
    fmt, _ = detect(raw)
    if fmt == "generic_log":
        return None  # unrecognised output (git log, cat, ls…) is what Claude asked for; leave it
    d = distill(raw, format_hint=fmt, max_lines=60)
    raw_tokens = ctx.counter.count(raw)
    if ctx.counter.count(d.text) >= raw_tokens * 0.7:
        return None
    path = ctx.save_raw_output(raw)
    text = f"{d.text}\n[token-diet: full output ({d.raw_lines} lines) saved to {display_path(path)}]"
    ctx.record("log_distiller", "hook:bash_output", ctx.counter.count(text), raw_tokens, started)
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "updatedToolOutput": {**resp, "stdout": text, "stderr": ""},
        }
    }
