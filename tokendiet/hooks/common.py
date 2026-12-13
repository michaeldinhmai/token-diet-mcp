"""Shared plumbing for hook handlers: settings, DB, accounting, raw-output files, error log."""

from __future__ import annotations

import os
import secrets
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from tokendiet.config import Settings
from tokendiet.db import Database, ToolCallRecord
from tokendiet.tokens import TokenCounter

ERROR_LOG_MAX_BYTES = 1024 * 1024
RUNS_KEEP = 40            # raw outputs kept in ~/.tokendiet/runs
SESSION_STATE_DAYS = 3    # per-session read state older than this is pruned


def env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int((os.environ.get(name) or "").strip() or default)
    except ValueError:
        return default
    return min(max(value, lo), hi)


@dataclass
class HookContext:
    settings: Settings
    _db: Database | None = None
    _counter: TokenCounter | None = None

    @classmethod
    def from_env(cls) -> "HookContext":
        settings = Settings.from_env()
        settings.ensure_home()
        return cls(settings)

    @property
    def db(self) -> Database:
        if self._db is None:
            self._db = Database(self.settings.db_path)
        return self._db

    @property
    def counter(self) -> TokenCounter:
        if self._counter is None:
            self._counter = TokenCounter(self.settings.tokenizer, cache_dir=self.settings.home / "tiktoken")
        return self._counter

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def record(self, module: str, tool: str, output_tokens: int, baseline_tokens: int | None,
               started: float, input_tokens: int = 0) -> None:
        """One tool_calls row, so `tokendiet stats` counts hook savings next to MCP tool savings."""
        self.db.log_tool_call(ToolCallRecord(
            module=module, tool=tool, input_tokens=input_tokens, output_tokens=output_tokens,
            baseline_tokens=baseline_tokens, duration_ms=(time.perf_counter() - started) * 1000,
            ok=True, tokenizer=self.counter.name,
        ))

    # -- files -----------------------------------------------------------------

    def save_raw_output(self, text: str) -> Path:
        """Keep the undistilled output so Claude can Read it when the digest isn't enough."""
        runs = self.settings.home / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        path = runs / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}.log"
        path.write_text(text, encoding="utf-8", errors="replace", newline="")  # keep the bytes as captured
        old = sorted(runs.glob("*.log"))[:-RUNS_KEEP]
        for p in old:
            try:
                p.unlink()
            except OSError:
                pass
        return path

    def session_dir(self) -> Path:
        d = self.settings.home / "hook-sessions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log_error(self, where: str) -> None:
        log_error(self.settings.home, where)


def log_error(home: Path, where: str) -> None:
    """Hooks must stay silent on failure; this is where failures go instead."""
    try:
        home.mkdir(parents=True, exist_ok=True)
        path = home / "hooks.log"
        if path.exists() and path.stat().st_size > ERROR_LOG_MAX_BYTES:
            path.replace(path.with_suffix(".log.1"))
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {where}\n{traceback.format_exc()}\n")
    except OSError:
        pass


def display_path(path: Path) -> str:
    """Forward slashes everywhere: valid in Git Bash, PowerShell and cmd alike."""
    return str(path).replace("\\", "/")
