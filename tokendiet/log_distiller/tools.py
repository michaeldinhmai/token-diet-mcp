"""MCP tools for log_distiller."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from tokendiet.log_distiller.core import distill
from tokendiet.log_distiller.runner import CommandDenied, check_command, find_venv, run
from tokendiet.mcp_server import DietResult, TokenDietServer

MODULE = "log_distiller"
MAX_FILE_BYTES = 64 * 1024 * 1024


def _looks_like_path(value: str) -> bool:
    return "\n" not in value and len(value) < 4096 and bool(value.strip())


def read_log_file(path: Path) -> str:
    """Read a log, keeping the tail if it's huge (failures are at the end)."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > MAX_FILE_BYTES:
            fh.seek(size - MAX_FILE_BYTES)
            data = fh.read()
            prefix = f"[token-diet: first {size - MAX_FILE_BYTES} bytes of {path.name} skipped]\n"
            return prefix + data.decode("utf-8", errors="replace")
        return fh.read().decode("utf-8", errors="replace")


def register(server: TokenDietServer) -> None:
    rt = server.runtime

    @server.tool(MODULE, read_only=True, idempotent=True)
    def distill_log(
        raw_text_or_file_path: str,
        format_hint: str = "auto",
        max_lines: int = 60,
        context_lines: int = 3,
    ) -> DietResult:
        """Reduce a build/test/CI log to its root cause: failing tests, assertion lines, compiler
        errors, exception + user frames (library frames collapsed), exit code, summary.
        Pass a FILE PATH whenever you can: pasting the log as text costs the very tokens this saves.
        format_hint: auto | python_traceback | pytest | playwright | gradle_java | node_ts | docker_ci | status_lines | generic_log."""
        source = raw_text_or_file_path
        from_file = False
        if _looks_like_path(source):
            path = Path(os.path.expanduser(source.strip()))
            if path.is_file():
                try:
                    source = read_log_file(path)
                except OSError as exc:
                    raise ToolError(f"cannot read {path}: {exc}") from exc
                from_file = True
            elif path.suffix in (".log", ".txt", ".out") or source.strip().startswith(("/", "~", "./")):
                raise ToolError(f"no such file: {path}")
        try:
            result = distill(source, format_hint, max_lines, context_lines)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        # Inline text was already paid for when the model wrote it, so only files claim a baseline.
        return DietResult(result.text, baseline_text=source if from_file else None)

    @server.tool(MODULE, read_only=False, destructive=True)
    def run_and_distill(
        command: str,
        cwd: str,
        format_hint: str = "auto",
        max_lines: int = 60,
        timeout_s: int = 0,
    ) -> DietResult:
        """Run ONE build/test/lint command (no shell: no pipes, &&, or redirection) in cwd and return
        the distilled output plus exit code. Only allowlisted tools run: pytest, python -m pytest,
        npm/pnpm/yarn test|run, npx tsc|jest|vitest|eslint|playwright test, gradle(w), mvn(w),
        go test|build|vet, cargo test|build|check|clippy, make, docker build, and others.
        timeout_s: 0 uses the server default (300s)."""
        workdir = Path(os.path.expanduser(cwd or "")).resolve()
        if not cwd or not workdir.is_dir():
            raise ToolError(f"cwd must be an existing directory (got {cwd!r})")
        timeout = timeout_s or rt.settings.run_timeout_s
        if not 1 <= timeout <= 3600:
            raise ToolError("timeout_s must be between 1 and 3600")

        try:
            argv = check_command(command, workdir, rt.settings.run_allow_extra)
        except CommandDenied as exc:
            _audit(rt, command, workdir, allowed=False, deny_reason=str(exc))
            raise ToolError(str(exc)) from exc

        try:
            res = run(argv, workdir, timeout)
        except CommandDenied as exc:
            _audit(rt, command, workdir, allowed=False, deny_reason=str(exc))
            raise ToolError(str(exc)) from exc
        try:
            dist = distill(res.output, format_hint, max_lines, exit_code=res.exit_code)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        raw_tokens = rt.counter.count(res.output)
        status = "timed out" if res.timed_out else f"exit {res.exit_code}"
        header = f"$ {shlex.join([Path(argv[0]).name, *argv[1:]])}  ({status}, {res.duration_ms / 1000:.1f}s)"
        venv = find_venv(workdir)
        if venv is not None and Path(argv[0]).is_relative_to(venv):
            header += f"  [venv: {os.path.relpath(venv, workdir)}]"
        text = header + "\n" + dist.text
        _audit(
            rt, command, workdir, allowed=True, exit_code=res.exit_code, duration_ms=res.duration_ms,
            fmt=dist.format, raw_tokens=raw_tokens, distilled_tokens=rt.counter.count(text),
        )
        return DietResult(text, baseline_tokens=raw_tokens)


def _audit(rt, command: str, cwd: Path, *, allowed: bool, deny_reason: str | None = None,
           exit_code: int | None = None, duration_ms: float | None = None, fmt: str | None = None,
           raw_tokens: int | None = None, distilled_tokens: int | None = None) -> None:
    try:
        rt.db.execute(
            """INSERT INTO command_runs (command, cwd, allowed, deny_reason, exit_code, duration_ms,
                                         format_detected, raw_tokens, distilled_tokens)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (command, str(cwd), int(allowed), deny_reason, exit_code, duration_ms, fmt, raw_tokens, distilled_tokens),
        )
    except Exception:  # audit is best-effort, like tool_calls logging
        import logging

        logging.getLogger("tokendiet.log_distiller").warning("could not write command_runs row", exc_info=True)
