"""MCP tools for context_pruner."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from tokendiet.context_pruner.diff import (
    DEFAULT_MAX_LINES_PER_FILE,
    DEFAULT_MAX_TOTAL_LINES,
    DiffError,
    smart_diff as run_smart_diff,
)
from tokendiet.context_pruner.languages import GrammarUnavailable
from tokendiet.context_pruner.skeleton import PrunerError, build_skeleton, find_symbols, render_symbol
from tokendiet.context_pruner.symbols import SymbolIndex, UnsupportedFile
from tokendiet.mcp_server import DietResult, TokenDietServer

MODULE = "context_pruner"


def _path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise ToolError("path must not be empty")
    return Path(os.path.expanduser(raw.strip())).resolve()


def register(server: TokenDietServer) -> None:
    index = SymbolIndex(server.runtime.db, server.runtime.counter)

    @server.tool(MODULE, read_only=True, idempotent=True)
    def repo_skeleton(
        root_dir: str,
        max_depth: int = 4,
        glob_filter: str = "",
        max_files: int = 150,
        include_docstrings: bool = True,
        include_private: bool = False,
    ) -> DietResult:
        """Directory tree with each source file's classes, functions and methods as one-line
        signatures (+ first docstring line), bodies omitted. Use this instead of opening files to
        learn a codebase's layout. Honors .gitignore in git repos.
        glob_filter: comma-separated patterns, e.g. "src/*.py,*.ts" (matched on path or file name).
        Parsed: Python, JavaScript, TypeScript/TSX, Java, Go, Rust; other files are listed by name."""
        try:
            res = build_skeleton(index, _path(root_dir), max_depth, glob_filter, max_files,
                                 include_docstrings, include_private)
        except PrunerError as exc:
            raise ToolError(str(exc)) from exc
        return DietResult(res.text, baseline_tokens=res.baseline_tokens)

    @server.tool(MODULE, read_only=True, idempotent=True)
    def read_symbol(file_path: str, symbol_name: str, include_imports: bool = True) -> DietResult:
        """Source of one class, function or method plus only the imports it uses, instead of the
        whole file. symbol_name: "func", "Class", or "Class.method" (Go: "Type.Method").
        If the name is ambiguous, lists the candidates."""
        path = _path(file_path)
        if not path.is_file():
            raise ToolError(f"no such file: {path}")
        try:
            fs, data = index.load(path)
        except (UnsupportedFile, GrammarUnavailable) as exc:
            raise ToolError(str(exc)) from exc
        except OSError as exc:
            raise ToolError(f"cannot read {path}: {exc.strerror}") from exc
        matches = find_symbols(fs, symbol_name)
        if not matches:
            names = ", ".join(s.qualname for s in fs.symbols[:40])
            raise ToolError(f"{symbol_name!r} not found in {path.name}. Symbols: {names or '(none)'}")
        if len(matches) > 1:
            listing = "\n".join(f"- {s.qualname} ({s.kind}, line {s.start_line})" for s in matches)
            return DietResult(f"{symbol_name!r} matches {len(matches)} symbols in {path.name}; "
                              f"ask again with the qualified name:\n{listing}",
                              baseline_tokens=fs.source_tokens)
        text = render_symbol(fs, data, matches[0], include_imports, file_path.strip())
        return DietResult(text, baseline_tokens=fs.source_tokens)

    @server.tool(MODULE, read_only=True, idempotent=True)
    def smart_diff(
        repo_path: str,
        base_ref: str = "HEAD",
        context_lines: int = 3,
        max_lines_per_file: int = DEFAULT_MAX_LINES_PER_FILE,
        staged_only: bool = False,
        max_total_lines: int = DEFAULT_MAX_TOTAL_LINES,
    ) -> DietResult:
        """git diff of the working tree (or index, with staged_only) against base_ref, with lockfiles,
        generated/vendored/minified files, binaries and whitespace-only changes listed by name
        instead of shown. Output is capped at max_total_lines (default 600); files past the cap are
        listed by name with +/- counts so you can diff them individually. Savings are measured
        against the plain `git diff` output."""
        try:
            res = run_smart_diff(_path(repo_path), base_ref, context_lines, max_lines_per_file, staged_only,
                                 max_total_lines)
        except DiffError as exc:
            raise ToolError(str(exc)) from exc
        return DietResult(res.text, baseline_text=res.raw_diff)
