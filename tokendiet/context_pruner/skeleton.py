"""repo_skeleton and read_symbol rendering."""

from __future__ import annotations

import fnmatch
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from tokendiet.context_pruner.languages import GrammarUnavailable, language_for
from tokendiet.context_pruner.symbols import FileSymbols, Symbol, SymbolIndex, UnsupportedFile, words_in

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", ".nox", "dist", "build", "target", "out", ".next", ".nuxt",
    ".svelte-kit", ".turbo", ".cache", ".gradle", ".idea", ".vscode", "coverage", ".coverage",
    "htmlcov", ".terraform", "vendor", "Pods", "DerivedData", ".eggs", "site-packages",
}
MAX_SYMBOLS_PER_FILE = 40


class PrunerError(ValueError):
    """Bad input; message is safe to show the model."""


@dataclass(slots=True)
class SkeletonResult:
    text: str
    files_parsed: int
    files_cached: int
    baseline_tokens: int


def _git_files(root: Path) -> list[str] | None:
    """Tracked + untracked-but-not-ignored files, honouring .gitignore. None if not a git repo."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True, timeout=30, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    files = [f for f in proc.stdout.decode("utf-8", errors="replace").split("\0") if f]
    return sorted({f for f in files if (root / f).is_file()})


def _walk_files(root: Path, max_depth: int) -> list[str]:
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        depth = 0 if str(rel_dir) == "." else len(rel_dir.parts)
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".") and depth < max_depth)
        for name in sorted(filenames):
            out.append((rel_dir / name).as_posix() if depth else name)
    return out


def _matches(rel: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    name = rel.rsplit("/", 1)[-1]
    for pat in patterns:
        pat = pat.removeprefix("./")
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat):
            return True
        if pat.startswith("**/") and fnmatch.fnmatch(rel, pat[3:]):
            return True
    return False


def _is_private(sym: Symbol) -> bool:
    return sym.name.startswith("_") and not (sym.name.startswith("__") and sym.name.endswith("__"))


def render_file_symbols(fs: FileSymbols, indent: str, include_docs: bool, include_private: bool) -> list[str]:
    lines: list[str] = []
    hidden_private: set[str] = set()
    shown = 0
    for sym in fs.symbols:
        if sym.parent and any(sym.parent == h or sym.parent.startswith(h + ".") for h in hidden_private):
            continue
        if not include_private and _is_private(sym):
            hidden_private.add(sym.qualname)
            continue
        if sym.name == "__init__" or shown < MAX_SYMBOLS_PER_FILE:
            doc = f"  # {sym.doc}" if include_docs and sym.doc else ""
            lines.append(f"{indent}{'  ' * sym.depth}{sym.signature}{doc}")
            shown += 1
    total = len(fs.symbols) - len(hidden_private)
    if total > shown:
        lines.append(f"{indent}… {total - shown} more symbols")
    return lines


def build_skeleton(
    index: SymbolIndex,
    root: Path,
    max_depth: int = 4,
    glob_filter: str = "",
    max_files: int = 150,
    include_docs: bool = True,
    include_private: bool = False,
) -> SkeletonResult:
    if not root.is_dir():
        raise PrunerError(f"not a directory: {root}")
    if not 1 <= max_depth <= 20:
        raise PrunerError("max_depth must be between 1 and 20")
    if not 1 <= max_files <= 2000:
        raise PrunerError("max_files must be between 1 and 2000")
    patterns = [p.strip() for p in glob_filter.split(",") if p.strip()]

    files = _git_files(root)
    if files is None:
        files = _walk_files(root, max_depth)
    files = [
        f for f in files
        if f.count("/") < max_depth  # max_depth counts directory levels below root
        and not any(part in IGNORED_DIRS for part in f.split("/")[:-1])
        and _matches(f, patterns)
    ]

    out: list[str] = [f"{root.name}/"]
    parsed = cached = baseline = 0
    shown_files = 0
    skipped_files = 0
    last_dirs: list[str] = []
    errors: set[str] = set()
    for rel in files:
        if shown_files >= max_files:
            skipped_files += 1
            continue
        parts = rel.split("/")
        dirs = parts[:-1]
        common = 0
        while common < min(len(dirs), len(last_dirs)) and dirs[common] == last_dirs[common]:
            common += 1
        for d in range(common, len(dirs)):
            out.append(f"{'  ' * (d + 1)}{dirs[d]}/")
        last_dirs = dirs
        indent = "  " * (len(dirs) + 1)
        path = root / rel
        if language_for(path) is None:
            out.append(f"{indent}{parts[-1]}")
            shown_files += 1
            continue
        try:
            fs, _ = index.load(path)
        except UnsupportedFile as exc:
            out.append(f"{indent}{parts[-1]}  ({exc})")
            shown_files += 1
            continue
        except GrammarUnavailable as exc:
            errors.add(str(exc))
            out.append(f"{indent}{parts[-1]}")
            shown_files += 1
            continue
        except OSError as exc:
            out.append(f"{indent}{parts[-1]}  (unreadable: {exc.strerror})")
            shown_files += 1
            continue
        parsed += 1
        cached += fs.cached
        baseline += fs.source_tokens
        out.append(f"{indent}{parts[-1]} ({fs.lines}L)")
        out.extend(render_file_symbols(fs, indent + "  ", include_docs, include_private))
        shown_files += 1
    if skipped_files:
        out.append(f"… {skipped_files} more files (raise max_files or narrow glob_filter)")
    for err in sorted(errors):
        out.append(f"note: {err}")
    if len(out) == 1:
        out.append("  (no files matched)")
    return SkeletonResult("\n".join(out), parsed, cached, baseline)


def find_symbols(fs: FileSymbols, query: str) -> list[Symbol]:
    q = query.strip()
    exact = [s for s in fs.symbols if s.qualname == q]
    if exact:
        return exact
    by_name = [s for s in fs.symbols if s.name == q]
    if by_name:
        return by_name
    # "Class.method" written with ':' or '::' or '#'
    alt = q.replace("::", ".").replace("#", ".").replace(":", ".")
    return [s for s in fs.symbols if s.qualname == alt or s.qualname.endswith("." + alt)]


def render_symbol(fs: FileSymbols, data: bytes, sym: Symbol, include_imports: bool, display_path: str) -> str:
    lines = data.decode("utf-8", errors="replace").splitlines()
    body = "\n".join(lines[sym.start_line - 1: sym.end_line])
    out = [f"# {display_path}:{sym.start_line}-{sym.end_line}  {sym.kind} {sym.qualname}  ({fs.language})"]
    if include_imports and fs.imports:
        used = words_in(body)
        kept = [imp.text for imp in fs.imports if "*" in imp.names or used.intersection(imp.names)]
        out.extend(kept)
        if kept:
            out.append("")
    # Show enclosing containers' header lines so a method keeps its class context.
    chain: list[Symbol] = []
    parent_q = sym.parent
    by_q = {s.qualname: s for s in fs.symbols}
    while parent_q and parent_q in by_q:
        chain.append(by_q[parent_q])
        parent_q = by_q[parent_q].parent
    for parent in reversed(chain):
        out.append(lines[parent.def_line - 1] if parent.def_line - 1 < len(lines) else parent.signature)
        out.append(_indent_of(lines, sym.start_line) + "...")
    out.append(body)
    return "\n".join(out)


def _indent_of(lines: list[str], line_no: int) -> str:
    line = lines[line_no - 1] if 0 < line_no <= len(lines) else ""
    return line[: len(line) - len(line.lstrip())]
