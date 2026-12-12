"""smart_diff: git diff minus lockfiles, generated/vendored artifacts, binaries and whitespace-only churn."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

GIT_TIMEOUT_S = 60

LOCKFILES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb", "bun.lock",
    "poetry.lock", "Pipfile.lock", "uv.lock", "pdm.lock", "Cargo.lock", "go.sum", "composer.lock",
    "Gemfile.lock", "mix.lock", "pubspec.lock", "Podfile.lock", "packages.lock.json", "gradle.lockfile",
    "flake.lock", "deno.lock", "conda-lock.yml",
}
GENERATED_GLOBS = [
    "*.min.js", "*.min.css", "*.map", "*.pb.go", "*_pb2.py", "*_pb2.pyi", "*_pb2_grpc.py", "*.pb.cc",
    "*.pb.h", "*.generated.*", "*.g.dart", "*.freezed.dart", "*.designer.cs", "*_generated.go",
    "*.snap", "*.lock",
    "dist/*", "build/*", "out/*", "target/*", ".next/*", "coverage/*",
    "vendor/*", "node_modules/*", "*/dist/*", "*/build/*", "*/vendor/*", "*/node_modules/*",
    "__snapshots__/*", "*/__snapshots__/*",
]
_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_SAFE_REF = re.compile(r"^[\w./@^~{}:+-]+$")


class DiffError(ValueError):
    pass


@dataclass(slots=True)
class FileDiff:
    old: str
    new: str
    lines: list[str] = field(default_factory=list)
    added: int = 0
    removed: int = 0
    binary: bool = False

    @property
    def path(self) -> str:
        return self.new if self.new != "/dev/null" else self.old


@dataclass(slots=True)
class SmartDiff:
    text: str
    raw_diff: str
    kept_files: int
    omitted: list[str]


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_PAGER": "cat", "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C", "GIT_EXTERNAL_DIFF": ""}
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "-c", "core.quotepath=off", "-c", "diff.noprefix=false", *args],
            capture_output=True, timeout=GIT_TIMEOUT_S, env=env,
        )
    except FileNotFoundError as exc:
        raise DiffError("git is not installed or not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise DiffError(f"git {args[0]} timed out after {GIT_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise DiffError(f"git {args[0]} failed: {msg[-1] if msg else proc.returncode}")
    return proc.stdout.decode("utf-8", errors="replace")


def _validate_ref(repo: Path, ref: str) -> str:
    ref = (ref or "HEAD").strip()
    if not ref or ref.startswith("-") or not _SAFE_REF.match(ref) or ".." in ref:
        raise DiffError(f"invalid base_ref {ref!r}: give a single branch, tag or commit (e.g. HEAD, main, HEAD~3)")
    try:
        _git(repo, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}")
    except DiffError as exc:
        raise DiffError(f"unknown base_ref {ref!r}") from exc
    return ref


def _parse(raw: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    for line in raw.splitlines():
        m = _HEADER.match(line)
        if m:
            cur = FileDiff(m.group(1), m.group(2))
            files.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith(("--- ", "+++ ")):
            target = line[4:]
            if target == "/dev/null":
                if line.startswith("---"):
                    cur.old = "/dev/null"
                else:
                    cur.new = "/dev/null"
            continue
        if line.startswith(("index ", "similarity index", "dissimilarity index")):
            continue
        if line.startswith("Binary files") or line == "GIT binary patch":
            cur.binary = True
        if line.startswith("+") and not line.startswith("+++"):
            cur.added += 1
        elif line.startswith("-") and not line.startswith("---"):
            cur.removed += 1
        cur.lines.append(line)
    return files


def _noise_reason(path: str, generated_attr: set[str]) -> str | None:
    name = path.rsplit("/", 1)[-1]
    if name in LOCKFILES:
        return "lockfile"
    if path in generated_attr:
        return "linguist-generated"
    for pat in GENERATED_GLOBS:
        if fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(name, pat):
            return "generated"
    return None


def _generated_attr(repo: Path, paths: list[str]) -> set[str]:
    """Paths marked linguist-generated in .gitattributes."""
    if not paths:
        return set()
    try:
        out = _git(repo, "check-attr", "linguist-generated", "--", *paths[:500])
    except DiffError:
        return set()
    found = set()
    for line in out.splitlines():
        path, _, rest = line.rpartition(": linguist-generated: ")
        if rest.strip() in ("set", "true"):
            found.add(path)
    return found


DEFAULT_MAX_LINES_PER_FILE = 120
DEFAULT_MAX_TOTAL_LINES = 600
MIN_PARTIAL_LINES = 20


def smart_diff(repo: Path, base_ref: str = "HEAD", context_lines: int = 3,
               max_lines_per_file: int = DEFAULT_MAX_LINES_PER_FILE, staged_only: bool = False,
               max_total_lines: int = DEFAULT_MAX_TOTAL_LINES) -> SmartDiff:
    if not repo.is_dir():
        raise DiffError(f"not a directory: {repo}")
    if not 0 <= context_lines <= 20:
        raise DiffError("context_lines must be between 0 and 20")
    if not 10 <= max_lines_per_file <= 5000:
        raise DiffError("max_lines_per_file must be between 10 and 5000")
    if not 50 <= max_total_lines <= 20000:
        raise DiffError("max_total_lines must be between 50 and 20000")
    top = Path(_git(repo, "rev-parse", "--show-toplevel").strip())
    ref = _validate_ref(top, base_ref)

    base_args = ["diff", "--no-color", "--no-ext-diff", "-M"]
    if staged_only:
        base_args.append("--cached")
    raw = _git(top, *base_args, ref, "--")
    clean = _git(top, *base_args, "-w", "--ignore-blank-lines", f"-U{context_lines}", ref, "--")

    raw_files = {f.path: f for f in _parse(raw)}
    clean_files = _parse(clean)
    generated = _generated_attr(top, list(raw_files))

    out: list[str] = []
    omitted: list[str] = []
    deferred: list[str] = []
    kept = 0
    budget = max_total_lines
    clean_paths = {f.path for f in clean_files}
    for path, f in raw_files.items():
        if path not in clean_paths and not f.binary:
            omitted.append(f"{path} (whitespace-only, +{f.added} -{f.removed})")
    for f in clean_files:
        reason = _noise_reason(f.path, generated)
        if f.binary:
            reason = "binary"
        if reason is None and f.old == f.new and not any(ln.startswith("@@") for ln in f.lines):
            reason = "mode-only"
        if reason:
            raw_f = raw_files.get(f.path, f)
            omitted.append(f"{f.path} ({reason}, +{raw_f.added} -{raw_f.removed})")
            continue
        status = "added" if f.old == "/dev/null" else "deleted" if f.new == "/dev/null" else (
            f"renamed from {f.old}" if f.old != f.new else "modified")
        label = f"{f.path} ({status}, +{f.added} -{f.removed})"
        body = [ln for ln in f.lines if not ln.startswith(("rename from", "rename to", "new file mode", "deleted file mode", "old mode", "new mode"))]
        cap = min(max_lines_per_file, budget - 2)  # header + possible "more" line
        if deferred or cap < min(len(body), MIN_PARTIAL_LINES):
            # Once one file is deferred, defer the rest too so the output order stays git's order.
            deferred.append(label)
            continue
        kept += 1
        out.append(f"### {label}")
        if len(body) > cap:
            out.extend(body[:cap])
            out.append(f"… {len(body) - cap} more diff lines in {f.path}")
            budget -= cap + 2
        else:
            out.extend(body)
            budget -= len(body) + 1

    untracked: list[str] = []
    if not staged_only:
        untracked = [u for u in _git(top, "ls-files", "--others", "--exclude-standard").splitlines() if u]

    head = f"smart_diff vs {ref}{' (staged)' if staged_only else ''}: {kept} file{'s' if kept != 1 else ''} shown"
    if deferred:
        head += f", {len(deferred)} not shown (output budget {max_total_lines} lines)"
    if omitted:
        head += f", {len(omitted)} omitted"
    lines = [head]
    if not out:
        lines.append("(no meaningful changes)")
    lines.extend(out)
    if deferred:
        lines.append("## not shown (output budget; diff these paths individually or raise max_total_lines)")
        lines.extend(f"- {d}" for d in deferred[:50])
        if len(deferred) > 50:
            lines.append(f"- … {len(deferred) - 50} more")
    if omitted:
        lines.append("## omitted")
        lines.extend(f"- {o}" for o in omitted[:50])
        if len(omitted) > 50:
            lines.append(f"- … {len(omitted) - 50} more")
    if untracked:
        lines.append(f"## untracked ({len(untracked)}, not in diff)")
        lines.extend(f"- {u}" for u in untracked[:30])
        if len(untracked) > 30:
            lines.append(f"- … {len(untracked) - 30} more")
    return SmartDiff("\n".join(lines), raw, kept, omitted)
