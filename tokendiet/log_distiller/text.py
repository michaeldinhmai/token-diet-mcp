"""Format-independent cleanup and selection helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

MAX_LINE_CHARS = 300

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
# GitHub Actions / ISO timestamps, "[12:34:56]" and "12:34:56.789 " prefixes.
_TS_PREFIX = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\s+"
    r"|\[\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\]\s+)"
)
_SHAPE = re.compile(r"0x[0-9a-fA-F]+|\d+(?:\.\d+)?|[0-9a-f]{8,}")

EXIT_CODE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"Process completed with exit code (\d+)",
        r"exit(?:ed)? with (?:exit )?(?:code|status) (-?\d+)",
        r"\bexit code[:=]? ?(-?\d+)",
        r"returned (?:a )?non-zero (?:exit status|code):? ?(-?\d+)",
        r"ELIFECYCLE.*?(?:Exit status|exit code) (\d+)",
        r"Job failed: exit code (\d+)",
        r"\bexit status (\d+)",
    )
]


def clean_lines(text: str) -> list[str]:
    """Strip ANSI, carriage-return progress redraws, timestamp prefixes, trailing space;
    truncate very long lines (minified JS, base64 blobs)."""
    text = text.replace("\r\n", "\n")
    out: list[str] = []
    for raw in text.split("\n"):
        if "\r" in raw:
            # Progress bars redraw with \r; only the final state matters.
            parts = [p for p in raw.split("\r") if p.strip()]
            raw = parts[-1] if parts else ""
        line = _ANSI.sub("", raw)
        line = _TS_PREFIX.sub("", line).rstrip()
        if len(line) > MAX_LINE_CHARS:
            line = line[: MAX_LINE_CHARS - 12] + f" …(+{len(line) - MAX_LINE_CHARS + 12}ch)"
        out.append(line)
    while out and not out[-1]:
        out.pop()
    return out


def shape(line: str) -> str:
    """Line with numbers/hex/hashes blanked, for spotting repeated messages."""
    return _SHAPE.sub("#", line.strip())


def collapse_repeats(lines: Iterable[str]) -> list[str]:
    """Merge runs of identical lines, and runs of blank lines."""
    out: list[str] = []
    prev, count = None, 0

    def flush() -> None:
        if prev is None:
            return
        out.append(prev if count == 1 else f"{prev}  [×{count}]")

    for line in lines:
        if line == prev or (not line.strip() and prev is not None and not prev.strip()):
            count += 1
            continue
        flush()
        prev, count = line, 1
    flush()
    return out


def dedupe_by_shape(lines: Iterable[str]) -> list[str]:
    """Keep the first of each message shape, annotated with how often it occurred."""
    order: list[str] = []
    first: dict[str, str] = {}
    counts: dict[str, int] = {}
    for line in lines:
        key = shape(line)
        if key not in first:
            first[key] = line
            order.append(key)
            counts[key] = 0
        counts[key] += 1
    return [first[k] if counts[k] == 1 else f"{first[k]}  [×{counts[k]} similar]" for k in order]


def find_exit_code(lines: list[str]) -> int | None:
    """Last exit code mentioned in the log (the final failure usually wins)."""
    for line in reversed(lines):
        for pat in EXIT_CODE_PATTERNS:
            m = pat.search(line)
            if m:
                try:
                    return int(m.group(1))
                except ValueError:
                    continue
    return None


def collapse_frames(
    frames: list[str],
    is_library: Callable[[str], bool],
    label: str,
    keep_user: int = 6,
) -> list[str]:
    """Replace runs of library/framework frames with one marker line, collapse
    recursion (identical consecutive frames), and cap the number of user frames
    (keeping the innermost, which is where the failure happened)."""
    out: list[str] = []
    lib_run = 0
    for frame in frames:
        if is_library(frame):
            lib_run += 1
            continue
        if lib_run:
            out.append(f"    … {lib_run} {label} frame{'s' if lib_run > 1 else ''}")
            lib_run = 0
        out.append(frame)
    if lib_run:
        out.append(f"    … {lib_run} {label} frame{'s' if lib_run > 1 else ''}")
    out = collapse_repeats(out)
    user_idx = [i for i, f in enumerate(out) if not f.lstrip().startswith("…")]
    if len(user_idx) > keep_user:
        drop = set(user_idx[: len(user_idx) - keep_user])
        dropped = len(drop)
        out = [f for i, f in enumerate(out) if i not in drop]
        out.insert(0, f"    … {dropped} outer frame{'s' if dropped > 1 else ''}")
    return out


def windows(lines: list[str], hits: list[int], before: int, after: int) -> list[tuple[int, int]]:
    """Merge [hit-before, hit+after] ranges into sorted, non-overlapping (start, end) pairs."""
    spans: list[tuple[int, int]] = []
    for i in sorted(set(hits)):
        start, end = max(0, i - before), min(len(lines), i + after + 1)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return spans


@dataclass
class Section:
    title: str
    lines: list[str] = field(default_factory=list)
    priority: int = 50  # lower survives the line budget first

    def __bool__(self) -> bool:
        return any(line.strip() for line in self.lines)
