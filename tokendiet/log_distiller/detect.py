"""Score-based format detection: each signature adds weight × min(matches, cap)."""

from __future__ import annotations

import re

FORMATS = ("python_traceback", "pytest", "playwright", "gradle_java", "node_ts", "docker_ci", "status_lines",
           "generic_log")

_SIGNATURES: dict[str, list[tuple[re.Pattern[str], int, int]]] = {
    "pytest": [
        (re.compile(r"^=+ test session starts =+$", re.M), 20, 1),
        (re.compile(r"^=+ short test summary info =+$", re.M), 15, 1),
        (re.compile(r"^=+ (FAILURES|ERRORS) =+$", re.M), 10, 1),
        (re.compile(r"^(FAILED|ERROR|PASSED) \S+::", re.M), 3, 5),
        (re.compile(r"^collected \d+ items?", re.M), 10, 1),
        (re.compile(r"^=+ .*\d+ (passed|failed).* in [\d.]+s", re.M), 10, 1),
    ],
    "python_traceback": [
        (re.compile(r"^\s*Traceback \(most recent call last\):", re.M), 8, 3),
        (re.compile(r'^\s*File ".+", line \d+, in ', re.M), 1, 10),
    ],
    "playwright": [
        (re.compile(r"Running \d+ tests? using \d+ workers?"), 20, 1),
        (re.compile(r"\[(chromium|firefox|webkit|Mobile \w+)\] ›"), 6, 5),
        (re.compile(r"\.spec\.[cm]?[jt]sx?:\d+:\d+ ›"), 4, 5),
        (re.compile(r"npx playwright|@playwright/test"), 8, 1),
    ],
    "gradle_java": [
        (re.compile(r"^BUILD (FAILED|SUCCESSFUL)\b|\[INFO\] BUILD (FAILURE|SUCCESS)", re.M), 20, 1),
        (re.compile(r"^> Task :", re.M), 2, 10),
        (re.compile(r"^\* What went wrong:", re.M), 15, 1),
        (re.compile(r"^\[INFO\] -{3,}", re.M), 3, 3),
        (re.compile(r"^\s+at [\w$.]+\([\w$]+\.(java|kt):\d+\)", re.M), 2, 5),
        (re.compile(r"\.(java|kt):\[?\d+.*error", re.M), 6, 3),
    ],
    "node_ts": [
        (re.compile(r"error TS\d+:"), 8, 3),
        (re.compile(r"^npm (ERR!|error) ", re.M), 5, 4),
        (re.compile(r"^\s*Test Suites:|^\s*Test Files\s", re.M), 15, 1),
        (re.compile(r"^\s*● ", re.M), 3, 4),
        (re.compile(r"ELIFECYCLE|vitest|jest"), 5, 1),
        (re.compile(r"^\s+at .+\.[cm]?[jt]sx?:\d+:\d+\)?$", re.M), 2, 5),
        (re.compile(r"node_modules"), 1, 3),
        (re.compile(r"^✖ \d+ problems?", re.M), 10, 1),
    ],
    "status_lines": [
        (re.compile(r"^(?:ok|PASS(?:ED)?)\s+\S", re.M), 2, 20),
        (re.compile(r"^(?:FAIL(?:ED)?|not ok)\s+\S", re.M), 2, 5),
        (re.compile(r"^\s*\d+ of \d+ \S+ passed\b", re.M), 15, 1),
        (re.compile(r"^\d+ failed\s*$", re.M), 3, 2),
        (re.compile(r"^1\.\.\d+\s*$", re.M), 10, 1),
    ],
    "docker_ci": [
        (re.compile(r"^#\d+ \[", re.M), 3, 5),
        (re.compile(r"failed to solve"), 15, 1),
        (re.compile(r"^##\[(group|error|endgroup)\]", re.M), 6, 5),
        (re.compile(r"Process completed with exit code [1-9]"), 20, 1),
        (re.compile(r"^Step \d+/\d+ : ", re.M), 5, 3),
        (re.compile(r"section_start:\d+:"), 5, 3),
        (re.compile(r"ERROR: Job failed"), 20, 1),
    ],
}

MIN_SCORE = 8


def detect(text: str, exclude: tuple[str, ...] = ()) -> tuple[str, dict[str, int]]:
    """Return (best format, all scores). Falls back to generic_log below MIN_SCORE."""
    sample = text if len(text) <= 2_000_000 else text[:1_000_000] + "\n" + text[-1_000_000:]
    scores: dict[str, int] = {}
    for fmt, sigs in _SIGNATURES.items():
        if fmt in exclude:
            continue
        total = 0
        for pat, weight, cap in sigs:
            hits = 0
            for _ in pat.finditer(sample):
                hits += 1
                if hits >= cap:
                    break
            total += weight * hits
        scores[fmt] = total
    best = max(scores, key=lambda f: scores[f], default="generic_log")
    if scores.get(best, 0) < MIN_SCORE:
        best = "generic_log"
    return best, scores
