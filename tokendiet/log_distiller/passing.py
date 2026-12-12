"""Recognise a run where everything passed and summarise it instead of distilling it.

A green test run has no root cause to extract, but its log can still be long (one
"ok" line per test) and it often carries expected-error chatter from tests that
check failure paths. Neither belongs in the model's context: the useful content is
the result line, the count of passing checks, and any other output kept short.

Detection is conservative. Any failure marker anywhere in the log, or a known
non-zero exit code, means "not all passed" and the normal pipelines run.
"""

from __future__ import annotations

import re

PASS_LINE = re.compile(
    r"""^\s*(?:
        ok\b | OK\b(?!:) | PASS(?:ED)?\b | [✓✔√]
      | \[\s*(?:ok|OK|PASS(?:ED)?)\s*\]
    )
    | (?:\.\.\.|:)\s*(?:ok|OK|passed|PASSED)\s*$
    | \sPASSED(?:\s*\[\s*\d+%\])?\s*$
    """,
    re.X,
)
FAIL_MARKER = re.compile(
    r"""^\s*(?:FAIL(?:ED|URE|URES)?\b | ERROR\b | not\ ok\b | [✗✕✘×]\s)
      | Traceback\ \(most\ recent\ call\ last\)
      | \b[1-9]\d*\s+(?:failed|failures?|errors?|failing)\b
      | \bfailures?=[1-9] | \berrors?=[1-9]
      | ;\s*failed: | BUILD\ FAILED | Tests?\ run:.*Failures:\ [1-9]
      | \bAssertionError\b | ^\s*E\s{2,}
    """,
    re.X,
)
SUCCESS_SUMMARY = re.compile(
    r"""\ball\b.*\bpass(?:ed|ing)?\b
      | \b(\d+)\s+(?:tests?\s+|checks?\s+|files?\s+)?passed\b
      | \b(?:0|no)\s+(?:failed|failures|errors)\b
      | ^\s*OK\b(?:\s*\(.*\))?\s*$
      | \bBUILD\ SUCCESS(?:FUL)?\b
      | ^\s*Ran\ \d+\ tests?\ in\b
      | \b(\d+)\s+of\s+\1\s+\w+\s+passed\b
    """,
    re.X | re.I,
)
MIN_PASS_LINES = 3
MAX_SUMMARY_LINES = 4
MAX_OTHER_LINES = 8


def summarise_if_all_passed(lines: list[str], exit_code: int | None) -> list[str] | None:
    """Return a compact body for an all-passing log, or None if the log isn't one."""
    if exit_code not in (None, 0):
        return None
    if any(FAIL_MARKER.search(line) for line in lines):
        return None
    pass_idx = [i for i, line in enumerate(lines) if PASS_LINE.search(line)]
    if len(pass_idx) < MIN_PASS_LINES:
        return None
    pass_set = set(pass_idx)
    summary_idx = [i for i, line in enumerate(lines) if i not in pass_set and SUCCESS_SUMMARY.search(line)]
    if not summary_idx and exit_code != 0:
        return None  # no exit code and nothing in the log says it passed

    summary = [lines[i].strip() for i in summary_idx[-MAX_SUMMARY_LINES:]]
    other_idx = [i for i, line in enumerate(lines)
                 if line.strip() and i not in pass_set and i not in set(summary_idx)]
    body = ["## Result: all passed", *(summary or ["exit 0"])]
    body.append(f"({len(pass_idx)} passing line{'s' if len(pass_idx) != 1 else ''} collapsed)")
    if other_idx:
        body.append(f"## Other output ({len(other_idx)} line{'s' if len(other_idx) != 1 else ''})")
        body.extend(lines[i] for i in other_idx[:MAX_OTHER_LINES])
        if len(other_idx) > MAX_OTHER_LINES:
            body.append(f"… +{len(other_idx) - MAX_OTHER_LINES} lines")
    return body
