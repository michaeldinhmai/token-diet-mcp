"""Format-specific extractors. Each takes cleaned lines and returns Sections.

A pipeline returning no non-empty Section means "nothing recognisable here";
core.distill then falls back to generic_log.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from tokendiet.log_distiller.text import (
    Section,
    collapse_frames,
    collapse_repeats,
    dedupe_by_shape,
    shape,
    windows,
)


@dataclass(frozen=True, slots=True)
class Options:
    context: int = 3  # lines of surrounding context kept around generic error hits


Pipeline = Callable[[list[str], Options], list[Section]]


# ============================================================================
# python_traceback
# ============================================================================

TB_START = re.compile(r"^\s*Traceback \(most recent call last\):\s*$")
PY_FRAME = re.compile(r'^\s*File "([^"]+)", line \d+')
PY_CHAIN = re.compile(
    r"^\s*(During handling of the above exception, another exception occurred:"
    r"|The above exception was the direct cause of the following exception:)\s*$"
)
PY_CARET = re.compile(r"^\s*[\^~]+\s*$")
PY_REPEAT = re.compile(r"^\s*\[Previous line repeated \d+ more times?\]")
_PY_LIB_MARKERS = (
    "site-packages", "dist-packages", "/.venv/", "\\.venv\\", "/venv/", "\\venv\\",
    "/lib/python3", "\\lib\\python3", "/lib64/python3", "<frozen ", "\\Lib\\", "/usr/lib/python",
    "/_pytest/", "/pluggy/",
)


def _py_is_library(frame: str) -> bool:
    m = PY_FRAME.match(frame)
    path = m.group(1) if m else frame
    return any(marker in path for marker in _PY_LIB_MARKERS)


def extract_python_tracebacks(lines: list[str]) -> list[list[str]]:
    """Each traceback rendered compactly: frames collapsed, exception line(s) kept."""
    blocks: list[list[str]] = []
    i, n = 0, len(lines)
    while i < n:
        if not TB_START.match(lines[i]):
            i += 1
            continue
        header: list[str] = []
        # Was this chained to the previous traceback?
        j = i - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        if j >= 0 and PY_CHAIN.match(lines[j]):
            header.append(lines[j].strip())
        i += 1
        frames: list[str] = []
        while i < n:
            line = lines[i]
            if PY_FRAME.match(line):
                frame = line.rstrip()
                frame_indent = len(line) - len(line.lstrip())
                # Source lines are indented deeper than "File ..."; keep the first one,
                # drop multi-line call continuations and 3.11+ caret markers.
                has_code = False
                while (
                    i + 1 < n
                    and lines[i + 1].startswith(" " * (frame_indent + 1))
                    and not PY_FRAME.match(lines[i + 1])
                    and not PY_REPEAT.match(lines[i + 1])
                ):
                    i += 1
                    if not has_code and not PY_CARET.match(lines[i]) and lines[i].strip():
                        frame += "\n" + lines[i].rstrip()
                        has_code = True
                frames.append(frame)
                i += 1
                continue
            if PY_REPEAT.match(line):
                frames.append(line.rstrip())
                i += 1
                continue
            if PY_CARET.match(line) or (not line.strip() and not frames):
                i += 1
                continue
            break
        # Exception line(s): up to 4 non-empty lines that don't start a new block.
        exc: list[str] = []
        while i < n and len(exc) < 4 and lines[i].strip():
            if TB_START.match(lines[i]) or PY_CHAIN.match(lines[i]) or PY_FRAME.match(lines[i]):
                break
            exc.append(lines[i].strip())
            i += 1
        collapsed = collapse_frames(frames, _py_is_library, "library")
        block = header + ["Traceback (most recent call last):"]
        for f in collapsed:
            block.extend(f.split("\n"))
        block.extend(exc or ["<exception line missing>"])
        blocks.append(block)
    return blocks


def _dedupe_blocks(blocks: list[list[str]]) -> list[list[str]]:
    seen: dict[str, int] = {}
    order: list[list[str]] = []
    for block in blocks:
        key = "\n".join(shape(line) for line in block)
        if key in seen:
            seen[key] += 1
            continue
        seen[key] = 1
        order.append(block)
    out = []
    for block in order:
        count = seen["\n".join(shape(line) for line in block)]
        out.append(block + ([f"  [same traceback ×{count}]"] if count > 1 else []))
    return out


def python_traceback(lines: list[str], opts: Options) -> list[Section]:
    blocks = _dedupe_blocks(extract_python_tracebacks(lines))
    if not blocks:
        return []
    # The last traceback is usually the one that killed the process.
    last = Section("Traceback", blocks[-1], priority=10)
    earlier = Section(
        f"Earlier tracebacks ({len(blocks) - 1})",
        [line for b in blocks[:-1] for line in b + [""]],
        priority=40,
    )
    return [last, earlier]


# ============================================================================
# pytest
# ============================================================================

PT_RESULT = re.compile(
    r"^=+ .*\b(\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected)|no tests ran)\b.*=+$"
)
PT_SECTION = re.compile(r"^=+ (FAILURES|ERRORS|short test summary info|warnings summary) =+$")
PT_ANY_SECTION = re.compile(r"^=+ .+ =+$")
PT_BLOCK = re.compile(r"^_{3,} (.+?) _{3,}$")
PT_CAPTURED = re.compile(r"^-+ Captured (?:stdout|stderr|log) .*-+$")
PT_LOCATION = re.compile(r"^([\w./\\-]+\.py):(\d+):(?: in \S+| \w[\w.]*)?$")


def pytest(lines: list[str], opts: Options) -> list[Section]:
    summary: list[str] = []
    short: list[str] = []
    failures: dict[str, list[str]] = {}
    section = ""
    current: str | None = None
    capturing = False
    for line in lines:
        sm = PT_SECTION.match(line)
        if sm:
            section, current, capturing = sm.group(1), None, False
            continue
        if PT_RESULT.match(line):
            summary.append(line.strip("= ").strip())
            section = ""
            continue
        if PT_ANY_SECTION.match(line):
            section, current = "", None
            continue
        if section == "short test summary info":
            if line.startswith(("FAILED", "ERROR")):
                short.append(line)
            continue
        if section in ("FAILURES", "ERRORS"):
            bm = PT_BLOCK.match(line)
            if bm:
                current, capturing = bm.group(1), False
                failures[current] = []
                continue
            if current is None:
                continue
            if PT_CAPTURED.match(line):
                capturing = True  # captured output is noise for root-causing
                continue
            if not capturing:
                failures[current].append(line)

    rendered: list[tuple[str, list[str]]] = []
    for name, body in failures.items():
        rendered.append((name, _pytest_failure(body)))

    # Group failures whose essential lines are identical (parametrized floods).
    groups: dict[str, list[str]] = {}
    bodies: dict[str, list[str]] = {}
    for name, body in rendered:
        key = "\n".join(shape(b) for b in body if not PT_LOCATION.match(b))
        groups.setdefault(key, []).append(name)
        bodies.setdefault(key, body)
    fail_lines: list[str] = []
    for key, names in groups.items():
        head = names[0] if len(names) == 1 else f"{names[0]} (+{len(names) - 1} more with the same error: {', '.join(names[1:4])}{'…' if len(names) > 4 else ''})"
        fail_lines.append(f"__ {head} __")
        fail_lines.extend(bodies[key])

    sections = [
        Section("Result", summary[-1:] + short[:15] + ([f"… {len(short) - 15} more"] if len(short) > 15 else []), priority=5),
        Section("Failures", fail_lines, priority=10),
    ]
    if not any(sections):
        # pytest crashed before reporting (collection/import error): show tracebacks.
        return python_traceback(lines, opts)
    return sections


def _pytest_failure(body: list[str]) -> list[str]:
    e_lines = [i for i, line in enumerate(body) if line.startswith("E ")]
    locations = [line for line in body if PT_LOCATION.match(line)]
    out: list[str] = []
    if e_lines:
        first = e_lines[0]
        # The failing source line ("> assert x == y") precedes the first E line.
        for j in range(first - 1, max(-1, first - 8), -1):
            if body[j].startswith(">"):
                out.append(body[j].rstrip())
                break
        e_body = [body[i].rstrip() for i in e_lines]
        out.extend(e_body[:12])
        if len(e_body) > 12:
            out.append(f"E   … {len(e_body) - 12} more E lines")
    else:
        tbs = extract_python_tracebacks(body)
        out.extend(tbs[-1] if tbs else [line for line in body if line.strip()][-8:])
    if locations:
        user = [loc for loc in locations if not _py_is_library(loc)]
        if user and user[-1] != locations[-1]:
            out.append(user[-1])  # where the test code called into the library
        out.append(locations[-1])
    return out


# ============================================================================
# playwright
# ============================================================================

PW_TEST = re.compile(r"^\s*\d+\) (?:\[[^\]]+\] › )?\S+\.(?:spec|test)\.[cm]?[jt]sx?:\d+:\d+ › .+")
PW_RETRY = re.compile(r"^\s*Retry #\d+")
PW_ERROR = re.compile(r"^\s*(?:Error|TimeoutError|AssertionError|expect\(.+\)\..+):?")
PW_KEEP = re.compile(r"^\s*(Expected|Received|Locator|Timeout|Call log:|- (?:waiting|locator|navigating)|.*expect\()")
PW_CODE = re.compile(r"^\s*>\s*\d+\s*\|")
PW_AT = re.compile(r"^\s*at (?!.*node_modules).*\.(?:spec|test)\.[cm]?[jt]sx?:\d+:\d+")
PW_SUMMARY = re.compile(r"^\s*\d+ (failed|passed|flaky|skipped|did not run|interrupted)\b")
PW_ATTACH = re.compile(r"^\s*(attachment #\d+|─+$|Usage:|npx playwright show-trace|test-results/)")


def playwright(lines: list[str], opts: Options) -> list[Section]:
    tests: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    summary: list[str] = []
    for line in lines:
        if PW_TEST.match(line):
            current = []
            tests.append((line.strip().rstrip("─ ").strip(), current))
            continue
        if PW_SUMMARY.match(line):
            summary.append(line.strip())
            current = None
            continue
        if current is None or PW_ATTACH.match(line) or PW_RETRY.match(line):
            continue
        current.append(line)

    out: list[str] = []
    for title, body in tests:
        kept: list[str] = []
        call_log = 0
        in_error = False
        for line in body:
            stripped = line.strip()
            if not stripped:
                in_error = False
                continue
            if PW_ERROR.match(line):
                in_error = True
                kept.append(stripped)
            elif stripped.startswith("- ") and kept and kept[-1].startswith(("Call log", "- ")):
                call_log += 1
                if call_log <= 3:
                    kept.append("  " + stripped)
            elif PW_KEEP.match(line):
                kept.append(stripped)
            elif PW_CODE.match(line):
                kept.append(stripped)
            elif PW_AT.match(line):
                kept.append(stripped)
            elif in_error and len(kept) < 6:
                kept.append(stripped)
        kept = list(dict.fromkeys(kept))  # retries repeat the same error verbatim
        out.append(title)
        out.extend("  " + k for k in kept[:14])
    sections = [
        Section("Result", summary, priority=5),
        Section("Failed tests", out, priority=10),
    ]
    return sections if any(sections) else []


# ============================================================================
# gradle / maven / java
# ============================================================================

J_FRAME = re.compile(r"^\s+at [\w$.<>/\-]+\(.*\)\s*$")
J_MORE = re.compile(r"^\s+\.\.\. \d+ more\s*$")
J_EXC = re.compile(
    r"^\s*(?:Exception in thread \".*\" |Caused by: |Suppressed: )?"
    r"(?:[a-z][\w$]*\.)+[A-Z][\w$]*(?:Exception|Error|Throwable|Failure|Failed)\w*(?::.*)?$"
)
J_LIB = re.compile(
    r"at (?:java\.|javax\.|jdk\.|sun\.|com\.sun\.|kotlin\.|kotlinx\.coroutines\.|org\.junit\.|junit\.|"
    r"org\.gradle\.|worker\.org\.gradle\.|org\.apache\.maven\.|org\.springframework\.|org\.testng\.|"
    r"org\.hibernate\.|jakarta\.|org\.mockito\.|net\.bytebuddy\.|org\.codehaus\.|groovy\.|scala\.)"
)
J_COMPILE = re.compile(r"^(?:\[ERROR\] )?(.+\.(?:java|kt|kts|groovy|scala))(?::\[?(\d+)[,:\]]?(?:\d+\]?)?)?:? (?:error|ERROR): (.+)$")
K_COMPILE = re.compile(r"^e: (?:file://)?(.+\.kts?):(?:\s?\(?\d+[,:] ?\d+\)?:?) (.+)$")
G_WRONG = re.compile(r"^\* What went wrong:")
G_END = re.compile(r"^\* (Try|Exception is|Get more help|Where):")
G_TASK_FAIL = re.compile(r"^> Task \S+ FAILED")
G_TEST_FAIL = re.compile(r"^\S.* > .+ FAILED$")
J_SUMMARY = re.compile(
    r"^(BUILD (FAILED|SUCCESSFUL|FAILURE|SUCCESS)\b.*|\[(INFO|ERROR)\] BUILD (FAILURE|SUCCESS)|"
    r"\[(?:ERROR|WARNING|INFO)\] Tests run: \d+, Failures: \d+.*|Tests run: \d+, Failures: \d+.*|"
    r"\d+ tests completed, \d+ failed.*|FAILURE: Build failed.*)$"
)
M_ERROR = re.compile(r"^\[ERROR\] (.+)$")
M_ERROR_NOISE = re.compile(
    r"^\[ERROR\] (?:-> \[Help \d+\]|Re-run Maven|To see the full stack|For more information|"
    r"\[Help \d+\]|After correcting|  mvn <args>|$)"
)


def extract_java_stacks(lines: list[str], keep_user: int = 4) -> list[list[str]]:
    blocks: list[list[str]] = []
    i, n = 0, len(lines)
    while i < n:
        if J_EXC.match(lines[i]) and i + 1 < n and J_FRAME.match(lines[i + 1]):
            block: list[str] = []
            while i < n and (J_EXC.match(lines[i]) or J_FRAME.match(lines[i]) or J_MORE.match(lines[i])):
                if J_EXC.match(lines[i]):
                    block.append(lines[i].strip())
                    i += 1
                    frames: list[str] = []
                    while i < n and (J_FRAME.match(lines[i]) or J_MORE.match(lines[i])):
                        frames.append("    " + lines[i].strip())
                        i += 1
                    block.extend(
                        collapse_frames(frames, lambda f: bool(J_LIB.search(f)), "framework", keep_user)
                    )
                else:
                    i += 1
            blocks.append(block)
            continue
        i += 1
    return _dedupe_blocks(blocks)


def gradle_java(lines: list[str], opts: Options) -> list[Section]:
    summary, tasks, wrong, compile_errs, test_fails, maven = [], [], [], [], [], []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if G_WRONG.match(line):
            i += 1
            while i < n and not G_END.match(lines[i]) and len(wrong) < 20:
                if lines[i].strip():
                    wrong.append(lines[i].rstrip())
                i += 1
            continue
        if J_SUMMARY.match(line.strip()):
            summary.append(line.strip())
        elif G_TASK_FAIL.match(line):
            tasks.append(line.strip())
        elif J_COMPILE.match(line) or K_COMPILE.match(line):
            compile_errs.append(line.strip())
            # javac prints the source line, a caret, then symbol/location detail.
            for k in range(1, 5):
                nxt = lines[i + k] if i + k < n else ""
                if not nxt.strip() or J_COMPILE.match(nxt) or K_COMPILE.match(nxt) or nxt.startswith(("[", "e: ", "w: ", "Note: ")):
                    break
                if nxt.strip() == "^" or len(nxt) > 200 or re.match(r"^\d+ errors?$", nxt.strip()):
                    continue
                compile_errs.append("    " + nxt.strip())
        elif G_TEST_FAIL.match(line):
            test_fails.append(line.strip())
        elif (mm := M_ERROR.match(line)) and not M_ERROR_NOISE.match(line) and not J_COMPILE.match(line):
            maven.append(mm.group(0))
        i += 1

    stacks = extract_java_stacks(lines)
    sections = [
        Section("Result", collapse_repeats(summary[-3:] + tasks[:10]), priority=5),
        Section("What went wrong", wrong, priority=8),
        Section("Compile errors", compile_errs[:30], priority=9),
        Section("Failed tests", dedupe_by_shape(test_fails)[:20], priority=10),
        Section("Exceptions", [ln for b in stacks[:3] for ln in b + [""]], priority=12),
        Section("Maven errors", dedupe_by_shape(maven)[:15], priority=15),
    ]
    return sections if any(sections) else []


# ============================================================================
# node / typescript (tsc, npm, jest, vitest, eslint, node stacks)
# ============================================================================

TS_ERR = re.compile(
    r"^(?:(.+\.(?:[cm]?[jt]sx?|vue|svelte))(?::(\d+):(\d+) - |\((\d+),(\d+)\): ))?error (TS\d+): (.+)$"
)
TS_FOUND = re.compile(r"^Found \d+ errors?\b.*$")
NODE_FRAME = re.compile(r"^\s+at .+")
NODE_LIB = re.compile(r"node_modules|node:internal|\(internal/|\(node:|<anonymous>|\bprocessTicksAndRejections\b")
NODE_EXC = re.compile(
    r"^\s*(?:Uncaught |\[\w+\] )?(?:[A-Z]\w*Error|Error|AssertionError \[\w+\]|[A-Z]\w*Exception)(?: \[[\w_]+\])?:? .*$"
)
NPM_ERR = re.compile(r"^npm (?:ERR!|error) (.*)$")
NPM_NOISE = re.compile(r"A complete log of this run|^\s*$|This is probably not a problem with npm|Log files were not written|You can rerun the command")
JEST_HEAD = re.compile(r"^\s*● (.+)$")
JEST_SUMMARY = re.compile(r"^\s*(Tests|Test Suites|Test Files|Snapshots):\s+.+$|^\s*(Tests|Test Files)\s+\d+ .+$")
VITEST_FAIL = re.compile(r"^\s*(?:FAIL|×|✗|❯)\s+\S+\.(?:test|spec)\.[cm]?[jt]sx?.*$")
JEST_KEEP = re.compile(r"^\s*(expect\(|[-+] \s*\S|Expected|Received|- Expected|\+ Received|>\s*\d+\s*\||\w*Error:|\w*Exception:)")
ESLINT_FILE = re.compile(r"^(/|[A-Za-z]:\\|\./|\w).+\.(?:[cm]?[jt]sx?|vue|svelte)$")
ESLINT_ERR = re.compile(r"^\s+\d+:\d+\s+error\s+.+$")
ESLINT_SUM = re.compile(r"^✖ \d+ problems?.*$")
ELIFECYCLE = re.compile(r"ELIFECYCLE|Command failed with exit code|Lifecycle script .* failed")


def node_ts(lines: list[str], opts: Options) -> list[Section]:
    ts_errs, npm, summary, eslint = [], [], [], []
    jest: list[str] = []
    eslint_file = ""
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if TS_ERR.match(line.strip()):
            ts_errs.append(line.strip())
        elif TS_FOUND.match(line.strip()) or JEST_SUMMARY.match(line) or ESLINT_SUM.match(line.strip()):
            summary.append(line.strip())
        elif m := NPM_ERR.match(line):
            if not NPM_NOISE.search(m.group(1)):
                npm.append(line.strip())
        elif ELIFECYCLE.search(line):
            npm.append(line.strip())
        elif VITEST_FAIL.match(line):
            jest.append(line.strip())
        elif jm := JEST_HEAD.match(line):
            jest.append("● " + jm.group(1).strip())
            i += 1
            kept = 0
            while i < n and not JEST_HEAD.match(lines[i]) and not JEST_SUMMARY.match(lines[i]):
                cand = lines[i]
                if JEST_KEEP.match(cand) or (NODE_FRAME.match(cand) and not NODE_LIB.search(cand) and kept < 10):
                    jest.append("  " + cand.strip())
                    kept += 1
                    if NODE_FRAME.match(cand):
                        # first user frame is enough
                        while i + 1 < n and NODE_FRAME.match(lines[i + 1]):
                            i += 1
                i += 1
            continue
        elif ESLINT_FILE.match(line) and i + 1 < n and ESLINT_ERR.match(lines[i + 1]):
            eslint_file = line.strip()
        elif ESLINT_ERR.match(line):
            eslint.append(f"{eslint_file}:{line.strip()}")
        i += 1

    stacks = _node_stacks(lines)
    sections = [
        Section("Result", collapse_repeats(summary[-4:]), priority=5),
        Section("TypeScript errors", dedupe_by_shape(ts_errs)[:25], priority=8),
        Section("Test failures", jest[:60], priority=9),
        Section("ESLint errors", dedupe_by_shape(eslint)[:20], priority=11),
        # Jest/Vitest blocks already carry the thrown error; skip duplicate raw stacks.
        Section("Exceptions", [] if jest else [ln for b in stacks[:3] for ln in b + [""]], priority=12),
        Section("npm", dedupe_by_shape(npm)[:8], priority=14),
    ]
    return sections if any(sections) else []


def _node_stacks(lines: list[str]) -> list[list[str]]:
    blocks: list[list[str]] = []
    i, n = 0, len(lines)
    while i < n:
        if NODE_EXC.match(lines[i]) and i + 1 < n and NODE_FRAME.match(lines[i + 1]) and not JEST_HEAD.match(lines[i]):
            head = lines[i].strip()
            i += 1
            frames = []
            while i < n and NODE_FRAME.match(lines[i]):
                frames.append("    " + lines[i].strip())
                i += 1
            blocks.append([head] + collapse_frames(frames, lambda f: bool(NODE_LIB.search(f)), "node_modules/internal", 4))
            continue
        i += 1
    return _dedupe_blocks(blocks)


# ============================================================================
# docker / CI (BuildKit, classic docker build, GitHub Actions, GitLab)
# ============================================================================

BK_STEP = re.compile(r"^#(\d+) \[([^\]]+)\] (.+)$")
BK_LINE = re.compile(r"^#(\d+) (?:\d+\.\d+ )?(.*)$")
BK_ERROR = re.compile(r"^#(\d+) ERROR:? (.+)$")
DK_FAIL = re.compile(r"^(?:ERROR: failed to solve|failed to solve|ERROR: failed to build|The command '.+' returned a non-zero code).*$")
DK_FILE = re.compile(r"^\s*(?:>>>\s*)?\d+\s*\|.*$|^Dockerfile:\d+$|^-{8,}$")
DK_STEP_CLASSIC = re.compile(r"^Step \d+/\d+ : .+$")
GHA_GROUP = re.compile(r"^##\[group\](.*)$")
GHA_ERROR = re.compile(r"^##\[error\](.*)$")
GHA_END = re.compile(r"^##\[endgroup\]")
GL_SECTION = re.compile(r"section_start:\d+:([\w\-.]+)")
CI_FAIL = re.compile(r"(Process completed with exit code [1-9]\d*|ERROR: Job failed.*|exited with code [1-9]\d*)")


def docker_ci(lines: list[str], opts: Options, nested: Callable[[list[str], int], list[str]] | None = None) -> list[Section]:
    sections: list[Section] = []

    # --- BuildKit: find the step that errored and show its last output lines.
    errored = [m.group(1) for line in lines if (m := BK_ERROR.match(line))]
    if errored:
        step_id = errored[-1]
        name = next((f"[{m.group(2)}] {m.group(3)}" for line in lines if (m := BK_STEP.match(line)) and m.group(1) == step_id), f"#{step_id}")
        body = [m.group(2) for line in lines if (m := BK_LINE.match(line)) and m.group(1) == step_id]
        body = collapse_repeats(b for b in body if not b.startswith(("[", "DONE", "CACHED")))
        first_err = next((k for k, b in enumerate(body) if is_error_line(b)), None)
        if first_err is not None:
            body = body[max(0, first_err - 3):]
        sections.append(Section(f"Failed build step {name}", body[-15:], priority=8))
    fail = [line.strip() for line in lines if DK_FAIL.match(line.strip())]
    dockerfile = [line for line in lines if DK_FILE.match(line)]
    if fail:
        sections.append(Section("Docker error", dedupe_by_shape(fail)[-3:] + dockerfile[-8:], priority=5))
    classic = [i for i, line in enumerate(lines) if DK_STEP_CLASSIC.match(line)]
    if classic and any("returned a non-zero code" in line for line in lines):
        last = classic[-1]
        sections.append(Section(f"Failed build step: {lines[last]}", collapse_repeats(lines[last + 1:])[-15:], priority=8))

    # --- GitHub Actions / GitLab: locate the failing step, distill its output by format.
    gha_errors = [m.group(1).strip() for line in lines if (m := GHA_ERROR.match(line))]
    fail_idx = next((i for i in range(len(lines) - 1, -1, -1) if CI_FAIL.search(lines[i]) or GHA_ERROR.match(lines[i])), None)
    if fail_idx is not None:
        start, step = 0, ""
        for i in range(fail_idx, -1, -1):
            g = GHA_GROUP.match(lines[i]) or GL_SECTION.search(lines[i])
            if g:
                start, step = i, g.group(1).strip()
                # GHA: the group header is the step's command; output follows the endgroup.
                break
        step_lines = [ln for ln in lines[start + 1 : fail_idx] if not GHA_END.match(ln) and not GHA_GROUP.match(ln)]
        detail = nested(step_lines, 30) if nested else step_lines[-20:]
        sections.append(Section(f"Failing CI step: {step or '(unnamed)'}", detail, priority=9))
    if gha_errors or fail_idx is not None:
        tail = gha_errors[-5:] or [lines[fail_idx].strip()]
        sections.append(Section("CI result", dedupe_by_shape(tail), priority=4))
    return sections if any(sections) else []


# ============================================================================
# generic_log
# ============================================================================

ERR_STRONG = re.compile(
    r"\b(ERROR|FATAL|CRITICAL|SEVERE|PANIC|EMERG|ALERT)\b"
    r"|\b(?:error|fatal|panic|exception|traceback|segmentation fault|core dumped|killed|out of memory|oom)\b"
    r"|\bfail(?:ed|ure|ing)?\b|\bcannot\b|\bcould not\b|\bunable to\b|\bpermission denied\b"
    r"|\bconnection refused\b|\btimed? ?out\b|\bnot found\b|\bundefined reference\b"
    r'|"(?:level|severity|lvl)"\s*:\s*"(?:error|fatal|critical|crit|panic)"'
    r"|\bHTTP/\d(?:\.\d)? [45]\d\d\b|\bstatus(?:[ _]?code)?[=: ]+[45]\d\d\b|\" [45]\d\d \d+",
    re.IGNORECASE,
)
ERR_FALSE = re.compile(
    r"\b(?:0|no) (?:errors?|failures?|failed)\b|errors?[=:] ?0\b|failures?[=:] ?0\b|\bwithout errors?\b"
    r"|\berror[_-]?(?:handler|handling|page|log|count|rate)\b|\bif err != nil\b|\b--fail-fast\b"
    r"|\bonerror\b",
    re.IGNORECASE,
)
HTTP_LINE = re.compile(r"^(?:[<>*] )?(?:(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) \S+ HTTP/\d|HTTP/\d(?:\.\d)? \d{3})")
HTTP_HEADER = re.compile(r"^(?:[<>] )?[A-Za-z][\w-]*: .*$")


def is_error_line(line: str) -> bool:
    return bool(ERR_STRONG.search(line)) and not ERR_FALSE.search(line)


def generic_log(lines: list[str], opts: Options) -> list[Section]:
    # HTTP dumps: keep request/status lines, drop header blocks.
    if sum(1 for line in lines[:400] if HTTP_LINE.match(line)) >= 2:
        lines = [line for line in lines if not HTTP_HEADER.match(line) or HTTP_LINE.match(line)]

    hits = [i for i, line in enumerate(lines) if is_error_line(line)]
    sections: list[Section] = []
    if hits:
        # Collapse floods of the same message before picking windows.
        seen: dict[str, int] = {}
        keep_hits: list[int] = []
        for i in hits:
            key = shape(lines[i])
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= 2:
                keep_hits.append(i)
        spans = windows(lines, keep_hits, before=opts.context, after=opts.context)
        # First error (often the root cause) and last (often the fatal one) first, then the rest.
        order = [spans[0], spans[-1]] + spans[1:-1] if len(spans) > 2 else spans
        body_spans = []
        for idx, span in enumerate(order):
            body_spans.append((span, 10 if idx < 2 else 20 + idx))
        for (start, end), prio in sorted(body_spans, key=lambda s: s[0][0]):
            chunk = collapse_repeats(lines[start:end])
            annotated = []
            for line in chunk:
                count = seen.get(shape(line), 0)
                annotated.append(f"{line}  [×{count} in log]" if count > 2 and is_error_line(line) else line)
            sections.append(Section(f"lines {start + 1}-{end}", annotated, priority=prio))
    tail = [line for line in lines[-8:] if line.strip()][-5:]
    if tail and (not hits or hits[-1] < len(lines) - 8):
        sections.append(Section("Last lines", tail, priority=6))
    return sections
