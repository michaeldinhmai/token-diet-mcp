"""distill(): clean -> detect -> extract -> fit to a line budget."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

from tokendiet.log_distiller import pipelines as P
from tokendiet.log_distiller.detect import FORMATS, detect
from tokendiet.log_distiller.passing import summarise_if_all_passed
from tokendiet.log_distiller.text import Section, clean_lines, find_exit_code

PIPELINES: dict[str, P.Pipeline] = {
    "python_traceback": P.python_traceback,
    "pytest": P.pytest,
    "playwright": P.playwright,
    "gradle_java": P.gradle_java,
    "node_ts": P.node_ts,
    "status_lines": P.status_lines,
    "generic_log": P.generic_log,
    # docker_ci is bound in _run_pipeline because it recurses into the failing step.
}

MIN_LINES, MAX_LINES = 10, 1000


@dataclass(slots=True)
class Distilled:
    text: str
    format: str
    exit_code: int | None
    raw_lines: int
    output_lines: int
    scores: dict[str, int] = field(default_factory=dict)


def _flatten(sections: list[Section], budget: int) -> list[str]:
    """Fit sections into `budget` lines. Allocation follows priority; output keeps log order."""
    sections = [s for s in sections if s]
    if not sections:
        return []
    alloc: dict[int, list[str]] = {}
    remaining = budget
    omitted = 0
    for idx in sorted(range(len(sections)), key=lambda k: sections[k].priority):
        sec = sections[idx]
        body = sec.lines
        # Trim leading/trailing blank lines inside a section.
        while body and not body[-1].strip():
            body = body[:-1]
        need = 1 + len(body)
        if need <= remaining - (1 if omitted else 0):
            alloc[idx] = [f"## {sec.title}", *body]
            remaining -= need
        elif remaining >= 4:
            take = remaining - 2
            alloc[idx] = [f"## {sec.title}", *body[:take - 1], f"… +{len(body) - (take - 1)} lines"]
            remaining -= len(alloc[idx])
        else:
            omitted += 1
    out = [line for idx in sorted(alloc) for line in alloc[idx]]
    if omitted:
        out.append(f"(… {omitted} more section{'s' if omitted > 1 else ''} omitted; raise max_lines to see them)")
    return out


def _run_pipeline(fmt: str, lines: list[str], opts: P.Options) -> list[Section]:
    if fmt == "docker_ci":
        return P.docker_ci(lines, opts, nested=partial(_nested, opts=opts))
    return PIPELINES[fmt](lines, opts)


def _nested(lines: list[str], budget: int, opts: P.Options) -> list[str]:
    """Distill a CI step's own output with whichever format it is (pytest, tsc, gradle…)."""
    fmt, _ = detect("\n".join(lines), exclude=("docker_ci",))
    sections = _run_pipeline(fmt, lines, opts) or P.generic_log(lines, opts)
    flat = _flatten(sections, budget)
    return [f"[{fmt}]"] + flat if flat else [ln for ln in lines if ln.strip()][-budget:]


def distill(text: str, format_hint: str = "auto", max_lines: int = 60, context: int = 3,
            exit_code: int | None = None) -> Distilled:
    """exit_code: the process exit status when the caller knows it (run_and_distill does)."""
    if not MIN_LINES <= max_lines <= MAX_LINES:
        raise ValueError(f"max_lines must be between {MIN_LINES} and {MAX_LINES}")
    if not 0 <= context <= 20:
        raise ValueError("context must be between 0 and 20")
    hint = (format_hint or "auto").strip().lower()
    if hint != "auto" and hint not in FORMATS:
        raise ValueError(f"unknown format_hint {format_hint!r}; use auto or one of {', '.join(FORMATS)}")

    lines = clean_lines(text)
    raw_count = len(lines)
    if not any(line.strip() for line in lines):
        return Distilled("[distill: empty input]", "generic_log", None, 0, 1)

    scores: dict[str, int] = {}
    fmt = hint
    if hint == "auto":
        fmt, scores = detect("\n".join(lines))
    found_exit = find_exit_code(lines)
    known_exit = exit_code if exit_code is not None else found_exit
    passed = summarise_if_all_passed(lines, known_exit)
    if passed is not None:
        body = passed[: max_lines - 1]
        head = f"[distill: {fmt} | all passed | {raw_count} → {len(body)} lines"
        head += f" | exit {known_exit}]" if known_exit is not None else "]"
        return Distilled("\n".join([head, *body]), fmt, known_exit, raw_count, len(body) + 1, scores)

    opts = P.Options(context=context)
    sections = _run_pipeline(fmt, lines, opts)
    used = fmt
    if not any(sections):
        sections, used = P.generic_log(lines, opts), "generic_log"

    exit_code = found_exit
    body = _flatten(sections, max_lines - 1)
    if not body and raw_count <= max_lines - 1:
        body = lines  # short and unremarkable: return as-is
    label = used if used == fmt else f"{fmt}→{used}"
    head = f"[distill: {label} | {raw_count} → {len(body)} lines"
    head += f" | exit {exit_code}]" if exit_code is not None else "]"
    out = "\n".join([head, *body])
    return Distilled(out, used, exit_code, raw_count, len(body) + 1, scores)
