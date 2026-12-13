"""Guarded command runner behind run_and_distill.

Guardrails, in order:
1. No shell. The command is split with shlex and exec'd directly, so pipes,
   redirection, `&&`, `$(...)` and globbing don't exist. Those tokens are
   rejected with an explanation instead of being passed through as arguments.
2. Allowlist. The executable must be a known build/test/lint tool, and for
   general-purpose tools (python, npm, go, docker…) the subcommand must be a
   build/test/check one. TOKENDIET_RUN_ALLOW adds executables (any arguments).
   python/python3/py may also run a .py script that resolves to a file inside
   cwd (`python tests/run_all.py`), but never `-c` or a script outside cwd.
3. Path-qualified executables (./gradlew, node_modules/.bin/jest) must live
   inside cwd.
   A bare executable is looked up in the project's virtualenv first (.venv, venv
   or env with a pyvenv.cfg, in cwd or a parent up to the git root), so
   `python`, `pytest` or `ruff` mean the project's, not whatever the MCP
   server's PATH finds. python/python3/py all map to the venv's python.
4. Timeout with whole-process-group kill; output captured to a temp file and
   capped so a runaway log can't exhaust memory.
5. Every attempt, allowed or denied, is written to command_runs.
6. The MCP tool is annotated destructive, so clients ask the user before each call.

This stops an agent from casually running `rm`, `curl`, `git push` and friends
through this tool. It is not a sandbox: `npm run x` or `make` execute whatever
the project defines.
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

MAX_CAPTURE_BYTES = 16 * 1024 * 1024
HEAD_BYTES = 1 * 1024 * 1024
SHELL_TOKENS = {"|", "||", "&", "&&", ";", ">", ">>", "<", "<<", "2>", "2>&1", "&>", "1>"}

# executable -> allowed leading positional args (None = any arguments)
DEFAULT_ALLOW: dict[str, list[str] | None] = {
    # python
    "pytest": None, "py.test": None, "tox": None, "nox": None, "mypy": None, "pyright": None,
    "pylint": None, "flake8": None, "ruff": ["check"],
    "python": ["-m pytest", "-m unittest", "-m mypy", "-m compileall", "-m pyright", "-m pylint",
               "-m flake8", "-m tox", "-m nox", "-m ruff check"],
    "python3": None,  # filled from "python" below
    "py": None,
    "uv": ["run pytest", "run mypy", "run ruff check", "run pyright", "run tox"],
    # js/ts
    "npm": ["test", "t", "run", "run-script"],
    "pnpm": ["test", "run", "tsc", "jest", "vitest", "eslint", "playwright test"],
    "yarn": ["test", "run", "tsc", "jest", "vitest", "eslint", "playwright test"],
    "bun": ["test", "run"],
    "npx": ["tsc", "jest", "vitest", "eslint", "playwright test", "prettier --check"],
    "tsc": None, "jest": None, "vitest": None, "eslint": None, "playwright": ["test"],
    "deno": ["test", "check", "lint"],
    # jvm
    "gradle": None, "gradlew": None, "mvn": None, "mvnw": None,
    # others
    "go": ["test", "build", "vet"],
    "cargo": ["test", "build", "check", "clippy", "nextest"],
    "dotnet": ["test", "build"],
    "swift": ["build", "test"],
    "make": None, "ctest": None,
    "cmake": ["--build"],
    "bazel": ["test", "build"],
    "docker": ["build", "buildx build", "compose build"],
}
DEFAULT_ALLOW["python3"] = DEFAULT_ALLOW["python"]
DEFAULT_ALLOW["py"] = DEFAULT_ALLOW["python"]
PYTHON_NAMES = {"python", "python3", "py"}

QUIET_ENV = {
    "NO_COLOR": "1", "FORCE_COLOR": "0", "PY_COLORS": "0", "CLICOLOR": "0",
    "TERM": "dumb", "PYTHONUNBUFFERED": "1", "npm_config_color": "false",
}


VENV_DIR_NAMES = (".venv", "venv", "env")
VENV_SEARCH_LEVELS = 4


def find_venv(cwd: Path) -> Path | None:
    """The project's virtualenv: cwd or a parent (stopping at the git root) holding a
    .venv/venv/env directory with a pyvenv.cfg. None if there isn't one."""
    d = cwd
    for _ in range(VENV_SEARCH_LEVELS):
        for name in VENV_DIR_NAMES:
            if (d / name / "pyvenv.cfg").is_file():
                return d / name
        if (d / ".git").exists() or d.parent == d:
            break
        d = d.parent
    return None


def venv_bin(venv: Path) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin")


class CommandDenied(ValueError):
    """The command failed a guardrail; message is safe to show the model."""


@dataclass(frozen=True, slots=True)
class RunResult:
    argv: list[str]
    exit_code: int | None
    output: str
    duration_ms: float
    timed_out: bool
    truncated_bytes: int


def _exe_name(token: str) -> str:
    name = Path(token).name
    if sys.platform.startswith("win"):
        name = name.lower()
        for ext in (".exe", ".cmd", ".bat", ".ps1"):
            if name.endswith(ext):
                name = name[: -len(ext)]
    return name


def _positional_match(args: list[str], allowed: list[str]) -> bool:
    for rule in allowed:
        parts = rule.split()
        if parts[0].startswith("-"):
            # rule like "-m pytest": match the literal sequence at the start
            if args[: len(parts)] == parts:
                return True
            continue
        positional = [a for a in args if not a.startswith("-")]
        if positional[: len(parts)] == parts:
            return True
    return False


def _script_inside_cwd(args: list[str], cwd: Path) -> bool:
    """True when args is `<script>.py [script args…]` and the script is a file inside cwd.

    Interpreter options before the script are refused: -c/-m/-i would change what runs.
    """
    if not args or args[0].startswith("-") or not args[0].endswith(".py"):
        return False
    script = Path(args[0])
    resolved = (script if script.is_absolute() else cwd / script).resolve()
    try:
        resolved.relative_to(cwd.resolve())
    except ValueError:
        return False
    return resolved.is_file()


def check_command(command: str, cwd: Path, extra_allow: tuple[str, ...] = ()) -> list[str]:
    """Validate and resolve a command line. Returns argv with argv[0] resolved to a path."""
    try:
        argv = shlex.split(command, posix=not sys.platform.startswith("win"))
    except ValueError as exc:
        raise CommandDenied(f"cannot parse command: {exc}") from exc
    if not argv:
        raise CommandDenied("empty command")
    bad = [t for t in argv if t in SHELL_TOKENS or t.startswith(("$(", "`"))]
    if bad:
        raise CommandDenied(
            f"shell syntax {bad[0]!r} isn't supported: commands run without a shell. "
            "Run one command per call; distill_log can read a log file you wrote earlier."
        )

    exe = argv[0]
    name = _exe_name(exe)
    allowed = {**DEFAULT_ALLOW, **{_exe_name(e): None for e in extra_allow}}
    if name not in allowed:
        raise CommandDenied(
            f"{name!r} is not on the run_and_distill allowlist. Allowed: {', '.join(sorted(allowed))}. "
            "Add executables with TOKENDIET_RUN_ALLOW in the MCP server env."
        )
    rule = allowed[name]
    if rule is not None and not _positional_match(argv[1:], rule):
        if not (name in PYTHON_NAMES and _script_inside_cwd(argv[1:], cwd)):
            extra = " or a .py script inside cwd" if name in PYTHON_NAMES else ""
            raise CommandDenied(f"{name} is only allowed with: {', '.join(rule)}{extra}")

    if os.sep in exe or (os.altsep and os.altsep in exe):
        resolved = (cwd / exe).resolve() if not Path(exe).is_absolute() else Path(exe).resolve()
        try:
            resolved.relative_to(cwd)
        except ValueError as exc:
            raise CommandDenied(f"path-qualified executable {exe!r} must be inside cwd {cwd}") from exc
        if not resolved.is_file():
            raise CommandDenied(f"{exe!r} not found in {cwd}")
        path = str(resolved)
    else:
        found = None
        venv = find_venv(cwd)
        if venv is not None:
            found = shutil.which("python" if name in PYTHON_NAMES else exe, path=str(venv_bin(venv)))
        if found is None:
            found = shutil.which(exe)
        if found is None:
            raise CommandDenied(f"{exe!r} not found on PATH")
        path = found
    return [path, *argv[1:]]


def run(argv: list[str], cwd: Path, timeout_s: int) -> RunResult:
    env = {**os.environ, **QUIET_ENV}
    venv = find_venv(cwd)
    if venv is not None:
        # Child processes (npm scripts, a runner calling `python`) see the same venv.
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = str(venv_bin(venv)) + os.pathsep + env.get("PATH", "")
        env.pop("PYTHONHOME", None)
    popen_kwargs: dict = {}
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

    started = time.perf_counter()
    timed_out = False
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
        except OSError as exc:
            raise CommandDenied(f"failed to start {argv[0]}: {exc}") from exc
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
        duration_ms = (time.perf_counter() - started) * 1000

        size = out.seek(0, os.SEEK_END)
        truncated = 0
        if size <= MAX_CAPTURE_BYTES:
            out.seek(0)
            data = out.read()
        else:
            out.seek(0)
            head = out.read(HEAD_BYTES)
            tail_len = MAX_CAPTURE_BYTES - HEAD_BYTES
            out.seek(size - tail_len)
            tail = out.read()
            truncated = size - MAX_CAPTURE_BYTES
            data = head + f"\n… [{truncated} bytes of output skipped] …\n".encode() + tail

    text = data.decode("utf-8", errors="replace")
    if timed_out:
        text += f"\n[token-diet: killed after {timeout_s}s timeout]"
    return RunResult(argv, None if timed_out else proc.returncode, text, duration_ms, timed_out, truncated)


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        proc.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired, OSError):
            pass
