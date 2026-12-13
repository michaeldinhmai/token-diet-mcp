"""Bash side of the hooks: which commands get wrapped, whether the user's permission
rules already allow them, and the `tokendiet wrap` runner itself.

Why a wrapper: PostToolUse can only replace output of commands that *succeed*.
A failing test run fires PostToolUseFailure instead, which can't touch the
output, and failing runs are exactly the noisy ones. So for test/build
commands, PreToolUse rewrites `pytest -x` into
`"<python>" -m tokendiet wrap -- 'pytest -x'`, which runs the original command
in bash, keeps its exit code, prints the distilled log, and saves the raw log.

A rewrite needs `permissionDecision: "allow"` to take effect, which would skip
the user's permission prompt. So the hook only rewrites when the user's own
rules already allow the original command (or permissions are bypassed), and
never when a deny/ask rule matches it. Anything else runs untouched.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from tokendiet.log_distiller.runner import (
    DEFAULT_ALLOW, PYTHON_NAMES, _exe_name, _positional_match, _script_inside_cwd,
)

WRAP_MARKER = "-m tokendiet wrap --"
_ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_TRAILING_MERGE = re.compile(r"\s+2>&1\s*$")
_SHELL_CHARS = ("|", ";", "&", "<", ">", "`", "$(", "\n", "\r")

# -- which commands ------------------------------------------------------------


def runner_argv(command: str, cwd: Path, extra_allow: tuple[str, ...] = ()) -> list[str] | None:
    """argv (env assignments dropped) when `command` is one plain test/build command, else None."""
    cmd = _TRAILING_MERGE.sub("", command.strip())
    if not cmd or any(ch in cmd for ch in _SHELL_CHARS):
        return None
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return None
    while argv and _ENV_ASSIGN.match(argv[0]):
        argv = argv[1:]
    if not argv:
        return None
    name = _exe_name(argv[0])
    allowed = {**DEFAULT_ALLOW, **{_exe_name(e): None for e in extra_allow}}
    if name not in allowed:
        return None
    rule = allowed[name]
    if rule is not None and not _positional_match(argv[1:], rule):
        if not (name in PYTHON_NAMES and _script_inside_cwd(argv[1:], cwd)):
            return None
    return argv


# -- permission rules ------------------------------------------------------------


def claude_config_dir() -> Path:
    raw = os.environ.get("CLAUDE_CONFIG_DIR")
    return Path(raw).expanduser() if raw else Path.home() / ".claude"


def managed_settings_path() -> Path:
    if sys.platform == "darwin":
        return Path("/Library/Application Support/ClaudeCode/managed-settings.json")
    if sys.platform.startswith("win"):
        return Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ClaudeCode" / "managed-settings.json"
    return Path("/etc/claude-code/managed-settings.json")


def settings_files(project_dir: Path | None) -> list[Path]:
    files = [managed_settings_path(), claude_config_dir() / "settings.json",
             claude_config_dir() / "settings.local.json"]
    if project_dir is not None:
        files += [project_dir / ".claude" / "settings.json", project_dir / ".claude" / "settings.local.json"]
    return files


def load_rules(paths: list[Path]) -> dict[str, list[str]]:
    rules: dict[str, list[str]] = {"allow": [], "deny": [], "ask": []}
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        perms = data.get("permissions") if isinstance(data, dict) else None
        if not isinstance(perms, dict):
            continue
        for kind in rules:
            items = perms.get(kind)
            if isinstance(items, list):
                rules[kind].extend(r for r in items if isinstance(r, str))
    return rules


def bash_rule_matches(rule: str, command: str) -> bool:
    """Claude Code Bash rule semantics: `Bash`, `Bash(*)`, `Bash(exact)`, `Bash(prefix:*)`,
    `Bash(glob with *)` where `*` spans anything and a trailing ` *` also matches the bare prefix."""
    rule = rule.strip()
    if rule == "Bash":
        return True
    if not (rule.startswith("Bash(") and rule.endswith(")")):
        return False
    body = rule[5:-1].strip()
    cmd = command.strip()
    if body in ("", "*"):
        return True
    if body.endswith(":*"):
        prefix = body[:-2]
        return cmd == prefix or cmd.startswith(prefix + " ") or (not prefix.endswith(" ") and cmd.startswith(prefix))
    if "*" in body:
        if body.endswith(" *") and cmd == body[:-2]:
            return True
        pattern = "^" + ".*".join(re.escape(part) for part in body.split("*")) + "$"
        return re.match(pattern, cmd, re.DOTALL) is not None
    return cmd == body


def already_allowed(command: str, permission_mode: str, project_dir: Path | None,
                    rules: dict[str, list[str]] | None = None) -> bool:
    """True only when Claude Code would run `command` without asking anyway."""
    if permission_mode == "plan":
        return False
    rules = rules if rules is not None else load_rules(settings_files(project_dir))
    if any(bash_rule_matches(r, command) for r in rules["deny"] + rules["ask"]):
        return False
    if permission_mode == "bypassPermissions":
        return True
    return any(bash_rule_matches(r, command) for r in rules["allow"])


# -- building the wrapped command -------------------------------------------------


def quoted_python(python: str | None = None) -> str:
    return '"' + (python or sys.executable).replace("\\", "/") + '"'


def wrap_command(command: str, python: str | None = None) -> str:
    return f"{quoted_python(python)} {WRAP_MARKER} {shlex.quote(command.strip())}"


def find_bash() -> str | None:
    """A bash to run the original command with. On Windows that's Git Bash, never WSL's System32 bash."""
    if not sys.platform.startswith("win"):
        return shutil.which("bash") or shutil.which("sh")
    candidates: list[Path] = []
    if os.environ.get("CLAUDE_CODE_GIT_BASH_PATH"):
        candidates.append(Path(os.environ["CLAUDE_CODE_GIT_BASH_PATH"]))
    git = shutil.which("git")
    if git:
        g = Path(git).resolve()
        candidates += [g.parent.parent / "bin" / "bash.exe", g.parent.parent.parent / "bin" / "bash.exe"]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"),
                 os.environ.get("LOCALAPPDATA") and str(Path(os.environ["LOCALAPPDATA"]) / "Programs")):
        if base:
            candidates.append(Path(base) / "Git" / "bin" / "bash.exe")
    for c in candidates:
        if c.is_file() and "system32" not in str(c).lower():
            return str(c)
    return None


# -- `python -m tokendiet wrap -- '<command>'` -------------------------------------


def wrap_main(argv: list[str]) -> int:
    """Run the command, print a distilled log when it's long, exit with the command's status."""
    from tokendiet.hooks.common import HookContext, env_int, log_error

    if argv and argv[0] == "--":
        argv = argv[1:]
    command = " ".join(argv).strip()
    if not command:
        print("usage: python -m tokendiet wrap -- '<command>'", file=sys.stderr)
        return 2
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    shell = find_bash()
    if shell is None:
        print("token-diet: no bash found to run the command", file=sys.stderr)
        return 127

    started = time.perf_counter()
    proc: subprocess.Popen | None = None
    with tempfile.TemporaryFile() as out:
        try:
            # Same process group as us: whatever kills this wrapper on timeout kills the command too.
            proc = subprocess.Popen([shell, "-c", command], stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT)
            code = proc.wait()
        except KeyboardInterrupt:
            if proc is not None:
                proc.terminate()
            code = 130
        except OSError as exc:
            print(f"token-diet: failed to start {shell}: {exc}", file=sys.stderr)
            return 127
        out.seek(0)
        raw = out.read().decode("utf-8", errors="replace")
    if code < 0:
        code = 128 - code

    text = raw
    try:
        ctx = HookContext.from_env()
    except Exception:
        ctx = None
    if ctx is not None:
        try:
            text = _distilled_or_raw(ctx, raw, code, started, env_int("TOKENDIET_WRAP_MIN_LINES", 40, 5, 10_000))
        except Exception:
            log_error(ctx.settings.home, f"wrap {command!r}")
            text = raw
        finally:
            ctx.close()
    sys.stdout.write(text if text.endswith("\n") or not text else text + "\n")
    sys.stdout.flush()
    return code


def _distilled_or_raw(ctx: Any, raw: str, code: int, started: float, min_lines: int) -> str:
    from tokendiet.hooks.common import display_path
    from tokendiet.log_distiller.core import distill

    if raw.count("\n") + 1 < min_lines:
        return raw
    d = distill(raw, max_lines=60, exit_code=code)
    raw_tokens = ctx.counter.count(raw)
    if ctx.counter.count(d.text) >= raw_tokens * 0.8:
        return raw
    path = ctx.save_raw_output(raw)
    text = f"{d.text}\n[token-diet: exit {code}; full output ({d.raw_lines} lines) saved to {display_path(path)}]"
    out_tokens = ctx.counter.count(text)
    ctx.record("log_distiller", "hook:wrap", out_tokens, raw_tokens, started)
    return text
