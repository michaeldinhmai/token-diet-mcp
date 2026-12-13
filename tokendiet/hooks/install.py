"""`python -m tokendiet install-hooks` / `uninstall-hooks`.

Writes token-diet's hooks into Claude Code's user settings (~/.claude/settings.json,
or $CLAUDE_CONFIG_DIR/settings.json), adds a short block to ~/.claude/CLAUDE.md,
and registers the MCP server at user scope. Re-running replaces token-diet's own
entries and leaves everything else alone; every file is backed up before it changes.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tokendiet.hooks.bash import claude_config_dir, find_bash, quoted_python

HOOK_MARKER = "-m tokendiet hook"
CLAUDE_MD_START = "<!-- token-diet:start -->"
CLAUDE_MD_END = "<!-- token-diet:end -->"
CLAUDE_MD_BLOCK = f"""{CLAUDE_MD_START}
## token-diet (runs through hooks)
- Saved rules and project state are injected at session start. When you learn a lasting
  convention or project fact, save it: upsert_memory(scope="project:<repo folder name>" or "global").
- Reading a big code file without offset/limit returns its outline first. Then read only
  the lines you need, or use read_symbol.
- Test/build output arrives distilled, with the path of the full log. Read that file only
  if the digest isn't enough.
- Use smart_diff instead of raw `git diff` to review changes; cache_get before repeating a
  web or docs lookup, cache_put after.
{CLAUDE_MD_END}"""


class InstallError(RuntimeError):
    pass


@dataclass
class Plan:
    session: bool = True
    read: bool = True
    bash: bool = True
    python: str = field(default_factory=lambda: sys.executable)
    platform: str = field(default_factory=lambda: sys.platform)
    has_bash: bool | None = None  # None: detect


def hook_command(plan: Plan) -> dict[str, Any]:
    cmd = f"{quoted_python(plan.python)} {HOOK_MARKER}"
    entry: dict[str, Any] = {"type": "command", "command": cmd, "timeout": 30}
    has_bash = plan.has_bash if plan.has_bash is not None else (
        not plan.platform.startswith("win") or find_bash() is not None)
    if plan.platform.startswith("win") and not has_bash:
        # Without Git Bash, Claude Code runs hooks in PowerShell: a quoted path needs the call operator.
        entry["command"] = f"& {cmd}"
        entry["shell"] = "powershell"
    return entry


def desired_hooks(plan: Plan) -> dict[str, list[dict[str, Any]]]:
    entry = hook_command(plan)
    out: dict[str, list[dict[str, Any]]] = {}
    if plan.session:
        out["SessionStart"] = [{"matcher": "startup|resume|clear|compact", "hooks": [dict(entry)]}]
    pre = []
    if plan.read:
        pre.append({"matcher": "Read", "hooks": [dict(entry)]})
    if plan.bash:
        pre.append({"matcher": "Bash", "hooks": [dict(entry)]})
        out["PostToolUse"] = [{"matcher": "Bash", "hooks": [dict(entry)]}]
    if pre:
        out["PreToolUse"] = pre
    return out


def _is_ours(hook: Any) -> bool:
    return isinstance(hook, dict) and HOOK_MARKER in str(hook.get("command", ""))


def strip_ours(settings: dict[str, Any]) -> int:
    """Remove token-diet hook entries (and groups left empty). Returns how many were removed."""
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return 0
    removed = 0
    for event in list(hooks):
        groups = hooks[event]
        if not isinstance(groups, list):
            continue
        kept_groups = []
        for group in groups:
            if not isinstance(group, dict) or not isinstance(group.get("hooks"), list):
                kept_groups.append(group)
                continue
            kept = [h for h in group["hooks"] if not _is_ours(h)]
            removed += len(group["hooks"]) - len(kept)
            if kept:
                kept_groups.append({**group, "hooks": kept})
        if kept_groups:
            hooks[event] = kept_groups
        else:
            del hooks[event]
    if not hooks:
        del settings["hooks"]
    return removed


def merge_hooks(settings: dict[str, Any], plan: Plan) -> dict[str, Any]:
    strip_ours(settings)
    hooks = settings.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise InstallError("settings.json: \"hooks\" is not an object")
    for event, groups in desired_hooks(plan).items():
        existing = hooks.setdefault(event, [])
        if not isinstance(existing, list):
            raise InstallError(f"settings.json: hooks.{event} is not a list")
        existing.extend(groups)
    if not hooks:
        del settings["hooks"]
    return settings


# -- files -------------------------------------------------------------------------


def _backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    backup = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, backup)
    return backup


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_settings(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InstallError(f"{path} is not valid JSON ({exc}); fix it first, nothing was changed") from exc
    if not isinstance(data, dict):
        raise InstallError(f"{path} does not contain a JSON object")
    return data


def update_claude_md(text: str, install: bool) -> str:
    start, end = text.find(CLAUDE_MD_START), text.find(CLAUDE_MD_END)
    if start != -1 and end > start:
        before, after = text[:start].rstrip("\n"), text[end + len(CLAUDE_MD_END):].lstrip("\n")
        text = before + ("\n\n" if before and after else "\n" if before else "") + after
    text = text.strip("\n")
    if install:
        text = (text + "\n\n" if text else "") + CLAUDE_MD_BLOCK
    return text + "\n" if text else ""


@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    ok: bool = True

    def add(self, line: str) -> None:
        self.lines.append(line)


def install(plan: Plan, claude_md: bool = True, mcp: bool = True, dry_run: bool = False,
            config_dir: Path | None = None) -> Report:
    cfg = config_dir or claude_config_dir()
    report = Report()
    settings_path = cfg / "settings.json"
    settings = merge_hooks(read_settings(settings_path), plan)
    new_text = json.dumps(settings, indent=2) + "\n"
    events = ", ".join(f"{e} ({'/'.join(g['matcher'] for g in gs)})" for e, gs in desired_hooks(plan).items())
    if dry_run:
        report.add(f"would write {settings_path}:\n{new_text}")
    else:
        backup = _backup(settings_path)
        _write(settings_path, new_text)
        report.add(f"hooks: {events} -> {settings_path}" + (f" (backup: {backup.name})" if backup else ""))

    if claude_md:
        md_path = cfg / "CLAUDE.md"
        old = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        new = update_claude_md(old, install=True)
        if dry_run:
            report.add(f"would add the token-diet block to {md_path}")
        elif new != old:
            backup = _backup(md_path)
            _write(md_path, new)
            report.add(f"CLAUDE.md: token-diet block -> {md_path}" + (f" (backup: {backup.name})" if backup else ""))
        else:
            report.add(f"CLAUDE.md: already up to date ({md_path})")

    if mcp:
        from tokendiet.setup_clients import SetupError, install_claude_code, server_entry

        entry = server_entry(python=plan.python)
        if dry_run:
            report.add("would run: " + manual_mcp_command(entry, plan.platform))
        else:
            try:
                install_claude_code(entry)
                report.add("MCP server: registered with Claude Code at user scope")
            except SetupError as exc:
                report.ok = False
                report.add(f"MCP server: not registered ({exc})")
                report.add("  run: " + manual_mcp_command(entry, plan.platform))
    if not dry_run:
        report.add("restart Claude Code (or run /hooks) to load the hooks; `python -m tokendiet stats` shows savings")
    return report


def manual_mcp_command(entry: dict[str, Any], platform: str) -> str:
    """The `claude mcp add` line to paste. On Windows it goes through cmd /c: PowerShell drops
    the `--` when calling the claude.cmd shim, and claude then rejects `-m` as its own option."""
    from tokendiet.setup_clients import claude_code_command

    parts = claude_code_command(entry)
    if platform.startswith("win"):
        return 'cmd /c "' + " ".join(f'""{p}""' if " " in p else p for p in parts) + '"'
    return " ".join(parts)


def uninstall(claude_md: bool = True, dry_run: bool = False, config_dir: Path | None = None) -> Report:
    cfg = config_dir or claude_config_dir()
    report = Report()
    settings_path = cfg / "settings.json"
    if settings_path.exists():
        settings = read_settings(settings_path)
        removed = strip_ours(settings)
        if removed and not dry_run:
            backup = _backup(settings_path)
            _write(settings_path, json.dumps(settings, indent=2) + "\n")
            report.add(f"removed {removed} token-diet hook(s) from {settings_path}"
                       + (f" (backup: {backup.name})" if backup else ""))
        else:
            report.add(f"{'would remove' if dry_run else 'removed'} {removed} hook(s) from {settings_path}")
    md_path = cfg / "CLAUDE.md"
    if claude_md and md_path.exists():
        old = md_path.read_text(encoding="utf-8")
        new = update_claude_md(old, install=False)
        if new != old and not dry_run:
            backup = _backup(md_path)
            _write(md_path, new)
            report.add(f"removed the token-diet block from {md_path}" + (f" (backup: {backup.name})" if backup else ""))
    report.add("the MCP server stays registered; remove it with: claude mcp remove --scope user token-diet")
    return report
