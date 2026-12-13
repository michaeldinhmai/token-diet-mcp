"""`python -m tokendiet mcp-setup`: print or install the server entry for each client.

The entry runs the *current* interpreter (sys.executable), so whatever venv
token-diet is installed in is the one the client launches.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SERVER_KEY = "token-diet"
CLIENTS = ("claude-desktop", "claude-code", "cursor")


class SetupError(RuntimeError):
    pass


def server_entry(python: str | None = None, env: dict[str, str] | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "command": python or sys.executable,
        "args": ["-m", "tokendiet", "mcp"],
    }
    passthrough = {
        k: v
        for k, v in (env if env is not None else os.environ).items()
        if k in ("TOKENDIET_HOME", "TOKENDIET_DB", "TOKENDIET_TOKENIZER", "TOKENDIET_USD_PER_MTOK")
    }
    if passthrough:
        entry["env"] = passthrough
    return entry


def claude_desktop_config_path(platform: str | None = None, home: Path | None = None) -> Path:
    platform = platform or sys.platform
    home = home or Path.home()
    if platform == "darwin":
        return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    if platform.startswith("win"):
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "Claude" / "claude_desktop_config.json"
    return home / ".config" / "Claude" / "claude_desktop_config.json"


def cursor_config_path(home: Path | None = None) -> Path:
    return (home or Path.home()) / ".cursor" / "mcp.json"


def claude_code_command(entry: dict[str, Any]) -> list[str]:
    cmd = ["claude", "mcp", "add", "--scope", "user"]
    for key, value in entry.get("env", {}).items():
        cmd += ["--env", f"{key}={value}"]
    return cmd + [SERVER_KEY, "--", entry["command"], *entry["args"]]


def render(client: str, entry: dict[str, Any]) -> str:
    """Human-readable snippet for one client."""
    if client == "claude-code":
        return " ".join(_shell_quote(p) for p in claude_code_command(entry))
    path = claude_desktop_config_path() if client == "claude-desktop" else cursor_config_path()
    snippet = json.dumps({"mcpServers": {SERVER_KEY: entry}}, indent=2)
    return f"# merge into {path}\n{snippet}"


def install_json(path: Path, entry: dict[str, Any]) -> Path | None:
    """Merge the entry into a client's JSON config. Returns the backup path, if any.

    Refuses to touch a file that isn't valid JSON rather than overwrite it.
    """
    data: dict[str, Any] = {}
    backup: Path | None = None
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        if raw.strip():
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SetupError(f"{path} is not valid JSON ({exc}); fix it or add the entry by hand") from exc
            if not isinstance(data, dict):
                raise SetupError(f"{path} does not contain a JSON object")
        backup = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(path, backup)
    servers = data.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise SetupError(f"{path}: mcpServers is not an object")
    servers[SERVER_KEY] = entry

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return backup


def install_claude_code(entry: dict[str, Any]) -> str:
    # Resolve the full path: on Windows `claude` is usually claude.cmd (npm shim), which
    # CreateProcess won't find from the bare name ([WinError 2]) even though the shell does.
    exe = shutil.which("claude")
    if exe is None:
        raise SetupError("`claude` CLI not found on PATH; run the printed command after installing Claude Code")
    cmd = claude_code_command(entry)
    try:
        # Re-adding an existing name fails, so remove first; a missing entry is fine.
        subprocess.run([exe, "mcp", "remove", "--scope", "user", SERVER_KEY], capture_output=True, text=True)
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True)
    except OSError as exc:
        raise SetupError(f"could not run {exe}: {exc}") from exc
    if proc.returncode != 0:
        raise SetupError(f"`{' '.join(cmd)}` failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def run(clients: list[str], write: bool) -> int:
    entry = server_entry()
    status = 0
    for client in clients:
        print(f"== {client} ==")
        if not write:
            print(render(client, entry))
            print()
            continue
        try:
            if client == "claude-code":
                out = install_claude_code(entry)
                print(out or "added to Claude Code (user scope)")
            else:
                path = claude_desktop_config_path() if client == "claude-desktop" else cursor_config_path()
                backup = install_json(path, entry)
                print(f"wrote {path}" + (f" (backup: {backup.name})" if backup else ""))
                print("restart the client to load the server")
        except (SetupError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            status = 1
        print()
    return status


def _shell_quote(part: str) -> str:
    if part and all(c.isalnum() or c in "-_./:=@" for c in part):
        return part
    return "'" + part.replace("'", "'\"'\"'") + "'"
