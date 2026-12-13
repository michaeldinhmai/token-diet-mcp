from __future__ import annotations

import io
import json
import os
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from tokendiet.__main__ import main
from tokendiet.setup_clients import (
    SERVER_KEY, SetupError, claude_code_command, claude_desktop_config_path, install_json, server_entry,
)


def test_server_entry_uses_current_python_and_env_passthrough():
    e = server_entry(python="/venv/bin/python", env={"TOKENDIET_HOME": "/x", "SECRET": "no"})
    assert e["command"] == "/venv/bin/python"
    assert e["args"] == ["-m", "tokendiet", "mcp"]
    assert e["env"] == {"TOKENDIET_HOME": "/x"}
    assert "env" not in server_entry(python="p", env={})


def test_config_paths():
    home = Path("/h")
    assert claude_desktop_config_path("darwin", home) == home / "Library/Application Support/Claude/claude_desktop_config.json"
    assert claude_desktop_config_path("linux", home) == home / ".config/Claude/claude_desktop_config.json"


def test_claude_code_command():
    cmd = claude_code_command(server_entry(python="/p", env={"TOKENDIET_HOME": "/x"}))
    assert cmd[:5] == ["claude", "mcp", "add", "--scope", "user"]
    assert "--env" in cmd and "TOKENDIET_HOME=/x" in cmd
    assert cmd[cmd.index("--") - 1] == SERVER_KEY
    assert cmd[cmd.index("--") + 1:] == ["/p", "-m", "tokendiet", "mcp"]


def test_install_json_merges_and_backs_up():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cfg" / "mcp.json"
        assert install_json(path, {"command": "a", "args": []}) is None  # fresh file, no backup
        path.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}))
        backup = install_json(path, {"command": "b", "args": []})
        data = json.loads(path.read_text())
        assert data["theme"] == "dark"
        assert data["mcpServers"]["other"] == {"command": "x"}
        assert data["mcpServers"][SERVER_KEY]["command"] == "b"
        assert backup is not None and json.loads(backup.read_text())["theme"] == "dark"


def test_install_json_refuses_invalid_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "mcp.json"
        path.write_text("{not json")
        try:
            install_json(path, {"command": "a", "args": []})
        except SetupError:
            assert path.read_text() == "{not json"
            return
        raise AssertionError("overwrote invalid JSON")


def test_cli_init_and_stats():
    with tempfile.TemporaryDirectory() as tmp:
        old = os.environ.get("TOKENDIET_HOME")
        os.environ["TOKENDIET_HOME"] = tmp
        try:
            out = io.StringIO()
            with redirect_stdout(out):
                assert main(["init"]) == 0
                assert main(["stats"]) == 0
                assert main(["mcp-setup", "--client", "cursor"]) == 0
            text = out.getvalue()
            assert "schema v2" in text
            assert "no tool calls recorded yet" in text
            assert '"token-diet"' in text
        finally:
            if old is None:
                os.environ.pop("TOKENDIET_HOME", None)
            else:
                os.environ["TOKENDIET_HOME"] = old


def test_cli_reports_config_errors():
    old = os.environ.get("TOKENDIET_TOKENIZER")
    os.environ["TOKENDIET_TOKENIZER"] = "nope"
    try:
        assert main(["init"]) == 2
    finally:
        if old is None:
            os.environ.pop("TOKENDIET_TOKENIZER", None)
        else:
            os.environ["TOKENDIET_TOKENIZER"] = old


def test_install_claude_code_runs_the_resolved_shim_path():
    # Windows: `claude` is claude.cmd; subprocess can't launch the bare name ([WinError 2]).
    import tokendiet.setup_clients as sc

    calls = []

    class Proc:
        returncode, stdout, stderr = 0, "added", ""

    def fake_run(argv, **kw):
        calls.append(argv)
        return Proc()

    def boom(argv, **kw):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    old_which, old_run = sc.shutil.which, sc.subprocess.run
    try:
        sc.shutil.which = lambda name: r"C:\npm\claude.cmd" if name == "claude" else None
        sc.subprocess.run = fake_run
        assert sc.install_claude_code(server_entry(python="/p", env={})) == "added"
        assert [c[0] for c in calls] == [r"C:\npm\claude.cmd"] * 2
        assert calls[1][1:5] == ["mcp", "add", "--scope", "user"]

        sc.subprocess.run = boom
        try:
            sc.install_claude_code(server_entry(python="/p", env={}))
        except SetupError as exc:
            assert "could not run" in str(exc)
        else:
            raise AssertionError("OSError must become SetupError")
    finally:
        sc.shutil.which, sc.subprocess.run = old_which, old_run
