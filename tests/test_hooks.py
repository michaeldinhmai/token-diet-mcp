"""Claude Code hooks: handlers, permission matching, wrapper, installer."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from tests._util import temp_settings
from tokendiet.hooks import handlers
from tokendiet.hooks.bash import already_allowed, bash_rule_matches, find_bash, runner_argv, wrap_command
from tokendiet.hooks.common import HookContext
from tokendiet.hooks.install import (
    CLAUDE_MD_END, CLAUDE_MD_START, HOOK_MARKER, Plan, desired_hooks, install, merge_hooks, strip_ours,
    uninstall, update_claude_md,
)
from tokendiet.memory_hub.store import MemoryStore

FIXTURES = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parent.parent


@contextmanager
def hook_ctx(**env: str):
    with temp_settings(**env) as settings:
        settings.ensure_home()
        ctx = HookContext(settings)
        try:
            yield ctx
        finally:
            ctx.close()


def _big_python(tmp: Path, n_funcs: int = 60) -> Path:
    body = ['"""Module doc."""', "import os", "import sys", ""]
    for i in range(n_funcs):
        body += [f"def func_{i}(a, b):", f'    """Doc {i}."""', *[f"    x{j} = a + b + {j}" for j in range(4)], "    return a", ""]
    path = tmp / "big.py"
    path.write_text("\n".join(body), encoding="utf-8")
    return path


# -- permission rules ----------------------------------------------------------------


def test_bash_rule_matching():
    assert bash_rule_matches("Bash", "anything")
    assert bash_rule_matches("Bash(*)", "anything")
    assert bash_rule_matches("Bash(pytest:*)", "pytest -x tests")
    assert bash_rule_matches("Bash(pytest:*)", "pytest")
    assert bash_rule_matches("Bash(npm run test *)", "npm run test -- --watch=false")
    assert bash_rule_matches("Bash(npm run test *)", "npm run test")
    assert not bash_rule_matches("Bash(npm run test *)", "npm run testx")
    assert bash_rule_matches("Bash(npm run build)", "npm run build")
    assert not bash_rule_matches("Bash(npm run build)", "npm run build --prod")
    assert not bash_rule_matches("Read(./x)", "pytest")


def test_already_allowed_respects_deny_ask_and_modes():
    rules = {"allow": ["Bash(pytest:*)", "Bash(npm run test *)"], "deny": ["Bash(npm run test:e2e*)"],
             "ask": ["Bash(pytest -k slow*)"]}
    assert already_allowed("pytest -x", "default", None, rules)
    assert already_allowed("npm run test", "acceptEdits", None, rules)
    assert not already_allowed("npm run test:e2e", "default", None, rules)
    assert not already_allowed("pytest -k slow", "default", None, rules)
    assert not already_allowed("go test ./...", "default", None, rules)
    assert already_allowed("go test ./...", "bypassPermissions", None, rules)
    assert not already_allowed("pytest -x", "plan", None, rules)


def test_runner_argv_only_plain_test_commands():
    cwd = REPO
    assert runner_argv("pytest -x tests", cwd) == ["pytest", "-x", "tests"]
    assert runner_argv("CI=1 npm test", cwd) == ["npm", "test"]
    assert runner_argv("python -m pytest -q 2>&1", cwd) == ["python", "-m", "pytest", "-q"]
    assert runner_argv("python tests/run_tests.py", cwd) is not None  # script inside cwd
    for cmd in ("pytest | tail -5", "pytest && echo ok", "rm -rf build", "git status", "python -c 'x'",
                "pytest > out.txt", "npm install", "cat big.log", "echo $(pytest)"):
        assert runner_argv(cmd, cwd) is None, cmd
    assert runner_argv("mytool run", cwd, ("mytool",)) == ["mytool", "run"]


def test_wrap_command_quotes_safely():
    cmd = wrap_command("pytest -k 'a or b'", python="C:\\Users\\me\\.venv\\Scripts\\python.exe")
    assert cmd.startswith('"C:/Users/me/.venv/Scripts/python.exe" -m tokendiet wrap -- ')
    assert cmd.endswith("'pytest -k '\"'\"'a or b'\"'\"''")


# -- PreToolUse Bash -----------------------------------------------------------------------


def test_pre_bash_wraps_only_allowed_runner_commands():
    with hook_ctx() as ctx, tempfile.TemporaryDirectory() as cfg:
        Path(cfg, "settings.json").write_text(json.dumps({"permissions": {"allow": ["Bash(pytest:*)"]}}))
        old = os.environ.get("CLAUDE_CONFIG_DIR")
        os.environ["CLAUDE_CONFIG_DIR"] = cfg
        try:
            def ev(command: str, mode: str = "default", **extra):
                return {"hook_event_name": "PreToolUse", "tool_name": "Bash", "permission_mode": mode,
                        "cwd": cfg, "tool_input": {"command": command, "description": "run", **extra}}

            out = handlers.dispatch(ctx, ev("pytest -x"))
            if find_bash() is None:
                assert out is None
                return
            hso = out["hookSpecificOutput"]
            assert hso["permissionDecision"] == "allow"
            assert "-m tokendiet wrap -- 'pytest -x'" in hso["updatedInput"]["command"]
            assert hso["updatedInput"]["description"] == "run"  # other inputs kept
            assert handlers.dispatch(ctx, ev("go test ./...")) is None          # not allowed by a rule
            assert handlers.dispatch(ctx, ev("pytest -x", run_in_background=True)) is None
            assert handlers.dispatch(ctx, ev(hso["updatedInput"]["command"])) is None  # never double-wrap
            assert handlers.dispatch(ctx, ev("go test ./...", mode="bypassPermissions")) is not None
            os.environ["TOKENDIET_HOOK_WRAP"] = "0"
            assert handlers.dispatch(ctx, ev("pytest -x")) is None
        finally:
            os.environ.pop("TOKENDIET_HOOK_WRAP", None)
            if old is None:
                os.environ.pop("CLAUDE_CONFIG_DIR", None)
            else:
                os.environ["CLAUDE_CONFIG_DIR"] = old


def test_wrap_runs_command_keeps_exit_code_and_distills():
    if find_bash() is None:
        return
    log = FIXTURES / "gha_pytest.log"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        env = {**os.environ, "TOKENDIET_HOME": home, "PYTHONPATH": str(REPO)}
        cmd = [sys.executable, "-m", "tokendiet", "wrap", "--", f"cat '{log.as_posix()}'; exit 3"]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO, timeout=60)
        assert proc.returncode == 3, proc.stderr
        assert proc.stdout.startswith("[distill: pytest")
        assert "test_print" in proc.stdout and "exit 3" in proc.stdout
        assert len(proc.stdout) < log.stat().st_size / 4
        saved = list(Path(home, "runs").glob("*.log"))
        assert len(saved) == 1 and saved[0].read_bytes() == log.read_bytes()

        short = subprocess.run([sys.executable, "-m", "tokendiet", "wrap", "--", "echo hi"],
                               capture_output=True, text=True, env=env, cwd=REPO, timeout=60)
        assert short.returncode == 0 and short.stdout.strip() == "hi"  # short output passes through untouched


# -- PostToolUse Bash -------------------------------------------------------------------------


def test_post_bash_replaces_long_known_format_output():
    raw = (FIXTURES / "maven.log").read_text(encoding="utf-8")
    with hook_ctx() as ctx:
        resp = {"stdout": raw, "stderr": "", "interrupted": False, "isImage": False}
        out = handlers.dispatch(ctx, {"hook_event_name": "PostToolUse", "tool_name": "Bash",
                                      "tool_input": {"command": "mvn verify"}, "tool_response": resp})
        new = out["hookSpecificOutput"]["updatedToolOutput"]
        assert set(new) == set(resp) and new["interrupted"] is False  # same shape as Bash's output
        assert "BUILD FAILURE" in new["stdout"] and "saved to" in new["stdout"]
        assert len(new["stdout"]) < len(raw) / 4
        row = ctx.db.query_one("SELECT tool, tokens_saved FROM tool_calls")
        assert row["tool"] == "hook:bash_output" and row["tokens_saved"] > 0


def test_post_bash_leaves_unrecognised_or_short_output_alone():
    with hook_ctx() as ctx:
        def post(stdout: str, command: str = "git log"):
            return handlers.dispatch(ctx, {"hook_event_name": "PostToolUse", "tool_name": "Bash",
                                           "tool_input": {"command": command},
                                           "tool_response": {"stdout": stdout, "stderr": ""}})
        assert post("\n".join(f"commit {i:040x}\nAuthor: a\n\n    msg {i}" for i in range(100))) is None
        assert post("short\noutput") is None
        raw = (FIXTURES / "maven.log").read_text(encoding="utf-8")
        assert post(raw, command='"py" -m tokendiet wrap -- \'mvn verify\'') is None  # already distilled


# -- PreToolUse Read ----------------------------------------------------------------------------


def test_pre_read_outlines_big_file_once_per_session():
    try:
        import tree_sitter  # noqa: F401
        import tree_sitter_python  # noqa: F401
    except ImportError:
        return
    with hook_ctx() as ctx, tempfile.TemporaryDirectory() as tmp:
        path = _big_python(Path(tmp))
        ev = {"hook_event_name": "PreToolUse", "tool_name": "Read", "session_id": "abc", "cwd": tmp,
              "tool_input": {"file_path": str(path)}}
        out = handlers.dispatch(ctx, ev)
        hso = out["hookSpecificOutput"]
        assert hso["permissionDecision"] == "deny"
        reason = hso["permissionDecisionReason"]
        assert "outline" in reason and "L5-11 def func_0(a, b)  # Doc 0." in reason
        assert "imports (2)" in reason
        assert len(reason) < path.stat().st_size / 2

        # Partial read and repeated full read both go through, and are charged against the outline.
        part = handlers.dispatch(ctx, {**ev, "tool_input": {"file_path": str(path), "offset": 5, "limit": 7}})
        assert part is None
        assert handlers.dispatch(ctx, ev) is None
        rows = ctx.db.query("SELECT tool, baseline_tokens, output_tokens FROM tool_calls ORDER BY id")
        assert [r["tool"] for r in rows] == ["hook:read_outline", "hook:read_followup", "hook:read_followup"]
        assert rows[1]["baseline_tokens"] == 0 and 0 < rows[1]["output_tokens"] < 100

        # Another session gets the outline again.
        assert handlers.dispatch(ctx, {**ev, "session_id": "other"}) is not None


def test_pre_read_skips_small_unsupported_and_partial_reads():
    with hook_ctx() as ctx, tempfile.TemporaryDirectory() as tmp:
        small = Path(tmp, "small.py")
        small.write_text("def f():\n    return 1\n", encoding="utf-8")
        notes = Path(tmp, "notes.md")
        notes.write_text("# x\n" * 1000, encoding="utf-8")
        big = _big_python(Path(tmp))
        for tool_input in ({"file_path": str(small)}, {"file_path": str(notes)},
                           {"file_path": str(big), "offset": 1, "limit": 50},
                           {"file_path": str(Path(tmp, "missing.py"))}):
            ev = {"hook_event_name": "PreToolUse", "tool_name": "Read", "session_id": "s", "tool_input": tool_input}
            assert handlers.dispatch(ctx, ev) is None, tool_input
        os.environ["TOKENDIET_HOOK_READ"] = "off"
        try:
            ev = {"hook_event_name": "PreToolUse", "tool_name": "Read", "session_id": "s",
                  "tool_input": {"file_path": str(big)}}
            assert handlers.dispatch(ctx, ev) is None
        finally:
            os.environ.pop("TOKENDIET_HOOK_READ")


# -- SessionStart -----------------------------------------------------------------------------------


def test_session_start_injects_digest_for_repo():
    with hook_ctx() as ctx, tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp, "shop-api")
        (repo / ".git").mkdir(parents=True)
        (repo / "src").mkdir()
        ev = {"hook_event_name": "SessionStart", "source": "startup", "cwd": str(repo / "src")}
        assert handlers.dispatch(ctx, ev) is None  # nothing saved yet: no noise
        store = MemoryStore(ctx.db)
        store.upsert("global", "rule", "style", "type hints everywhere")
        store.upsert("project:shop-api", "active_state", "focus", "migrating orders to v2")
        store.upsert("project:other", "rule", "secret", "should not appear")
        text = handlers.dispatch(ctx, ev)
        assert "# Working context: shop-api" in text
        assert "type hints everywhere" in text and "migrating orders" in text
        assert "should not appear" not in text
        assert 'scope "project:shop-api"' in text


def test_hook_main_fails_open_on_garbage():
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert handlers.main(io.StringIO("not json")) == 0
        assert handlers.main(io.StringIO("")) == 0
        assert handlers.main(io.StringIO('{"hook_event_name": "Stop"}')) == 0
    assert buf.getvalue() == ""


# -- installer ----------------------------------------------------------------------------------------


def test_merge_hooks_is_idempotent_and_keeps_user_hooks():
    plan = Plan(python="/venv/bin/python", platform="darwin")
    mine = {"matcher": "Bash", "hooks": [{"type": "command", "command": "~/bin/audit.sh"}]}
    settings = {"model": "opus", "hooks": {"PreToolUse": [mine]}}
    merge_hooks(settings, plan)
    once = json.dumps(settings, sort_keys=True)
    merge_hooks(settings, plan)
    assert json.dumps(settings, sort_keys=True) == once
    assert settings["model"] == "opus"
    assert settings["hooks"]["PreToolUse"][0] == mine
    matchers = {e: [g["matcher"] for g in gs] for e, gs in settings["hooks"].items()}
    assert matchers == {"PreToolUse": ["Bash", "Read", "Bash"], "SessionStart": ["startup|resume|clear|compact"],
                        "PostToolUse": ["Bash"]}
    cmd = settings["hooks"]["SessionStart"][0]["hooks"][0]["command"]
    assert cmd == f'"/venv/bin/python" {HOOK_MARKER}'
    assert strip_ours(settings) == 4
    assert settings == {"model": "opus", "hooks": {"PreToolUse": [mine]}}


def test_desired_hooks_options_and_windows_powershell():
    only_session = desired_hooks(Plan(read=False, bash=False, python="p", platform="linux"))
    assert list(only_session) == ["SessionStart"]
    win = desired_hooks(Plan(python="C:\\venv\\Scripts\\python.exe", platform="win32", has_bash=True))
    assert win["SessionStart"][0]["hooks"][0]["command"].startswith('"C:/venv/Scripts/python.exe" -m')
    ps = desired_hooks(Plan(python="C:\\venv\\Scripts\\python.exe", platform="win32", has_bash=False))
    entry = ps["SessionStart"][0]["hooks"][0]
    assert entry["shell"] == "powershell" and entry["command"].startswith('& "C:/venv/')


def test_claude_md_block_add_replace_remove():
    assert update_claude_md("", True).count(CLAUDE_MD_START) == 1
    mine = "# My rules\n- be terse\n"
    added = update_claude_md(mine, True)
    assert added.startswith(mine.rstrip("\n")) and CLAUDE_MD_END in added
    assert update_claude_md(added, True) == added
    stale = added.replace("## token-diet", "## old token-diet")
    assert update_claude_md(stale, True) == added
    assert update_claude_md(added + "\n# After\n", False) == "# My rules\n- be terse\n\n# After\n"
    assert update_claude_md(update_claude_md("", True), False) == ""


def test_install_and_uninstall_files():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp)
        (cfg / "settings.json").write_text(json.dumps({"theme": "dark"}))
        (cfg / "CLAUDE.md").write_text("# Mine\n")
        rep = install(Plan(python="/py", platform="linux"), mcp=False, config_dir=cfg)
        assert rep.ok
        data = json.loads((cfg / "settings.json").read_text())
        assert data["theme"] == "dark" and set(data["hooks"]) == {"SessionStart", "PreToolUse", "PostToolUse"}
        assert CLAUDE_MD_START in (cfg / "CLAUDE.md").read_text()
        assert len(list(cfg.glob("settings.json.bak-*"))) == 1
        install(Plan(python="/py", platform="linux"), mcp=False, config_dir=cfg)  # re-run: same result
        assert json.loads((cfg / "settings.json").read_text()) == data
        uninstall(config_dir=cfg)
        assert json.loads((cfg / "settings.json").read_text()) == {"theme": "dark"}
        assert (cfg / "CLAUDE.md").read_text() == "# Mine\n"

        (cfg / "settings.json").write_text("{broken")
        try:
            install(Plan(python="/py", platform="linux"), mcp=False, config_dir=cfg)
        except Exception as exc:
            assert "not valid JSON" in str(exc)
        else:
            raise AssertionError("broken settings.json must not be overwritten")
        assert (cfg / "settings.json").read_text() == "{broken"


def test_manual_mcp_command_survives_powershell_on_windows():
    from tokendiet.hooks.install import manual_mcp_command
    from tokendiet.setup_clients import server_entry

    entry = server_entry(python="C:\\Users\\me\\token diet\\.venv\\Scripts\\python.exe", env={})
    win = manual_mcp_command(entry, "win32")
    assert win.startswith('cmd /c "claude mcp add --scope user token-diet -- ')
    assert '""C:\\Users\\me\\token diet\\.venv\\Scripts\\python.exe""' in win
    assert win.endswith(' -m tokendiet mcp"')
    assert manual_mcp_command(server_entry(python="/v/bin/python", env={}), "darwin") == \
        "claude mcp add --scope user token-diet -- /v/bin/python -m tokendiet mcp"
