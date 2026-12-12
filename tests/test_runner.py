from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import anyio
from mcp.client import Client

from tokendiet.config import Settings
from tokendiet.log_distiller.runner import CommandDenied, check_command, run
from tokendiet.mcp_server import create_server

PY = Path(sys.executable).name  # python / python3


def _denied(cmd: str, cwd: Path, contains: str, extra=()):
    try:
        check_command(cmd, cwd, extra)
    except CommandDenied as exc:
        assert contains in str(exc), str(exc)
        return
    raise AssertionError(f"allowed {cmd!r}")


def test_guardrails_deny():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        _denied("rm -rf /", cwd, "not on the run_and_distill allowlist")
        _denied("curl https://example.com", cwd, "allowlist")
        _denied("pytest | tee out.log", cwd, "shell syntax")
        _denied("pytest && rm x", cwd, "shell syntax")
        _denied("npm install left-pad", cwd, "only allowed with")
        _denied(f"{PY} -c 'import os'", cwd, "only allowed with")
        _denied("go run main.go", cwd, "only allowed with")
        _denied("docker run alpine", cwd, "only allowed with")
        _denied("../outside/gradlew build", cwd, "inside cwd")
        _denied("./gradlew build", cwd, "not found")
        _denied("", cwd, "empty")
        _denied("pytest 'unterminated", cwd, "cannot parse")


def test_guardrails_allow():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        argv = check_command(f"{PY} -m pytest -q", cwd)
        assert Path(argv[0]).is_file() and argv[1:] == ["-m", "pytest", "-q"]
        wrapper = cwd / "gradlew"
        wrapper.write_text("#!/bin/sh\necho ok\n")
        wrapper.chmod(0o755)
        assert check_command("./gradlew test --info", cwd)[0] == str(wrapper)
        if os.name == "posix":
            assert check_command("sleep 1", cwd, extra_allow=("sleep",))[1:] == ["1"]


def test_run_real_pytest_and_timeout():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        (cwd / "test_x.py").write_text("def test_a():\n    assert 2 + 2 == 5\n")
        res = run([sys.executable, "-c", "import sys; print('ERROR: boom'); sys.exit(4)"], cwd, 30)
        assert res.exit_code == 4 and "ERROR: boom" in res.output and not res.timed_out
        if os.name == "posix":
            res = run(["/bin/sh", "-c", "sleep 30"], cwd, 1)
            assert res.timed_out and res.exit_code is None and res.duration_ms < 10_000
            assert "killed after 1s timeout" in res.output


def test_run_and_distill_tool_and_audit():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        (cwd / "test_x.py").write_text(
            "import pytest\n\n@pytest.mark.parametrize('n', range(20))\n"
            "def test_a(n):\n    print('noise ' * 200)\n    assert n * 2 == 5\n")
        settings = Settings.from_env({"TOKENDIET_HOME": str(cwd / "home"), "TOKENDIET_EMBEDDER": "hashing"})
        server = create_server(settings)

        async def go():
            async with Client(server.mcp) as c:
                def text(r):
                    return "".join(x.text for x in r.content)
                r = await c.call_tool("run_and_distill", {"command": f"{PY} -m pytest -p no:cacheprovider", "cwd": str(cwd)})
                out = text(r)
                assert not r.is_error, out
                assert "(exit 1," in out and "20 failed" in out and "+19 more with the same error" in out, out
                r = await c.call_tool("run_and_distill", {"command": "rm -rf .", "cwd": str(cwd)})
                assert r.is_error and "allowlist" in text(r)
                r = await c.call_tool("run_and_distill", {"command": "pytest", "cwd": str(cwd / "missing")})
                assert r.is_error and "cwd" in text(r)
                tools = {t.name: t for t in (await c.list_tools()).tools}
                assert tools["run_and_distill"].annotations.destructive_hint is True

        anyio.run(go)
        runs = server.runtime.db.query("SELECT allowed, exit_code, format_detected, raw_tokens, distilled_tokens FROM command_runs ORDER BY id")
        assert [r["allowed"] for r in runs] == [1, 0]
        assert runs[0]["exit_code"] == 1 and runs[0]["format_detected"] == "pytest"
        assert runs[0]["raw_tokens"] > runs[0]["distilled_tokens"] * 5, dict(runs[0])
        saved = server.runtime.db.query_one("SELECT tokens_saved FROM tool_calls WHERE tool='run_and_distill' AND ok=1")[0]
        assert saved > 1000, saved
        server.runtime.db.close()
