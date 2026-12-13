"""run_and_distill end to end against a real pytest run. Needs pytest only as the
program being run; the suite itself stays plain-assert."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import anyio
from mcp.client import Client

from tokendiet.config import Settings
from tokendiet.mcp_server import create_server

REQUIRES = ["pytest"]
PY = Path(sys.executable).name


def test_run_and_distill_tool_and_audit():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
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
