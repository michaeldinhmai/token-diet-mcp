from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import anyio
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver.exceptions import ToolError

from tokendiet.mcp_server import DietResult, create_server

from tests._util import temp_settings

REPO = Path(__file__).resolve().parents[1]


def _text(result) -> str:
    return "".join(c.text for c in result.content if getattr(c, "type", "") == "text")


def _server_with_probe(settings):
    server = create_server(settings)

    @server.tool("probe")
    def shrink(text: str, keep: int = 10) -> DietResult:
        """Return the first `keep` chars of text."""
        return DietResult(text[:keep], baseline_text=text)

    @server.tool("probe")
    def precounted() -> DietResult:
        return DietResult("tiny", baseline_tokens=500)

    @server.tool("probe")
    def plain() -> str:
        return "no claim"

    @server.tool("probe")
    def refuses() -> str:
        raise ToolError("nope")

    @server.tool("probe")
    def crashes() -> str:
        raise KeyError("secret-internal-detail")

    return server


def test_core_tools_registered():
    with temp_settings() as s:
        server = create_server(s)
        assert server.registered["core"] == ["diet_stats", "diet_health"]

        async def go():
            async with Client(server.mcp) as c:
                tools = {t.name: t for t in (await c.list_tools()).tools}
                assert {"diet_stats", "diet_health"} <= set(tools)
                assert tools["diet_stats"].annotations.read_only_hint is True
                assert tools["diet_stats"].annotations.open_world_hint is False
                props = tools["diet_stats"].input_schema["properties"]
                assert props["days"]["type"] == "integer", props
                health = json.loads(_text(await c.call_tool("diet_health", {})))
                assert health["db_status"].startswith("ok"), health
                assert health["db"] == str(s.db_path)

        anyio.run(go)
        server.runtime.db.close()


def test_every_call_is_logged_with_savings():
    with temp_settings() as s:
        server = _server_with_probe(s)

        async def go():
            async with Client(server.mcp) as c:
                long = "word " * 400
                r = await c.call_tool("shrink", {"text": long, "keep": 10})
                assert _text(r) == long[:10]
                await c.call_tool("precounted", {})
                await c.call_tool("plain", {})
                r = await c.call_tool("refuses", {})
                assert r.is_error and "nope" in _text(r)
                r = await c.call_tool("crashes", {})
                assert r.is_error and "secret-internal-detail" not in _text(r)
                stats = _text(await c.call_tool("diet_stats", {"days": 7}))
                assert "probe" in stats and "saved" in stats and "14-day" in stats, stats
                bad = await c.call_tool("diet_stats", {"days": 0})
                assert bad.is_error

        anyio.run(go)
        rows = {r["tool"]: dict(r) for r in server.runtime.db.query(
            "SELECT tool, input_tokens, output_tokens, baseline_tokens, tokens_saved, ok, error FROM tool_calls")}
        assert rows["shrink"]["baseline_tokens"] >= 400
        assert rows["shrink"]["tokens_saved"] == rows["shrink"]["baseline_tokens"] - rows["shrink"]["output_tokens"]
        assert rows["shrink"]["input_tokens"] >= 400
        assert rows["precounted"]["tokens_saved"] == 500 - rows["precounted"]["output_tokens"]
        assert rows["plain"]["baseline_tokens"] is None and rows["plain"]["tokens_saved"] == 0
        assert rows["refuses"]["ok"] == 0 and "ToolError" in rows["refuses"]["error"]
        assert rows["crashes"]["ok"] == 0 and "KeyError" in rows["crashes"]["error"]
        server.runtime.db.close()


def test_logging_failure_does_not_break_tool():
    with temp_settings() as s:
        server = _server_with_probe(s)

        def broken(_rec):
            raise RuntimeError("disk full")

        server.runtime.db.log_tool_call = broken  # type: ignore[method-assign]

        async def go():
            async with Client(server.mcp) as c:
                r = await c.call_tool("plain", {})
                assert not r.is_error and _text(r) == "no claim"

        anyio.run(go)
        server.runtime.db.close()


def test_stdio_handshake_end_to_end():
    """Launch `python -m tokendiet mcp` exactly as a client would."""
    with temp_settings() as s:
        env = {**os.environ, "TOKENDIET_HOME": str(s.home), "TOKENDIET_EMBEDDER": "hashing", "PYTHONPATH": str(REPO)}
        params = StdioServerParameters(command=sys.executable, args=["-m", "tokendiet", "mcp"], env=env, cwd=str(REPO))

        async def go():
            with anyio.fail_after(30):
                await handshake()

        async def handshake():
            async with Client(params) as c:
                assert c.server_info.name == "token-diet"
                names = {t.name for t in (await c.list_tools()).tools}
                assert {"diet_stats", "diet_health"} <= names
                health = json.loads(_text(await c.call_tool("diet_health", {})))
                assert health["db_status"].startswith("ok")

        anyio.run(go)
        assert s.db_path.exists()
