from __future__ import annotations

import anyio
from mcp.client import Client

from tokendiet.db import Database
from tokendiet.mcp_server import create_server
from tokendiet.memory_hub.store import MemoryError_, MemoryStore, normalize_scope
from tokendiet.tokens import TokenCounter

from tests._util import temp_settings


def _raises(fn, *args, contains: str = ""):
    try:
        fn(*args)
    except MemoryError_ as exc:
        assert contains in str(exc), str(exc)
        return
    raise AssertionError(f"{fn.__name__}{args} did not raise")


def test_scope_normalization():
    assert normalize_scope("global") == "global"
    assert normalize_scope("") == "global"
    assert normalize_scope("token-diet") == "project:token-diet"
    assert normalize_scope("project:token-diet") == "project:token-diet"
    _raises(normalize_scope, "project:")
    _raises(normalize_scope, "project:bad name!")


def test_upsert_create_update_unchanged_and_key_normalization():
    with temp_settings() as s:
        db = Database(s.db_path)
        st = MemoryStore(db)
        m1, status = st.upsert("global", "rule", "Test Runner", "use plain asserts")
        assert status == "created" and m1.key == "test_runner"
        m2, status = st.upsert("global", "rule", "test_runner", "use plain asserts")
        assert status == "unchanged" and m2.id == m1.id
        m3, status = st.upsert("global", "preference", "TEST   runner", "pytest is fine")
        assert status == "updated" and m3.id == m1.id and m3.category == "preference"
        _raises(st.upsert, "global", "opinion", "k", "v", contains="category")
        _raises(st.upsert, "global", "rule", "k", "", contains="empty")
        _raises(st.upsert, "global", "rule", "k", "x" * 2001, contains="max")
        db.close()


def test_search_stemming_filters_and_or_fallback():
    with temp_settings() as s:
        db = Database(s.db_path)
        st = MemoryStore(db)
        st.upsert("global", "preference", "os", "macOS 15 on an M3 Max with 64GB RAM")
        st.upsert("project:shop", "architecture", "database", "Postgres 16 with logical replication")
        st.upsert("project:shop", "rule", "migrations", "Never edit an applied migration; add a new one")
        hits = st.search("migration editing")  # stems: migrations/edit
        assert [m.key for m, _ in hits] == ["migrations"], hits
        assert "[" in hits[0][1]  # snippet highlights
        # AND finds nothing, OR fallback finds both.
        keys = {m.key for m, _ in st.search("postgres macos")}
        assert keys == {"database", "os"}, keys
        assert [m.key for m, _ in st.search("postgres", scope="shop")] == ["database"]
        assert st.search("postgres", scope="global") == []
        assert [m.key for m, _ in st.search("never", category="rule")] == ["migrations"]
        _raises(st.search, "!!!", contains="no searchable")
        # FTS syntax in user input is quoted, not interpreted.
        st.search('NEAR(" OR *')  # must not raise an FTS syntax error
        db.close()


def test_forget_by_id_key_and_ambiguity():
    with temp_settings() as s:
        db = Database(s.db_path)
        st = MemoryStore(db)
        a, _ = st.upsert("global", "rule", "style", "black")
        st.upsert("project:x", "rule", "style", "ruff format")
        _raises(st.forget, "style", None, contains="several scopes")
        gone = st.forget("style", "x")
        assert [g.scope for g in gone] == ["project:x"]
        gone = st.forget(f"#{a.id}")
        assert gone[0].id == a.id
        _raises(st.forget, "style", None, contains="no memory")
        assert st.search("black") == []  # FTS row removed by trigger
        db.close()


def test_working_context_override_budget_and_overflow():
    with temp_settings() as s:
        db = Database(s.db_path)
        st = MemoryStore(db)
        counter = TokenCounter("heuristic")
        digest, full = st.working_context("shop", counter)
        assert "No memories yet" in digest and full == ""

        st.upsert("global", "rule", "tests", "plain asserts")
        st.upsert("project:shop", "rule", "tests", "pytest with fixtures in conftest.py")
        st.upsert("project:shop", "active_state", "current_task", "migrating orders to Postgres")
        st.upsert("project:other", "rule", "secret", "must not leak into shop")
        digest, _ = st.working_context("shop", counter)
        assert "pytest with fixtures" in digest and "plain asserts" not in digest  # project overrides global
        assert "must not leak" not in digest
        assert "## Active state (project)" in digest

        for i in range(80):
            st.upsert("global", "preference", f"pref_{i}", "some long preference text " * 8)
        digest, full = st.working_context("shop", counter)
        assert counter.count(digest) < 500, counter.count(digest)
        assert "search_memory to see them" in digest
        assert "pytest with fixtures" in digest  # rules survive the budget before preferences
        assert counter.count(full) > counter.count(digest) * 5
        db.close()


def test_tools_end_to_end_and_savings_logged():
    with temp_settings() as s:
        server = create_server(s)
        assert server.registered["memory_hub"] == [
            "get_working_context", "upsert_memory", "search_memory", "forget_memory"]

        async def go():
            async with Client(server.mcp) as c:
                def text(r):
                    return "".join(x.text for x in r.content)
                r = await c.call_tool("upsert_memory", {"scope": "global", "category": "rule",
                                                        "key": "lang", "value": "Python 3.11+, type hints"})
                assert text(r).startswith("created #"), text(r)
                for i in range(40):
                    await c.call_tool("upsert_memory", {"scope": "project:td", "category": "architecture",
                                                        "key": f"a{i}", "value": "detail " * 40})
                r = await c.call_tool("get_working_context", {"project_name": "td"})
                assert "Python 3.11+" in text(r)
                r = await c.call_tool("search_memory", {"query": "type hints"})
                assert "lang" in text(r)
                r = await c.call_tool("forget_memory", {"id_or_key": "nope"})
                assert r.is_error and "no memory" in text(r)
                r = await c.call_tool("upsert_memory", {"scope": "global", "category": "bogus", "key": "k", "value": "v"})
                assert r.is_error and "category" in text(r)

        anyio.run(go)
        row = server.runtime.db.query_one(
            "SELECT baseline_tokens, tokens_saved FROM tool_calls WHERE tool = 'get_working_context'")
        assert row["baseline_tokens"] > 1000 and row["tokens_saved"] > 800, dict(row)
        server.runtime.db.close()


def test_working_context_keeps_whole_values_that_fit():
    with temp_settings() as s:
        db = Database(s.db_path)
        st = MemoryStore(db)
        counter = TokenCounter("heuristic")
        # ~300 chars: longer than the 240-char shortening limit, far under the 450-token budget.
        long_value = ("Run tests with python tests/run_all.py; each file runs in its own process because "
                      "they patch module globals. Never mock httpx in test_sources, use the recorded fixtures "
                      "under tests/fixtures instead, and keep the XSS check in test_xss.js passing under node 20+.")
        assert len(long_value) > 240
        st.upsert("project:job-agent", "rule", "testing", long_value)
        digest, _ = st.working_context("job-agent", counter)
        assert long_value in digest and "…" not in digest, digest

        # When the budget is tight, long values are shortened so more memories fit.
        for i in range(12):
            st.upsert("project:job-agent", "rule", f"rule_{i}", f"rule {i}: " + "detail " * 60)
        digest, _ = st.working_context("job-agent", counter, max_tokens=300)
        assert counter.count(digest) <= 300 and "…" in digest
        db.close()
