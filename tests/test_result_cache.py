from __future__ import annotations

import io
import json
import os
import sys
import types
from contextlib import redirect_stdout
from pathlib import Path

import anyio
from mcp.client import Client

from tokendiet.__main__ import main
from tokendiet.db import Database
from tokendiet.mcp_server import create_server
from tokendiet.result_cache.embeddings import HASH_MODEL, EmbedderRegistry, HashingEmbedder
from tokendiet.result_cache.store import CacheError, ResultCache, normalize_query
from tokendiet.tokens import TokenCounter

from tests._util import temp_settings

COUNTER = TokenCounter("heuristic")


def _cache(db: Database, mode: str = "hashing", tmp: Path = Path("/tmp/td-models")) -> ResultCache:
    return ResultCache(db, COUNTER, EmbedderRegistry(mode, "fake-model", tmp), 0.90)


def _raises(fn, *args, contains=""):
    try:
        fn(*args)
    except CacheError as exc:
        assert contains in str(exc), str(exc)
        return
    raise AssertionError(f"{fn.__name__}{args} did not raise")


def test_normalize_query():
    a = normalize_query("HTTPS://Docs.Python.org:443/3/library/?b=2&a=1&utm_source=x#frag")
    assert a == "https://docs.python.org/3/library?a=1&b=2", a
    assert normalize_query("https://x.dev/a/") == normalize_query("https://x.dev/a")
    assert normalize_query("  How   do I\tUSE pytest? ") == "how do i use pytest"
    assert normalize_query("What is X?") == normalize_query("what is x") == normalize_query('"What is X?!"')
    assert normalize_query("how do I use C++?") == "how do i use c++"   # trailing + and # are meaningful
    assert normalize_query("C#") == "c#" and normalize_query("node.js vs deno") == "node.js vs deno"
    assert normalize_query("???") == "???"                               # never normalizes to empty


def test_exact_replace_ttl_and_namespaces():
    with temp_settings() as s:
        db = Database(s.db_path)
        c = _cache(db)
        eid, status, tokens = c.put("https://x.dev/page?utm_campaign=z", "page body " * 50, ttl_hours=1, source="web_fetch")
        assert status == "created" and tokens > 50
        hit = c.get("https://X.dev/page")
        assert hit and hit.tier == "exact" and hit.entry_id == eid and hit.source == "web_fetch"
        assert hit.cost_tokens == hit.token_count  # no explicit cost -> content size
        _, status, _ = c.put("https://x.dev/page", "new body", cost_tokens=40_000)
        assert status == "replaced"
        hit = c.get("https://x.dev/page")
        assert hit.content == "new body" and hit.cost_tokens == 40_000
        assert c.get("https://x.dev/page", namespace="other") is None
        db.execute("UPDATE result_cache SET expires_at = '2000-01-01T00:00:00.000Z'")
        assert c.get("https://x.dev/page") is None
        c.put("forever", "kept", ttl_hours=0)
        assert db.query_one("SELECT expires_at FROM result_cache WHERE query = 'forever'")[0] is None
        # the expired row was purged by the put
        assert db.query_one("SELECT COUNT(*) FROM result_cache WHERE query LIKE 'https%'")[0] == 0
        db.close()


def test_case_and_punctuation_variants_hit_exact_tier():
    with temp_settings() as s:
        db = Database(s.db_path)
        c = _cache(db)
        c.put("What is the default port for Postgres?", "5432")
        for variant in ("what is the default port for postgres", "WHAT IS THE DEFAULT PORT FOR POSTGRES?!",
                        "  What is the default port for Postgres. "):
            hit = c.get(variant)
            assert hit and hit.tier == "exact" and hit.content == "5432", (variant, hit)
        # Entries stored under the old key (punctuation kept) still hit exactly, and re-putting replaces them.
        from tokendiet.result_cache.store import key_hash
        db.execute("UPDATE result_cache SET key_hash = ?, query = 'Old?' WHERE id = 1", (key_hash("old?"),))
        assert c.get("Old?").tier == "exact"
        c.put("Old?", "new")
        rows = db.query("SELECT content FROM result_cache WHERE query = 'Old?'")
        assert [r[0] for r in rows] == ["new"], rows
        db.close()


def test_default_threshold_follows_embedder():
    from tokendiet.result_cache.store import DEFAULT_SIMILARITY

    with temp_settings() as s:
        db = Database(s.db_path)
        assert s.similarity is None  # unset env -> per-embedder default
        auto = ResultCache(db, COUNTER, EmbedderRegistry("hashing", "m", Path("/tmp/td-models")))
        assert auto.threshold() == DEFAULT_SIMILARITY["hashing"] == 0.90
        fake = types.SimpleNamespace(model="fastembed:BAAI/bge-small-en-v1.5")
        auto.embedders._active = fake
        assert auto.threshold() == DEFAULT_SIMILARITY["fastembed"] == 0.92
        assert ResultCache(db, COUNTER, auto.embedders, 0.8).threshold() == 0.8  # env override wins
        db.close()
    with temp_settings(TOKENDIET_SIMILARITY="0.95") as s:
        assert s.similarity == 0.95


def test_calibration_reports_separation():
    from tokendiet.result_cache.calibrate import PAIRS, calibrate, render

    cal = calibrate(HashingEmbedder(), 0.90)
    assert len(cal.rows) == len(PAIRS) and cal.model == HASH_MODEL
    hits_at_suggested = cal.hits_at[cal.suggested]
    assert hits_at_suggested[1] == 0  # the suggestion never serves a near miss
    text = render(cal, 0.90)
    assert "<- current" in text and "suggested TOKENDIET_SIMILARITY=" in text
    buf = io.StringIO()
    with temp_settings() as s:
        saved = {k: os.environ.get(k) for k in ("TOKENDIET_HOME", "TOKENDIET_EMBEDDER")}
        os.environ.update(TOKENDIET_HOME=str(s.home), TOKENDIET_EMBEDDER="hashing")
        try:
            with redirect_stdout(buf):
                assert main(["cache-calibrate", "--json"]) == 0
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    assert json.loads(buf.getvalue())["model"] == HASH_MODEL


def test_semantic_tier_threshold_and_model_isolation():
    with temp_settings() as s:
        db = Database(s.db_path)
        c = _cache(db)
        c.put("react useEffect cleanup function", "Return a function from the effect; React calls it on unmount.")
        hit = c.get("useEffect cleanup in React", min_similarity=0.85)
        assert hit and hit.tier == "semantic" and 0.85 <= hit.similarity < 1.0, hit
        assert c.get("useEffect cleanup in React") is None            # default 0.90 is stricter
        assert c.get("useEffect cleanup in React", min_similarity=1.0) is None
        assert c.get("postgres logical replication setup", min_similarity=0.5) is None
        db.execute("UPDATE result_cache SET embedding_model = 'fastembed:other'")
        assert c.get("useEffect cleanup in React", min_similarity=0.85) is None  # never compare across models
        off = _cache(db, mode="off")
        assert off.get("react useEffect cleanup function").tier == "exact"
        tiers = [r[0] for r in db.query("SELECT tier FROM cache_events ORDER BY id")]
        assert tiers.count("miss") == 4 and tiers.count("semantic") == 0  # record_hit is the tool's job
        _raises(c.get, "x", "default", 0.2, contains="min_similarity")
        _raises(c.put, "", "x", contains="query")
        _raises(c.put, "q", "", contains="content")
        _raises(c.put, "q", "x", "bad ns!", contains="namespace")
        _raises(c.put, "q", "x", "default", -1, contains="ttl_hours")
        db.close()


def test_fastembed_path_and_fallbacks(tmp=Path("/tmp/td-models")):
    saved = sys.modules.get("fastembed")
    try:
        fake = types.ModuleType("fastembed")

        class TextEmbedding:
            def __init__(self, name, cache_dir):
                self.name = name

            def embed(self, texts):
                for t in texts:
                    yield [float(len(t)), 1.0, 0.5]

        fake.TextEmbedding = TextEmbedding
        sys.modules["fastembed"] = fake
        reg = EmbedderRegistry("auto", "fake-model", tmp)
        emb = reg.get()
        assert emb.model == "fastembed:fake-model" and len(emb.embed(["abc"])[0]) == 3

        class Broken:
            def __init__(self, *a, **k):
                raise OSError("offline")

        fake.TextEmbedding = Broken
        reg = EmbedderRegistry("fastembed", "fake-model", tmp)
        assert reg.get().model == HASH_MODEL and "failed to load" in reg.describe()

        sys.modules["fastembed"] = None  # makes `import fastembed` raise ImportError
        reg = EmbedderRegistry("auto", "fake-model", tmp)
        assert reg.get().model == HASH_MODEL and "not installed" in reg.describe()
        assert EmbedderRegistry("off", "m", tmp).get() is None
    finally:
        if saved is None:
            sys.modules.pop("fastembed", None)
        else:
            sys.modules["fastembed"] = saved


def test_hashing_embedder_is_deterministic_and_normalized():
    e = HashingEmbedder()
    a, b = e.embed(["pytest fixture scope", "pytest fixture scope"])
    assert a.tobytes() == b.tobytes()
    assert abs(sum(x * x for x in a) - 1.0) < 1e-4


def test_tools_stats_and_dashboard():
    with temp_settings() as s:
        server = create_server(s)
        assert server.registered["result_cache"] == ["cache_get", "cache_put", "cache_stats"]

        async def go():
            async with Client(server.mcp) as c:
                def text(r):
                    return "".join(x.text for x in r.content)
                r = await c.call_tool("cache_get", {"query": "pytest fixture scope"})
                assert "cache miss" in text(r)
                r = await c.call_tool("cache_put", {"query": "pytest fixture scope", "content": "Use scope='session' for expensive setup.",
                                                    "source": "subagent", "cost_tokens": 25000})
                assert text(r).startswith("cached #") and "expires in 168h" in text(r)
                r = await c.call_tool("cache_get", {"query": "pytest fixtures scope"})  # plural folds: exact miss, semantic hit
                assert "[cache hit: semantic" in text(r) and "scope='session'" in text(r), text(r)
                r = await c.call_tool("cache_get", {"query": "PYTEST fixture   scope"})
                assert "[cache hit: exact" in text(r)
                r = await c.call_tool("cache_stats", {})
                st = text(r)
                assert "lookups 3: 1 exact, 1 semantic, 1 miss (hit rate 67%)" in st, st
                assert "hash-ngram" in st
                r = await c.call_tool("diet_stats", {})
                d = text(r)
                assert "result_cache" in d and "cache: 3 lookups" in d and "1 cache entries" in d, d

        anyio.run(go)
        saved = server.runtime.db.query_one("SELECT SUM(tokens_saved) FROM cache_events")[0]
        assert saved > 2 * 24000, saved
        calls = server.runtime.db.query("SELECT baseline_tokens FROM tool_calls WHERE tool='cache_get' ORDER BY id")
        assert [r[0] for r in calls] == [None, 25000, 25000]
        server.runtime.db.close()

        out = io.StringIO()
        old = {k: os.environ.get(k) for k in ("TOKENDIET_HOME", "TOKENDIET_EMBEDDER")}
        os.environ["TOKENDIET_HOME"] = str(s.home)
        os.environ["TOKENDIET_EMBEDDER"] = "hashing"
        try:
            with redirect_stdout(out):
                assert main(["stats", "--json"]) == 0
                assert main(["stats", "--all"]) == 0
                assert main(["embed-warmup"]) == 0
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        text_out = out.getvalue()
        data = json.loads(text_out[: text_out.index("\n}\n") + 2])
        assert data["cache"]["semantic"] == 1 and data["usd_saved"] > 0
        assert "14-day saved" in text_out and "embedder ready: hash-ngram" in text_out
