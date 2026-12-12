from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import anyio
from mcp.client import Client

from tokendiet.context_pruner import languages
from tokendiet.context_pruner.diff import DiffError, smart_diff
from tokendiet.context_pruner.skeleton import build_skeleton, find_symbols, render_symbol
from tokendiet.context_pruner.symbols import SymbolIndex, extract
from tokendiet.db import Database
from tokendiet.mcp_server import create_server
from tokendiet.tokens import TokenCounter

from tests._util import temp_settings

REQUIRES = ["tree_sitter", "tree_sitter_python", "tree_sitter_typescript", "tree_sitter_go", "tree_sitter_rust", "tree_sitter_java"]

CODE = Path(__file__).parent / "fixtures" / "code"
COUNTER = TokenCounter("heuristic")


def _syms(name: str) -> dict[str, object]:
    src = (CODE / name).read_bytes()
    symbols, imports = extract(src, languages.language_for(name))
    return {"symbols": {s.qualname: s for s in symbols}, "imports": imports}


def test_python_extraction():
    r = _syms("orders.py")
    s = r["symbols"]
    assert set(s) == {"Order", "Order.total", "Order.path", "Order._private", "fetch"}
    assert s["Order"].signature == "@dataclass class Order(Base)" and s["Order"].doc == "An order."
    assert s["Order.total"].kind == "method" and s["Order.total"].doc == "Sum with tax."
    assert s["Order.path"].start_line == 17 and s["Order.path"].def_line == 18  # decorator included
    assert s["fetch"].signature == "async def fetch(url: str, timeout: int = 5) -> dict[str, Any]"
    names = [i.names for i in r["imports"]]
    assert names == [["os"], ["js"], ["Path"], ["Any", "Opt"], ["helper"]]


def test_typescript_extraction():
    s = _syms("foo.ts")["symbols"]
    assert s["Foo"].signature.startswith("export class Foo<T> extends Bar") and s["Foo"].doc == "Doc for Foo"
    assert s["Foo.get"].kind == "method" and s["Foo.get"].doc == "get it"
    assert s["handler"].kind == "function" and s["handler"].doc == "handles requests"
    assert {"Shape", "Shape.area", "ID", "main", "Color", "Foo.constructor"} <= set(s)


def test_go_rust_java_extraction():
    go = _syms("server.go")
    assert go["symbols"]["Server.Start"].signature == "func (s *Server) Start(port int) error"
    assert go["symbols"]["Server"].kind == "struct" and go["symbols"]["Server"].doc == "Server does things."
    assert [i.names for i in go["imports"]] == [["fmt"], ["log"], ["z"]]
    rs = _syms("point.rs")
    assert {"P", "impl Disp for P", "P.fmt", "run", "T", "T.t"} <= set(rs["symbols"])
    assert [i.names for i in rs["imports"]] == [["io", "Read"], ["Disp"]]
    jv = _syms("E.java")
    assert jv["symbols"]["E.names"].signature.startswith("@Override public List<String> names(int n)")
    assert jv["symbols"]["E.K.k"].kind == "method" and jv["symbols"]["E.E"].kind == "constructor"
    assert [i.names for i in jv["imports"]] == [["List"], ["max"], ["*"]]


def test_cache_hit_invalidate_and_cross_path_reuse():
    with temp_settings() as s, tempfile.TemporaryDirectory() as tmp:
        db = Database(s.db_path)
        idx = SymbolIndex(db, COUNTER)
        f = Path(tmp) / "orders.py"
        shutil.copy(CODE / "orders.py", f)
        a, _ = idx.load(f)
        b, _ = idx.load(f)
        assert not a.cached and b.cached and a.sha256 == b.sha256
        f.write_text(f.read_text() + "\ndef added():\n    pass\n")
        c, _ = idx.load(f)
        assert not c.cached and "added" in {x.qualname for x in c.symbols}
        assert db.query_one("SELECT COUNT(*) FROM ast_cache WHERE file_path = ?", (str(f.resolve()),))[0] == 1
        copy = Path(tmp) / "copy.py"
        shutil.copy(f, copy)
        d, _ = idx.load(copy)
        assert d.cached  # same content hash under a new path
        db.close()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout


def _make_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "node_modules" / "lib").mkdir(parents=True)
    (repo / "secret").mkdir()
    shutil.copy(CODE / "orders.py", repo / "src" / "orders.py")
    shutil.copy(CODE / "foo.ts", repo / "src" / "foo.ts")
    (repo / "node_modules" / "lib" / "index.js").write_text("function hidden() {}\n")
    (repo / "secret" / "keys.py").write_text("def leak(): pass\n")
    (repo / ".gitignore").write_text("secret/\nnode_modules/\n")
    (repo / "README.md").write_text("# demo\n")
    (repo / "fmt.py").write_text("def f(x):\n    return x+1\n")
    (repo / "package-lock.json").write_text('{"lockfileVersion": 3}\n')
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


def test_skeleton_respects_gitignore_glob_private_and_limits():
    with temp_settings() as s, tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp))
        idx = SymbolIndex(Database(s.db_path), COUNTER)
        res = build_skeleton(idx, repo)
        t = res.text
        assert "orders.py (" in t and "def total(self, tax: float = 0.1) -> float  # Sum with tax." in t
        assert "README.md" in t and "secret" not in t and "hidden" not in t
        assert "_private" not in t
        assert res.baseline_tokens > COUNTER.count(t)
        assert "_private" in build_skeleton(idx, repo, include_private=True).text
        only_ts = build_skeleton(idx, repo, glob_filter="*.ts").text
        assert "foo.ts" in only_ts and "orders.py" not in only_ts
        assert "more files" in build_skeleton(idx, repo, max_files=2).text
        again = build_skeleton(idx, repo)
        assert again.files_cached == again.files_parsed > 0


def test_read_symbol_with_context_and_minimal_imports():
    with temp_settings() as s:
        idx = SymbolIndex(Database(s.db_path), COUNTER)
        fs, data = idx.load(CODE / "orders.py")
        [sym] = find_symbols(fs, "Order.path")
        out = render_symbol(fs, data, sym, True, "orders.py")
        assert "from pathlib import Path" in out and "import os" in out
        assert "import json as js" not in out and "helper" not in out  # unused by this method
        assert "class Order(Base):" in out and "    ..." in out
        assert "def total" not in out
        [fetch] = find_symbols(fs, "fetch")
        out = render_symbol(fs, data, fetch, True, "orders.py")
        assert "import json as js" in out and "from .util import helper" in out and "from typing import Any" in out
        go, gdata = idx.load(CODE / "server.go")
        [start] = find_symbols(go, "Server::Start")
        assert 'import "fmt"' in render_symbol(go, gdata, start, True, "server.go")
        assert find_symbols(fs, "nope") == []


def test_smart_diff_filters_noise():
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp))
        orders = repo / "src" / "orders.py"
        orders.write_text(orders.read_text().replace("(1 + tax)", "(1 + tax) * discount"))
        (repo / "fmt.py").write_text("def f(x):\n        return x+1\n\n\n")  # whitespace only
        (repo / "package-lock.json").write_text('{"lockfileVersion": 3, "packages": {%s}}\n' % ",".join(f'"p{i}": {{"v": "{i}"}}' for i in range(2000)))
        (repo / "dist").mkdir()
        (repo / "dist" / "app.min.js").write_text("var a=1;" * 3000)
        (repo / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 10)
        _git(repo, "add", "dist", "logo.png")
        (repo / "new_untracked.py").write_text("x = 1\n")
        res = smart_diff(repo)
        t = res.text
        assert "### src/orders.py (modified, +1 -1)" in t and "* discount" in t
        assert "package-lock.json (lockfile" in t and "dist/app.min.js (generated" in t
        assert "logo.png (binary" in t and "fmt.py (whitespace-only" in t
        assert "p1999" not in t and "var a=1" not in t
        assert "new_untracked.py" in t
        assert COUNTER.count(res.raw_diff) > COUNTER.count(t) * 10
        staged = smart_diff(repo, staged_only=True).text
        assert "src/orders.py" not in staged and "logo.png" in staged
        for bad in ("--output=/tmp/x", "HEAD..main", "no-such-branch", "a b"):
            try:
                smart_diff(repo, bad)
            except DiffError:
                continue
            raise AssertionError(f"accepted base_ref {bad!r}")
        try:
            smart_diff(Path(tmp))  # not a repo
        except DiffError:
            pass
        else:
            raise AssertionError("diffed a non-repo")


def test_missing_grammar_degrades_gracefully():
    original = languages.SPECS["go"]
    languages.SPECS["go"] = languages.LangSpec(**{**original.__dict__, "package": "tree_sitter_nonexistent"})
    from tokendiet.context_pruner import symbols
    symbols._local.__dict__.pop("parsers", None)
    try:
        with temp_settings() as s, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(CODE / "server.go", root / "server.go")
            shutil.copy(CODE / "orders.py", root / "orders.py")
            res = build_skeleton(SymbolIndex(Database(s.db_path), COUNTER), root)
            assert "go grammar not installed" in res.text and "class Order" in res.text
    finally:
        languages.SPECS["go"] = original
        symbols._local.__dict__.pop("parsers", None)


def test_tools_end_to_end():
    with temp_settings() as s, tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp))
        (repo / "src" / "orders.py").write_text((repo / "src" / "orders.py").read_text() + "\n# touched\n")
        server = create_server(s)
        assert server.registered["context_pruner"] == ["repo_skeleton", "read_symbol", "smart_diff"]

        async def go():
            async with Client(server.mcp) as c:
                def text(r):
                    return "".join(x.text for x in r.content)
                tools = {t.name: t for t in (await c.list_tools()).tools}
                assert "Rust" in tools["repo_skeleton"].description
                r = await c.call_tool("repo_skeleton", {"root_dir": str(repo)})
                assert "class Order" in text(r)
                r = await c.call_tool("read_symbol", {"file_path": str(repo / "src" / "orders.py"), "symbol_name": "fetch"})
                assert "async def fetch" in text(r) and not r.is_error
                r = await c.call_tool("read_symbol", {"file_path": str(repo / "src" / "orders.py"), "symbol_name": "nope"})
                assert r.is_error and "Order.total" in text(r)
                r = await c.call_tool("read_symbol", {"file_path": str(repo / "README.md"), "symbol_name": "x"})
                assert r.is_error and "no grammar" in text(r)
                r = await c.call_tool("smart_diff", {"repo_path": str(repo)})
                assert "# touched" in text(r)
                r = await c.call_tool("smart_diff", {"repo_path": str(repo), "base_ref": "-rf"})
                assert r.is_error

        anyio.run(go)
        rows = {r["tool"]: dict(r) for r in server.runtime.db.query(
            "SELECT tool, baseline_tokens, output_tokens FROM tool_calls WHERE module='context_pruner' AND ok=1")}
        assert rows["read_symbol"]["baseline_tokens"] > rows["read_symbol"]["output_tokens"]
        assert rows["repo_skeleton"]["baseline_tokens"] > 0
        server.runtime.db.close()


def test_smart_diff_total_output_budget():
    with tempfile.TemporaryDirectory() as tmp:
        repo = _make_repo(Path(tmp))
        for i in range(30):
            (repo / f"mod_{i:02d}.py").write_text("".join(f"value_{j} = {j}\n" for j in range(80)))
        _git(repo, "add", ".")
        _git(repo, "commit", "-qm", "more")
        for i in range(30):
            p = repo / f"mod_{i:02d}.py"
            p.write_text(p.read_text().replace(" = ", " = 1 + "))
        res = smart_diff(repo, max_total_lines=400)
        lines = res.text.splitlines()
        shown = [ln for ln in lines if ln.startswith("### ")]
        listed = [ln for ln in lines if ln.startswith("- mod_")]
        assert 2 <= len(shown) < 30 and len(shown) + len(listed) == 30, (len(shown), len(listed))
        body_end = lines.index("## not shown (output budget; diff these paths individually or raise max_total_lines)")
        assert body_end <= 401, body_end
        assert "not shown (output budget 400 lines)" in lines[0]
        assert all("(modified, +80 -80)" in ln for ln in listed)
        # Default cap keeps the whole output well under what a client will display.
        assert len(smart_diff(repo).text.splitlines()) < 700
        try:
            smart_diff(repo, max_total_lines=10)
        except DiffError as exc:
            assert "max_total_lines" in str(exc)
        else:
            raise AssertionError("accepted max_total_lines=10")
