from __future__ import annotations

from pathlib import Path

import anyio
from mcp.client import Client

from tokendiet.log_distiller import distill
from tokendiet.log_distiller.text import clean_lines, find_exit_code
from tokendiet.mcp_server import create_server
from tokendiet.tokens import TokenCounter

from tests._util import temp_settings

FIX = Path(__file__).parent / "fixtures"
COUNTER = TokenCounter("heuristic")

# fixture -> (expected format, lines that must survive, lines that must not)
CASES = {
    "pytest.log": ("pytest", [
        "8 failed, 1 passed", "AssertionError: total mismatch", "+5 more with the same error",
        "JSONDecodeError", "test_sample.py:4: in parse", "assert [1, 2, 3] == [1, 2, 4]",
    ], ["lots of captured output"]),
    "gha_pytest.log": ("pytest", ["8 failed, 1 passed", "test_sample.py:19: AssertionError"],
                       ["Requirement already satisfied", "Syncing repository"]),
    "python_traceback.log": ("python_traceback", [
        'crash.py", line 4, in load', "library frames", "JSONDecodeError: Expecting property name",
    ], ["decoder.py", "~~~^^"]),
    "jest.log": ("node_ts", ["Tests:       3 failed", "● adds", "Expected: 4", "Received: 3",
                             "+     3,", "SyntaxError: Expected property name", "lib.js:3:29"], []),
    "tsc.log": ("node_ts", ["error TS2322", "error TS2345", "error TS2561"], []),
    "playwright.log": ("playwright", ["1 failed", "applies coupon", 'Expected string: "$90.00"',
                                      'Received string: "$100.00"', "> 20 |", "checkout.spec.ts:20:52"],
                       ["attachment #1", "nav item 3", "×2"]),
    "gradle.log": ("gradle_java", ["BUILD FAILED in 14s", "> Task :app:compileJava FAILED",
                                   "OrderService.java:42: error: cannot find symbol",
                                   "symbol:   method findByCustomerId(long)", "OrderService.java:57"],
                   ["UP-TO-DATE", "--scan"]),
    "maven.log": ("gradle_java", ["BUILD FAILURE", "Tests run: 4, Failures: 1, Errors: 1",
                                  "expected: <107.0> but was: <100.0>",
                                  "InvoiceServiceTest.totalIncludesTax(InvoiceServiceTest.java:31)",
                                  "TaxCalculator.rateFor(TaxCalculator.java:18)", "framework frames"],
                  ["Downloading from central", "Re-run Maven", "NodeTestTask"]),
    "docker_buildkit.log": ("docker_ci", ["No matching distribution found for torch==9.9.9",
                                          "failed to solve", "7 | >>> RUN pip install"],
                            ["package12-", "load build definition"]),
    "status_runner.log": ("status_lines", [
        "14 of 18 files passed; failed: test_alerts.py", "FAIL test_cli.py  (2 failed)",
        "FAIL rescore re-applies the current config", "{'applied_at': None",
        "FAIL REJECT    Technical Account Manager", "+7 more failures here", "17 failed, 50 passed",
    ], ["ok   load_config", "WARNING in webapp", "ok   test_mcp.py", "dashboard_import_endpoint"]),
    "service.log": ("generic_log", ["Connection refused: postgres://db:5432", "×10 in log",
                                    "CRITICAL app.main Giving up", "worker exited with code 3"],
                    ["/api/items/200 "]),
}


def test_fixtures_distill_to_root_cause():
    for name, (fmt, must, must_not) in CASES.items():
        raw = (FIX / name).read_text(encoding="utf-8")
        d = distill(raw, max_lines=60)
        assert d.format == fmt, (name, d.format, d.scores)
        for needle in must:
            assert needle in d.text, f"{name}: missing {needle!r}\n{d.text}"
        for needle in must_not:
            assert needle not in d.text, f"{name}: kept noise {needle!r}\n{d.text}"
        assert d.output_lines <= 60, (name, d.output_lines)
        if len(raw.splitlines()) > 100:
            ratio = COUNTER.count(d.text) / COUNTER.count(raw)
            assert ratio < 0.35, f"{name}: only reduced to {ratio:.0%}"


def test_exit_codes():
    assert distill((FIX / "docker_buildkit.log").read_text(encoding="utf-8")).exit_code == 1
    assert distill((FIX / "gha_pytest.log").read_text(encoding="utf-8")).exit_code == 1
    assert distill((FIX / "service.log").read_text(encoding="utf-8")).exit_code == 3
    assert find_exit_code(["npm ERR! code ELIFECYCLE", "npm ERR! errno 2", "Command failed with exit code 2."]) == 2
    assert find_exit_code(["all good"]) is None


def test_max_lines_budget_is_respected_and_priority_kept():
    raw = (FIX / "maven.log").read_text(encoding="utf-8")
    for budget in (10, 15, 25):
        d = distill(raw, max_lines=budget)
        assert d.output_lines <= budget, (budget, d.output_lines, d.text)
        assert "BUILD FAILURE" in d.text  # Result section has top priority
    small = distill(raw, max_lines=10).text
    assert "omitted" in small or "… +" in small


def test_format_hint_override_and_validation():
    raw = (FIX / "pytest.log").read_text(encoding="utf-8")
    assert distill(raw, format_hint="generic_log").format == "generic_log"
    for bad in ({"format_hint": "cobol"}, {"max_lines": 5}, {"context": 99}):
        try:
            distill(raw, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_cleaning_ansi_progress_and_timestamps():
    raw = "\x1b[31mERROR\x1b[0m boom\nDownloading 10%\rDownloading 50%\rDownloading 100%\n2026-01-01T10:00:00.123Z hello\n" + "x" * 5000
    lines = clean_lines(raw)
    assert lines[0] == "ERROR boom"
    assert lines[1] == "Downloading 100%"
    assert lines[2] == "hello"
    assert len(lines[3]) <= 300 and "(+" in lines[3]


def test_python_chained_recursive_and_duplicate_tracebacks():
    frame = '  File "/app/rec.py", line 2, in f\n    return f(n - 1)\n'
    tb = (
        "Traceback (most recent call last):\n"
        '  File "/app/main.py", line 9, in <module>\n    load()\n'
        "KeyError: 'cfg'\n\n"
        "During handling of the above exception, another exception occurred:\n\n"
        "Traceback (most recent call last):\n"
        '  File "/app/main.py", line 11, in <module>\n    f(5000)\n'
        + frame * 3 + "  [Previous line repeated 996 more times]\n"
        "RecursionError: maximum recursion depth exceeded\n"
    )
    d = distill(tb + "\nretrying\n" + tb)
    assert d.format == "python_traceback"
    assert "During handling of the above exception" in d.text
    assert "RecursionError" in d.text and "Previous line repeated 996" in d.text
    assert "[×3]" in d.text  # identical recursive frames collapsed
    assert "same traceback ×2" in d.text


def test_empty_and_short_inputs():
    assert "empty input" in distill("").text
    d = distill("compiling...\ndone")
    assert "done" in d.text and d.format == "generic_log"


def test_http_dump_headers_dropped():
    raw = "\n".join([
        "> GET /v1/orders HTTP/1.1", "> Host: api.local", "> Accept: */*", "",
        "< HTTP/1.1 500 Internal Server Error", "< Content-Type: application/json", "< X-Request-Id: abc",
        "", '{"error":"db timeout"}',
    ] * 3)
    d = distill(raw)
    assert "HTTP/1.1 500" in d.text and "X-Request-Id" not in d.text


def test_tool_file_path_claims_baseline_inline_does_not():
    with temp_settings() as s:
        server = create_server(s)
        assert server.registered["log_distiller"] == ["distill_log", "run_and_distill"]

        async def go():
            async with Client(server.mcp) as c:
                def text(r):
                    return "".join(x.text for x in r.content)
                r = await c.call_tool("distill_log", {"raw_text_or_file_path": str(FIX / "maven.log")})
                assert "BUILD FAILURE" in text(r)
                r = await c.call_tool("distill_log", {"raw_text_or_file_path": (FIX / "tsc.log").read_text(encoding="utf-8")})
                assert "TS2322" in text(r)
                r = await c.call_tool("distill_log", {"raw_text_or_file_path": "/no/such/build.log"})
                assert r.is_error and "no such file" in text(r)

        anyio.run(go)
        rows = server.runtime.db.query("SELECT baseline_tokens, tokens_saved, ok FROM tool_calls WHERE tool='distill_log' ORDER BY id")
        assert rows[0]["baseline_tokens"] > 2000 and rows[0]["tokens_saved"] > 1500, dict(rows[0])
        assert rows[1]["baseline_tokens"] is None
        assert rows[2]["ok"] == 0
        server.runtime.db.close()


def _ok_lines(n: int) -> list[str]:
    return [f"ok   check_{i} handles the error path when the token is missing" for i in range(n)]


def test_all_passing_logs_are_summarised():
    # job-agent style: one ok line per check, error-ish words in names, expected-error chatter.
    log = "\n".join(_ok_lines(40) + [
        "[2026-12-12 22:13:20,542] WARNING in webapp: jobagent no-such-command failed: usage: jobagent [-h]",
        "jobagent: error: argument command: invalid choice: 'no-such-command'",
        "", "all passed"])
    d = distill(log)
    assert d.text.splitlines()[0].startswith("[distill: ") and "all passed" in d.text.splitlines()[0], d.text
    assert "(40 passing lines collapsed)" in d.text and "check_7" not in d.text, d.text
    assert "invalid choice" in d.text  # other output is kept, briefly
    assert d.output_lines <= 8, d.text

    unittest_log = "\n".join([f"test_{i} (tests.T.test_{i}) ... ok" for i in range(30)]
                             + ["-" * 70, "Ran 30 tests in 0.40s", "", "OK"])
    d = distill(unittest_log)
    assert "all passed" in d.text and "Ran 30 tests" in d.text and d.output_lines <= 6, d.text

    # An exit code of 0 from the runner is enough even without a summary line.
    d = distill("\n".join(_ok_lines(10) + ["done"]), exit_code=0)
    assert "all passed" in d.text and "exit 0" in d.text, d.text


def test_failing_or_unknown_logs_are_not_called_passing():
    fail = "\n".join(_ok_lines(10) + ["FAIL test_mcp.py", "Traceback (most recent call last):",
                                      '  File "t.py", line 3, in <module>', "AssertionError: boom",
                                      "", "15 of 18 files passed; failed: test_mcp.py"])
    d = distill(fail)
    assert "all passed" not in d.text and "AssertionError: boom" in d.text, d.text
    # Summary says everything passed but the process exited non-zero: trust the exit code.
    d = distill("\n".join(_ok_lines(10) + ["all passed"]), exit_code=1)
    assert "all passed |" not in d.text.splitlines()[0], d.text
    # ok lines with no summary and no exit code: not enough evidence.
    d = distill("\n".join(_ok_lines(10)))
    assert "all passed" not in d.text.splitlines()[0], d.text
    # pytest "1 failed, 9 passed" must not read as passing.
    d = distill("\n".join([f"t.py::test_{i} PASSED" for i in range(9)] + ["t.py::test_x FAILED",
                                                                          "==== 1 failed, 9 passed in 0.2s ===="]))
    assert "all passed |" not in d.text.splitlines()[0], d.text


def test_status_lines_tap_and_crashed_file():
    tap = "\n".join(["1..5", "ok 1 - parses config", "ok 2 - loads db", "not ok 3 - rejects bad input",
                     "  # expected 400, got 200", "ok 4 - exports csv", "ok 5 - cleans up", "# tests 5",
                     "# pass 4", "# fail 1"])
    d = distill(tap)
    assert d.format == "status_lines", d.scores
    assert "not ok 3 - rejects bad input" in d.text and "expected 400, got 200" in d.text, d.text
    assert "loads db" not in d.text, d.text

    # A test file that crashes on import has no FAIL line of its own: keep its traceback.
    crash = "\n".join(["ok   test_a.py", "ok   test_b.py", "FAIL test_c.py", "Traceback (most recent call last):",
                       '  File "/repo/tests/test_c.py", line 3, in <module>', "    import httpx",
                       "ModuleNotFoundError: No module named 'httpx'", "ok   test_d.py", "",
                       "3 of 4 files passed; failed: test_c.py"])
    d = distill(crash)
    assert d.format == "status_lines", d.scores
    for needle in ("FAIL test_c.py", "No module named 'httpx'", "3 of 4 files passed"):
        assert needle in d.text, f"missing {needle!r}\n{d.text}"
    assert "ok   test_a.py" not in d.text, d.text
