from __future__ import annotations

from pathlib import Path

from tokendiet.config import ConfigError, Settings
from tokendiet.tokens import HEURISTIC_NAME, TokenCounter, heuristic_count


def test_settings_defaults():
    s = Settings.from_env({"HOME": "/tmp/x"})
    assert s.db_path.name == "state.db"
    assert s.db_path.parent == s.home
    assert s.tokenizer == "heuristic"
    assert s.usd_per_mtok == 3.0


def test_settings_overrides(tmp=Path("/tmp/td-cfg")):
    s = Settings.from_env({"TOKENDIET_HOME": str(tmp), "TOKENDIET_DB": str(tmp / "x.db"),
                           "TOKENDIET_USD_PER_MTOK": "15", "TOKENDIET_LOG_LEVEL": "debug"})
    assert s.db_path == (tmp / "x.db").resolve()
    assert s.usd_per_mtok == 15.0
    assert s.log_level == "DEBUG"


def test_settings_rejects_bad_values():
    for env in ({"TOKENDIET_TOKENIZER": "gpt"}, {"TOKENDIET_USD_PER_MTOK": "cheap"},
                {"TOKENDIET_USD_PER_MTOK": "-1"}, {"TOKENDIET_LOG_LEVEL": "LOUD"}):
        try:
            Settings.from_env(env)
        except ConfigError:
            continue
        raise AssertionError(f"accepted {env}")


def test_heuristic_basics():
    assert heuristic_count("") == 0
    assert heuristic_count("hello") == 1
    assert heuristic_count("hello world") == 2
    # long identifiers split into several tokens
    assert heuristic_count("calculate_total_revenue_for_quarter") >= 6
    # monotonic: more text never counts fewer tokens
    text = "def f(x):\n    return x + 1\n"
    assert heuristic_count(text * 10) > heuristic_count(text) * 9


def test_heuristic_ratio_is_plausible():
    # English prose runs ~4-5 chars/token on BPE tokenizers; code ~3-4.
    prose = ("The quick brown fox jumps over the lazy dog while the server logs every call. " * 20)
    ratio = len(prose) / heuristic_count(prose)
    assert 3.5 <= ratio <= 6.0, ratio


def test_counter_heuristic_and_obj():
    c = TokenCounter("heuristic")
    assert c.name == HEURISTIC_NAME
    assert c.count(None) == 0
    assert c.count_obj({"a": "hello"}) > 0
    assert c.count_obj(None) == 0


def test_counter_tiktoken_falls_back():
    # Either tiktoken loads (cached encoding) or we fall back; never raises.
    c = TokenCounter("tiktoken", cache_dir="/tmp/td-tiktoken-test")
    assert c.name in (HEURISTIC_NAME, "tiktoken:cl100k_base")
    assert c.count("hello world") >= 2


def test_counter_rejects_unknown_mode():
    try:
        TokenCounter("bogus")
    except ValueError:
        return
    raise AssertionError("accepted bogus mode")
