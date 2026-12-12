"""Savings dashboard shared by `python -m tokendiet stats` and the diet_stats tool."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from tokendiet.db import Database

_BARS = "·▁▂▃▄▅▆▇█"  # "·" = no savings that day
MODULE_ORDER = ("context_pruner", "log_distiller", "memory_hub", "result_cache", "core")


def collect(db: Database, days: int | None) -> dict[str, Any]:
    if days is not None and days <= 0:
        raise ValueError("days must be positive")
    where = "WHERE ts >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)" if days else ""
    params: tuple = (f"-{int(days)} days",) if days else ()
    and_where = where.replace("WHERE", "AND") if where else ""

    modules = db.savings_by_module(days)
    totals = db.query_one(
        f"""SELECT COUNT(*) AS calls, COALESCE(SUM(tokens_saved), 0) AS saved,
                   COALESCE(SUM(COALESCE(baseline_tokens, 0)), 0) AS baseline,
                   COALESCE(SUM(CASE WHEN baseline_tokens IS NOT NULL THEN output_tokens END), 0) AS claimed_output,
                   COALESCE(SUM(ok = 0), 0) AS errors
            FROM tool_calls {where}""",
        params,
    )
    top = db.query(
        f"""SELECT module, tool, COUNT(*) AS calls, SUM(tokens_saved) AS saved
            FROM tool_calls WHERE baseline_tokens IS NOT NULL {and_where}
            GROUP BY module, tool ORDER BY saved DESC LIMIT 5""",
        params,
    )
    daily_rows = db.query(
        """SELECT substr(ts, 1, 10) AS day, SUM(tokens_saved) AS saved FROM tool_calls
           WHERE ts >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '-13 days') GROUP BY day"""
    )
    today = date.fromisoformat(db.query_one("SELECT date('now')")[0])
    by_day = {r["day"]: int(r["saved"] or 0) for r in daily_rows}
    daily = [(d.isoformat(), by_day.get(d.isoformat(), 0)) for d in (today - timedelta(days=13 - i) for i in range(14))]

    cache = db.query_one(
        f"""SELECT COUNT(*) AS lookups, COALESCE(SUM(tier = 'exact'), 0) AS exact,
                   COALESCE(SUM(tier = 'semantic'), 0) AS semantic, COALESCE(SUM(tier = 'miss'), 0) AS miss
            FROM cache_events {where}""",
        params,
    )
    inventory = {
        "memories": db.query_one("SELECT COUNT(*) FROM memories")[0],
        "memory_projects": db.query_one("SELECT COUNT(DISTINCT scope) FROM memories WHERE scope != 'global'")[0],
        "cache_entries": db.query_one(
            "SELECT COUNT(*) FROM result_cache WHERE expires_at IS NULL OR expires_at > strftime('%Y-%m-%dT%H:%M:%fZ','now')"
        )[0],
        "ast_files": db.query_one("SELECT COUNT(DISTINCT file_path) FROM ast_cache")[0],
    }
    runs = db.query_one(
        f"""SELECT COUNT(*) AS runs, COALESCE(SUM(allowed = 0), 0) AS denied,
                   COALESCE(SUM(allowed = 1 AND exit_code != 0), 0) AS failed
            FROM command_runs {where}""",
        params,
    )
    return {
        "days": days,
        "totals": dict(totals),
        "modules": modules,
        "top_tools": [dict(r) for r in top],
        "daily": daily,
        "cache": dict(cache),
        "inventory": inventory,
        "runs": dict(runs),
    }


def sparkline(values: list[int]) -> str:
    peak = max(values) if values else 0
    if peak <= 0:
        return _BARS[0] * len(values)
    return "".join(_BARS[min(8, max(1, round(v / peak * 8))) if v > 0 else 0] for v in values)


def _k(n: int) -> str:
    n = int(n or 0)
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if abs(n) >= 10_000:
        return f"{n / 1000:.0f}k"
    return f"{n:,}"


def render(data: dict[str, Any], usd_per_mtok: float, tokenizer: str) -> str:
    days = data["days"]
    t = data["totals"]
    window = f"last {days}d" if days else "all time"
    if not t["calls"]:
        return f"token-diet ({window}): no tool calls recorded yet."
    saved = int(t["saved"])
    usd = saved / 1_000_000 * usd_per_mtok
    ratio = (1 - t["claimed_output"] / t["baseline"]) if t["baseline"] else 0.0
    lines = [
        f"token-diet — {window} · {tokenizer} · ${usd_per_mtok:.2f}/Mtok",
        f"saved {_k(saved)} tokens (~${usd:,.2f}) across {t['calls']:,} calls; "
        f"output was {ratio:.0%} smaller than the baseline where a tool claimed one"
        + (f"; {t['errors']} errors" if t["errors"] else ""),
        "",
        f"{'module':<16}{'calls':>7}{'saved':>9}{'out':>8}{'avg ms':>8}",
    ]
    mods = sorted(data["modules"], key=lambda r: MODULE_ORDER.index(r["module"]) if r["module"] in MODULE_ORDER else 99)
    for r in mods:
        lines.append(f"{r['module']:<16}{r['calls']:>7}{_k(r['tokens_saved']):>9}{_k(r['output_tokens']):>8}{r['avg_ms'] or 0:>8}")
    if data["top_tools"]:
        lines.append("")
        lines.append("top tools: " + ", ".join(f"{r['tool']} {_k(r['saved'])}" for r in data["top_tools"] if (r["saved"] or 0) > 0))
    daily = data["daily"]
    lines.append(f"14-day saved  {sparkline([v for _, v in daily])}  {daily[0][0][5:]}…{daily[-1][0][5:]}, peak {_k(max(v for _, v in daily))}")

    c = data["cache"]
    if c["lookups"]:
        hits = c["exact"] + c["semantic"]
        lines.append(f"cache: {c['lookups']} lookups, {hits / c['lookups']:.0%} hit ({c['exact']} exact, {c['semantic']} semantic)")
    inv = data["inventory"]
    lines.append(
        f"stored: {inv['memories']} memories ({inv['memory_projects']} projects), {inv['cache_entries']} cache entries, "
        f"{inv['ast_files']} parsed files"
    )
    r = data["runs"]
    if r["runs"]:
        lines.append(f"run_and_distill: {r['runs']} runs, {r['failed']} non-zero exits, {r['denied']} denied by allowlist")
    return "\n".join(lines)
