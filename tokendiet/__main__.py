"""CLI: python -m tokendiet <command>

    mcp         run the MCP server over stdio (what clients launch)
    init        create/upgrade ~/.tokendiet/state.db and print where it is
    stats         savings dashboard across all modules (--json for raw numbers)
    embed-warmup  fetch/load the local embedding model for the semantic cache
    cache-calibrate  measure paraphrase vs near-miss similarity to pick TOKENDIET_SIMILARITY
    mcp-setup   print or install client config for Claude Desktop, Claude Code, Cursor
"""

from __future__ import annotations

import argparse
import json
import sys

from tokendiet import __version__
from tokendiet.config import ConfigError, Settings
from tokendiet.db import Database, DatabaseError


def _cmd_mcp(_: argparse.Namespace, settings: Settings) -> int:
    from tokendiet.mcp_server import run_stdio  # keep `init`/`stats` free of the mcp import

    run_stdio(settings)
    return 0


def _cmd_init(_: argparse.Namespace, settings: Settings) -> int:
    settings.ensure_home()
    db = Database(settings.db_path)
    try:
        print(f"state db: {settings.db_path} (schema v{db.schema_version()})")
    finally:
        db.close()
    return 0


def _cmd_stats(args: argparse.Namespace, settings: Settings) -> int:
    from tokendiet import dashboard

    if not settings.db_path.exists():
        print(f"no database at {settings.db_path} yet; run `python -m tokendiet init`")
        return 0
    db = Database(settings.db_path)
    try:
        data = dashboard.collect(db, None if args.all else args.days)
    finally:
        db.close()
    if args.json:
        data["usd_per_mtok"] = settings.usd_per_mtok
        data["usd_saved"] = round(int(data["totals"]["saved"]) / 1_000_000 * settings.usd_per_mtok, 4)
        print(json.dumps(data, indent=2))
    else:
        print(dashboard.render(data, settings.usd_per_mtok, settings.tokenizer))
    return 0


def _cmd_warmup(_: argparse.Namespace, settings: Settings) -> int:
    from tokendiet.result_cache.embeddings import EmbedderRegistry

    settings.ensure_home()
    registry = EmbedderRegistry(settings.embedder, settings.embed_model, settings.home / "models")
    embedder = registry.get()
    if embedder is None:
        print("semantic tier is off (TOKENDIET_EMBEDDER=off)")
        return 0
    dim = len(embedder.embed(["warmup"])[0])
    print(f"embedder ready: {registry.describe()} ({dim} dims)")
    return 0


def _cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    from tokendiet.result_cache.calibrate import calibrate, render
    from tokendiet.result_cache.embeddings import EmbedderRegistry

    settings.ensure_home()
    registry = EmbedderRegistry(settings.embedder, settings.embed_model, settings.home / "models")
    embedder = registry.get()
    if embedder is None:
        print("semantic tier is off (TOKENDIET_EMBEDDER=off)")
        return 0
    from tokendiet.result_cache.store import DEFAULT_SIMILARITY

    current = settings.similarity
    if current is None:
        current = DEFAULT_SIMILARITY["fastembed" if embedder.model.startswith("fastembed:") else "hashing"]
    cal = calibrate(embedder, current)
    if args.json:
        print(json.dumps({"model": cal.model, "min_hit": cal.min_hit, "max_miss": cal.max_miss,
                          "suggested": cal.suggested, "current": current,
                          "rows": [{"sim": s, "should_hit": ok, "a": a, "b": b} for s, ok, a, b in cal.rows]},
                         indent=2))
    else:
        print(render(cal, current))
        if registry.describe() != cal.model:
            print(f"note: {registry.describe()}")
    return 0


def _cmd_setup(args: argparse.Namespace, _: Settings) -> int:
    from tokendiet.setup_clients import CLIENTS, run

    clients = list(CLIENTS) if args.client == "all" else [args.client]
    return run(clients, write=args.write)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tokendiet", description="Local-first token reduction for MCP clients.")
    parser.add_argument("--version", action="version", version=f"token-diet {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("mcp", help="run the MCP server over stdio").set_defaults(func=_cmd_mcp)
    sub.add_parser("init", help="create or upgrade the state database").set_defaults(func=_cmd_init)

    stats = sub.add_parser("stats", help="savings dashboard across all modules")
    window = stats.add_mutually_exclusive_group()
    window.add_argument("--days", type=int, default=30, help="look-back window (default 30)")
    window.add_argument("--all", action="store_true", help="all recorded calls")
    stats.add_argument("--json", action="store_true", help="machine-readable output")
    stats.set_defaults(func=_cmd_stats)

    sub.add_parser(
        "embed-warmup", help="download/load the local embedding model now instead of on the first cache_get"
    ).set_defaults(func=_cmd_warmup)

    calib = sub.add_parser(
        "cache-calibrate", help="show paraphrase vs near-miss similarity for the active embedder"
    )
    calib.add_argument("--json", action="store_true", help="machine-readable output")
    calib.set_defaults(func=_cmd_calibrate)

    setup = sub.add_parser("mcp-setup", help="print or install client MCP config")
    setup.add_argument(
        "--client",
        choices=("claude-desktop", "claude-code", "cursor", "all"),
        default="all",
    )
    setup.add_argument("--write", action="store_true", help="install into the client's config (backs up first)")
    setup.set_defaults(func=_cmd_setup)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        return int(args.func(args, settings) or 0)
    except (ConfigError, DatabaseError, ValueError) as exc:
        print(f"tokendiet: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def mcp_entry() -> None:
    """Console script `token-diet-mcp`: same as `python -m tokendiet mcp`."""
    sys.exit(main(["mcp"]))


if __name__ == "__main__":
    sys.exit(main())
