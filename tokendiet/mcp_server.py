"""Unified MCP server (stdio). Every tool goes through `TokenDietServer.tool`,
which counts input/output tokens, compares against the tool's declared
baseline, writes a `tool_calls` row and logs one line to stderr.

Writing a tool (Phase 2+ modules do this in `tokendiet/<module>/tools.py`):

    def register(server: TokenDietServer) -> None:
        @server.tool("log_distiller", read_only=True)
        def distill_log(raw_text_or_file_path: str, max_lines: int = 60) -> DietResult:
            raw = ...
            return DietResult(distilled, baseline_text=raw)

Return a plain `str` when the tool makes no savings claim, or a `DietResult`
carrying either `baseline_text` (what the agent would otherwise have read) or
`baseline_tokens` when the baseline was already counted (e.g. cached in SQLite).
Raise `ToolError` for failures the model should see; anything else is logged
with a traceback and the model only sees a generic error.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from tokendiet import __version__, dashboard
from tokendiet.config import Settings
from tokendiet.db import Database, DatabaseError, ToolCallRecord
from tokendiet.tokens import TokenCounter

log = logging.getLogger("tokendiet.server")

SERVER_NAME = "token-diet"

# Feature modules, registered in this order if their package exists.
# Each must expose tokendiet.<name>.tools.register(server: TokenDietServer).
FEATURE_MODULES: tuple[str, ...] = ("memory_hub", "log_distiller", "context_pruner", "result_cache")

INSTRUCTIONS = """\
token-diet keeps context small. Prefer its tools over reading whole files or raw logs:
get_working_context at session start; repo_skeleton / read_symbol instead of full-file reads;
distill_log on build or test output; cache_get before repeating a web or docs lookup.
diet_stats reports tokens saved."""


@dataclass(slots=True)
class DietResult:
    """A tool's output plus what it would have cost without token-diet."""

    output: str
    baseline_text: str | None = None
    baseline_tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.output, str):
            raise TypeError("DietResult.output must be str")
        if self.baseline_text is not None and self.baseline_tokens is not None:
            raise ValueError("give baseline_text or baseline_tokens, not both")
        if self.baseline_tokens is not None and self.baseline_tokens < 0:
            raise ValueError("baseline_tokens must be >= 0")


@dataclass(slots=True)
class Runtime:
    settings: Settings
    db: Database
    counter: TokenCounter

    @classmethod
    def from_settings(cls, settings: Settings) -> "Runtime":
        settings.ensure_home()
        counter = TokenCounter(settings.tokenizer, cache_dir=settings.home / "tiktoken")
        return cls(settings=settings, db=Database(settings.db_path), counter=counter)


@dataclass
class TokenDietServer:
    mcp: MCPServer
    runtime: Runtime
    registered: dict[str, list[str]] = field(default_factory=dict)

    # -- instrumentation -----------------------------------------------------

    def tool(
        self,
        module: str,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        read_only: bool = True,
        destructive: bool = False,
        idempotent: bool = False,
    ) -> Callable[[Callable[..., str | DietResult]], Callable[..., str]]:
        """Register a sync tool function with per-call token accounting."""

        def decorator(fn: Callable[..., str | DietResult]) -> Callable[..., str]:
            tool_name = name or fn.__name__
            sig = inspect.signature(fn, eval_str=True)  # resolve "from __future__" string hints

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> str:
                started = time.perf_counter()
                bound = sig.bind_partial(*args, **kwargs)
                input_tokens = self._safe_count(bound.arguments)
                try:
                    result = fn(*args, **kwargs)
                    output, baseline = self._normalize(result)
                except Exception as exc:
                    self._record(module, tool_name, started, input_tokens, 0, None, exc)
                    raise
                output_tokens = self.runtime.counter.count(output)
                self._record(module, tool_name, started, input_tokens, output_tokens, baseline, None)
                return output

            # Tell the SDK the wire type is str regardless of the inner annotation.
            wrapper.__signature__ = sig.replace(return_annotation=str)  # type: ignore[attr-defined]
            wrapper.__annotations__ = {**getattr(fn, "__annotations__", {}), "return": str}

            self.mcp.add_tool(
                wrapper,
                name=tool_name,
                title=title,
                description=description or inspect.getdoc(fn),
                annotations=ToolAnnotations(
                    read_only_hint=read_only,
                    destructive_hint=destructive,
                    idempotent_hint=idempotent,
                    open_world_hint=False,  # nothing leaves the machine
                ),
                structured_output=False,
            )
            self.registered.setdefault(module, []).append(tool_name)
            return wrapper

        return decorator

    def _safe_count(self, obj: Any) -> int:
        try:
            return self.runtime.counter.count_obj(obj)
        except Exception:  # counting must never break a tool call
            log.debug("token count failed", exc_info=True)
            return 0

    def _normalize(self, result: str | DietResult) -> tuple[str, int | None]:
        if isinstance(result, DietResult):
            if result.baseline_tokens is not None:
                return result.output, result.baseline_tokens
            if result.baseline_text is not None:
                return result.output, self.runtime.counter.count(result.baseline_text)
            return result.output, None
        if isinstance(result, str):
            return result, None
        raise TypeError(f"tool returned {type(result).__name__}; expected str or DietResult")

    def _record(
        self,
        module: str,
        tool: str,
        started: float,
        input_tokens: int,
        output_tokens: int,
        baseline_tokens: int | None,
        exc: BaseException | None,
    ) -> None:
        duration_ms = (time.perf_counter() - started) * 1000
        rec = ToolCallRecord(
            module=module,
            tool=tool,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            baseline_tokens=baseline_tokens,
            duration_ms=duration_ms,
            ok=exc is None,
            tokenizer=self.runtime.counter.name,
            error=None if exc is None else f"{type(exc).__name__}: {exc}",
        )
        try:
            self.runtime.db.log_tool_call(rec)
        except Exception:
            # Accounting is best-effort; a locked or full disk must not fail the tool.
            log.warning("could not record tool call %s.%s", module, tool, exc_info=True)

        if exc is not None:
            log.info("%s.%s failed after %.1fms: %s", module, tool, duration_ms, rec.error)
        elif baseline_tokens is None:
            log.info("%s.%s out=%d %.1fms", module, tool, output_tokens, duration_ms)
        else:
            saved = baseline_tokens - output_tokens
            pct = (saved / baseline_tokens * 100) if baseline_tokens else 0.0
            log.info(
                "%s.%s out=%d baseline=%d saved=%d (%.0f%%) %.1fms",
                module, tool, output_tokens, baseline_tokens, saved, pct, duration_ms,
            )


# -- core tools ------------------------------------------------------------------


def _register_core(server: TokenDietServer) -> None:
    rt = server.runtime

    @server.tool("core", read_only=True, idempotent=True)
    def diet_stats(days: int = 30) -> str:
        """Tokens saved per module and top tools over the last `days` days, with an estimated $ value,
        a 14-day trend, cache hit rate and what is stored."""
        if not 1 <= days <= 3650:
            raise ToolError("days must be between 1 and 3650")
        try:
            data = dashboard.collect(rt.db, days)
        except DatabaseError as exc:
            raise ToolError(str(exc)) from exc
        return dashboard.render(data, rt.settings.usd_per_mtok, rt.counter.name)

    @server.tool("core", read_only=True, idempotent=True)
    def diet_health() -> str:
        """Server version, database path and schema version, tokenizer backend and loaded modules."""
        try:
            schema = rt.db.schema_version()
            db_status = f"ok (schema v{schema})"
        except DatabaseError as exc:
            db_status = f"ERROR: {exc}"
        loaded = {m: tools for m, tools in server.registered.items()}
        return json.dumps(
            {
                "version": __version__,
                "db": str(rt.settings.db_path),
                "db_status": db_status,
                "tokenizer": rt.counter.name,
                "modules": loaded,
            },
            separators=(",", ":"),
        )


# -- assembly --------------------------------------------------------------------


def _register_feature_modules(server: TokenDietServer) -> None:
    for module in FEATURE_MODULES:
        target = f"tokendiet.{module}.tools"
        try:
            mod = importlib.import_module(target)
        except ModuleNotFoundError as exc:
            if exc.name in (f"tokendiet.{module}", target):
                log.debug("module %s not installed yet; skipping", module)
                continue
            # The module exists but an optional dependency (tree-sitter, fastembed) is missing.
            log.warning("module %s disabled: missing dependency %s", module, exc.name)
            continue
        except Exception:
            log.exception("module %s failed to import; its tools are disabled", module)
            continue
        register = getattr(mod, "register", None)
        if not callable(register):
            log.error("%s has no register(server) function; skipping", target)
            continue
        try:
            register(server)
        except Exception:
            log.exception("module %s failed to register; its tools are disabled", module)


def create_server(settings: Settings | None = None) -> TokenDietServer:
    """Build the server and register every available tool. Opens the DB eagerly so
    a broken install fails at startup, not on the first tool call."""
    runtime = Runtime.from_settings(settings or Settings.from_env())
    runtime.db.connection()
    mcp = MCPServer(name=SERVER_NAME, version=__version__, instructions=INSTRUCTIONS)
    server = TokenDietServer(mcp=mcp, runtime=runtime)
    _register_core(server)
    _register_feature_modules(server)
    return server


def configure_logging(level: str) -> None:
    """stdout carries the MCP protocol; all logging goes to stderr."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [token-diet] %(levelname)s %(message)s"))
    root = logging.getLogger("tokendiet")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False


def run_stdio(settings: Settings | None = None) -> None:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)
    server = create_server(settings)
    tools = sum(len(t) for t in server.registered.values())
    log.info(
        "token-diet %s ready: %d tools, db=%s, tokenizer=%s",
        __version__, tools, settings.db_path, server.runtime.counter.name,
    )
    try:
        server.mcp.run("stdio")
    finally:
        server.runtime.db.close()
