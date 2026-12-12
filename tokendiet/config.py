"""Runtime settings, resolved from environment variables with safe defaults.

Every setting has an env override so MCP client configs can tune behaviour
without a config file:

    TOKENDIET_HOME          state directory              (default ~/.tokendiet)
    TOKENDIET_DB            SQLite path                  (default $TOKENDIET_HOME/state.db)
    TOKENDIET_TOKENIZER     heuristic | tiktoken         (default heuristic)
    TOKENDIET_USD_PER_MTOK  $ per 1M input tokens, used for savings estimates (default 3.00)
    TOKENDIET_LOG_LEVEL     DEBUG | INFO | WARNING | ERROR (default INFO; logs go to stderr)
    TOKENDIET_RUN_ALLOW     extra executables run_and_distill may launch, comma-separated
    TOKENDIET_RUN_TIMEOUT   default run_and_distill timeout in seconds (default 300, max 3600)
    TOKENDIET_EMBEDDER      auto | fastembed | hashing | off  (default auto: fastembed if installed)
    TOKENDIET_EMBED_MODEL   fastembed model name (default BAAI/bge-small-en-v1.5)
    TOKENDIET_SIMILARITY    semantic cache threshold, 0.5-1 (default: 0.92 fastembed, 0.90 hashing)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

TOKENIZER_MODES = ("heuristic", "tiktoken")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
EMBEDDERS = ("auto", "fastembed", "hashing", "off")


class ConfigError(ValueError):
    """An environment variable holds a value we can't use."""


def _expand(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(raw))).resolve()


@dataclass(frozen=True, slots=True)
class Settings:
    home: Path
    db_path: Path
    tokenizer: str
    usd_per_mtok: float
    log_level: str
    run_allow_extra: tuple[str, ...] = ()
    run_timeout_s: int = 300
    embedder: str = "auto"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    similarity: float | None = None  # None: per-embedder default (result_cache.store.DEFAULT_SIMILARITY)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        env = dict(os.environ if env is None else env)

        home = _expand(env.get("TOKENDIET_HOME") or "~/.tokendiet")
        db_raw = env.get("TOKENDIET_DB")
        db_path = _expand(db_raw) if db_raw else home / "state.db"

        tokenizer = (env.get("TOKENDIET_TOKENIZER") or "heuristic").strip().lower()
        if tokenizer not in TOKENIZER_MODES:
            raise ConfigError(
                f"TOKENDIET_TOKENIZER={tokenizer!r} is not one of {', '.join(TOKENIZER_MODES)}"
            )

        price_raw = (env.get("TOKENDIET_USD_PER_MTOK") or "3.00").strip()
        try:
            usd_per_mtok = float(price_raw)
        except ValueError as exc:
            raise ConfigError(f"TOKENDIET_USD_PER_MTOK={price_raw!r} is not a number") from exc
        if usd_per_mtok < 0:
            raise ConfigError("TOKENDIET_USD_PER_MTOK must be >= 0")

        log_level = (env.get("TOKENDIET_LOG_LEVEL") or "INFO").strip().upper()
        if log_level not in LOG_LEVELS:
            raise ConfigError(f"TOKENDIET_LOG_LEVEL={log_level!r} is not one of {', '.join(LOG_LEVELS)}")

        run_allow_extra = tuple(
            sorted({part.strip() for part in (env.get("TOKENDIET_RUN_ALLOW") or "").split(",") if part.strip()})
        )
        timeout_raw = (env.get("TOKENDIET_RUN_TIMEOUT") or "300").strip()
        try:
            run_timeout_s = int(timeout_raw)
        except ValueError as exc:
            raise ConfigError(f"TOKENDIET_RUN_TIMEOUT={timeout_raw!r} is not an integer") from exc
        if not 1 <= run_timeout_s <= 3600:
            raise ConfigError("TOKENDIET_RUN_TIMEOUT must be between 1 and 3600 seconds")

        embedder = (env.get("TOKENDIET_EMBEDDER") or "auto").strip().lower()
        if embedder not in EMBEDDERS:
            raise ConfigError(f"TOKENDIET_EMBEDDER={embedder!r} is not one of {', '.join(EMBEDDERS)}")
        embed_model = (env.get("TOKENDIET_EMBED_MODEL") or "BAAI/bge-small-en-v1.5").strip()
        sim_raw = (env.get("TOKENDIET_SIMILARITY") or "").strip()
        similarity: float | None = None
        if sim_raw:
            try:
                similarity = float(sim_raw)
            except ValueError as exc:
                raise ConfigError(f"TOKENDIET_SIMILARITY={sim_raw!r} is not a number") from exc
            if not 0.5 <= similarity <= 1.0:
                raise ConfigError("TOKENDIET_SIMILARITY must be between 0.5 and 1.0")

        return cls(
            home=home,
            db_path=db_path,
            tokenizer=tokenizer,
            usd_per_mtok=usd_per_mtok,
            log_level=log_level,
            run_allow_extra=run_allow_extra,
            run_timeout_s=run_timeout_s,
            embedder=embedder,
            embed_model=embed_model,
            similarity=similarity,
        )

    def ensure_home(self) -> None:
        """Create the state directory (owner-only on POSIX) if it's missing."""
        for directory in {self.home, self.db_path.parent}:
            directory.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                try:
                    directory.chmod(0o700)
                except PermissionError:
                    # Shared or pre-existing dir we don't own: leave its mode alone.
                    pass
