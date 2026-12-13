"""Shared helpers for the plain-assert test suite."""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

from tokendiet.config import Settings


@contextmanager
def temp_settings(**overrides: str) -> Iterator[Settings]:
    with tempfile.TemporaryDirectory(prefix="tokendiet-test-", ignore_cleanup_errors=True) as tmp:
        env = {"TOKENDIET_HOME": str(Path(tmp) / "home"), "TOKENDIET_EMBEDDER": "hashing", **overrides}
        yield Settings.from_env(env)
