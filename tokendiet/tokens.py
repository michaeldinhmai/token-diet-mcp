"""Token counting: a dependency-free heuristic, or tiktoken when asked for.

Neither matches Claude's tokenizer exactly (Anthropic doesn't ship one for
local use). What matters for savings accounting is that the baseline and the
pruned output are measured with the same counter, so the ratio is reliable
even where absolute counts drift by ~10%.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from typing import Any

log = logging.getLogger(__name__)

HEURISTIC_NAME = "heuristic-v1"

# camelCase humps / words, digit runs, punctuation runs, and non-ASCII chars.
# BPE tokenizers keep common short words whole and split long or rare words
# into ~4-char pieces; this mirrors both behaviours.
_PIECE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|[^\w\s]+|_+|[^\x00-\x7f]")
_INDENT = re.compile(r"\n[ \t]+")


def heuristic_count(text: str) -> int:
    if not text:
        return 0
    total = 0
    for piece in _PIECE.findall(text):
        ch = piece[0]
        if ch.isalpha() and ch.isascii():
            total += 1 if len(piece) <= 7 else math.ceil(len(piece) / 4)
        elif ch.isdigit():
            total += max(1, math.ceil(len(piece) / 3))  # BPE splits digits in groups of 1-3
        elif ch.isascii():
            total += math.ceil(len(piece) / 2)  # "==", "->", "}}", "__" often merge
        else:
            total += 1  # non-ASCII chars: usually 1+ token each
    # Leading indentation is usually 1 token per run of spaces.
    total += len(_INDENT.findall(text))
    return total


class TokenCounter:
    """Counts tokens with the configured backend, falling back to the heuristic."""

    def __init__(self, mode: str = "heuristic", cache_dir: os.PathLike[str] | str | None = None):
        self._encoding: Any = None
        self.name = HEURISTIC_NAME
        if mode == "tiktoken":
            self._load_tiktoken(cache_dir)
        elif mode != "heuristic":
            raise ValueError(f"unknown tokenizer mode {mode!r}")

    def _load_tiktoken(self, cache_dir: os.PathLike[str] | str | None) -> None:
        if cache_dir is not None:
            # Keep the one-time encoding download out of /tmp so it survives reboots.
            os.makedirs(cache_dir, exist_ok=True)
            os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.fspath(cache_dir))
        try:
            import tiktoken  # type: ignore[import-not-found]

            self._encoding = tiktoken.get_encoding("cl100k_base")
            self.name = "tiktoken:cl100k_base"
        except ImportError:
            log.warning("TOKENDIET_TOKENIZER=tiktoken but tiktoken isn't installed; using %s", HEURISTIC_NAME)
        except Exception as exc:  # network blocked on first download, corrupt cache, etc.
            log.warning("tiktoken failed to load (%s); using %s", exc, HEURISTIC_NAME)

    def count(self, text: str | None) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text, disallowed_special=()))
        return heuristic_count(text)

    def count_obj(self, obj: Any) -> int:
        """Count tokens of any tool argument/result as it would appear in context."""
        if obj is None:
            return 0
        if isinstance(obj, str):
            return self.count(obj)
        try:
            text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            text = str(obj)
        return self.count(text)
