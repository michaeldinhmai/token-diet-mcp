"""Local embedders for the semantic tier. Nothing here calls a remote API.

fastembed    ONNX sentence embeddings on CPU (BAAI/bge-small-en-v1.5, 384-d, ~67 MB).
             The model downloads once from Hugging Face into ~/.tokendiet/models;
             `python -m tokendiet embed-warmup` does that ahead of time.
hashing      Signed feature hashing of word + character-trigram counts. Zero
             dependencies, deterministic, offline. It matches rephrasings that share
             most words ("pytest fixture scope" vs "scope of pytest fixtures"), not
             synonyms. Used when fastembed isn't installed or can't load its model.

Vectors are L2-normalized float32, so cosine similarity is a dot product.
Rows remember which model embedded them; only same-model vectors are compared.
"""

from __future__ import annotations

import array
import hashlib
import logging
import math
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

HASH_DIM = 512
HASH_MODEL = f"hash-ngram-v1-{HASH_DIM}"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by do does for from how i in is it of on or the to what when where which why with".split()
)


class Embedder(Protocol):
    model: str

    def embed(self, texts: Sequence[str]) -> list[array.array]: ...


def to_blob(vec: array.array) -> bytes:
    return vec.tobytes()


def from_blob(blob: bytes) -> array.array:
    vec = array.array("f")
    vec.frombytes(blob)
    return vec


def _normalize(values: Sequence[float]) -> array.array:
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return array.array("f", (v / norm for v in values))


class HashingEmbedder:
    model = HASH_MODEL

    def embed(self, texts: Sequence[str]) -> list[array.array]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> array.array:
        vec = [0.0] * HASH_DIM
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]
        # Crude plural folding so "fixtures" ~ "fixture".
        words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]
        features: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        for w in words:
            padded = f"#{w}#"
            features.extend((f"c:{padded[i:i + 3]}", 0.3) for i in range(len(padded) - 2))
        for feat, weight in features:
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            vec[h % HASH_DIM] += weight if (h >> 63) & 1 else -weight
        return _normalize(vec)


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: Path):
        self.model = f"fastembed:{model_name}"
        self._name = model_name
        self._cache_dir = cache_dir
        self._impl = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._impl is None:
                from fastembed import TextEmbedding  # type: ignore[import-not-found]

                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self._impl = TextEmbedding(self._name, cache_dir=str(self._cache_dir))

    def embed(self, texts: Sequence[str]) -> list[array.array]:
        self.load()
        with self._lock:  # ONNX sessions are thread-safe, but batching under one lock keeps memory flat
            vectors = list(self._impl.embed(list(texts)))  # type: ignore[union-attr]
        return [_normalize([float(x) for x in v]) for v in vectors]


class EmbedderRegistry:
    """Resolves the configured embedder once, falling back to hashing if fastembed can't load."""

    def __init__(self, mode: str, model_name: str, cache_dir: Path):
        self.mode = mode
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._active: Embedder | None = None
        self._note = ""
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def get(self) -> Embedder | None:
        if self.mode == "off":
            return None
        with self._lock:
            if self._active is not None:
                return self._active
            if self.mode == "hashing":
                self._active = HashingEmbedder()
                return self._active
            try:
                fe = FastEmbedEmbedder(self.model_name, self.cache_dir)
                fe.load()
                self._active = fe
            except ImportError:
                self._note = "fastembed not installed; using hashing embedder (pip install 'token-diet-mcp[semantic]')"
                if self.mode == "fastembed":
                    log.warning(self._note)
                self._active = HashingEmbedder()
            except Exception as exc:  # offline first run, corrupt model cache, ONNX runtime error
                self._note = f"fastembed failed to load {self.model_name} ({type(exc).__name__}); using hashing embedder"
                log.warning("%s: %s", self._note, exc)
                self._active = HashingEmbedder()
            return self._active

    def describe(self) -> str:
        if self.mode == "off":
            return "semantic tier off"
        active = self._active.model if self._active else f"{self.mode} (not loaded yet)"
        return active + (f" — {self._note}" if self._note else "")


def cosine_top(query: array.array, candidates: list[tuple[int, bytes]]) -> tuple[int, float] | None:
    """Best (id, similarity) among candidate blobs of the same dimension."""
    if not candidates:
        return None
    try:
        import numpy as np  # fastembed already depends on numpy

        mat = np.frombuffer(b"".join(blob for _, blob in candidates), dtype=np.float32).reshape(len(candidates), -1)
        if mat.shape[1] != len(query):
            return None
        sims = mat @ np.frombuffer(query.tobytes(), dtype=np.float32)
        idx = int(sims.argmax())
        return candidates[idx][0], float(sims[idx])
    except ImportError:
        best: tuple[int, float] | None = None
        for cid, blob in candidates:
            vec = from_blob(blob)
            if len(vec) != len(query):
                continue
            sim = sum(a * b for a, b in zip(query, vec, strict=True))
            if best is None or sim > best[1]:
                best = (cid, sim)
        return best
