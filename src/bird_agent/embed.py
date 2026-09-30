"""Text embedders for schema retrieval. All run locally on CPU; none need a GPU or an API."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, d) float32 array of L2-normalised embeddings."""
        ...


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEmbedder:
    """Bag-of-words feature hashing. Deterministic, dependency-free; used in tests."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:4], "little")
                out[i, h % self.dim] += 1.0
        return _normalise(out)


class FastEmbedEmbedder:
    """ONNX sentence embeddings via ``fastembed`` (model weights cached in ~/.cache)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # imported lazily: optional, heavy dependency

        self.name = model
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.embed(list(texts))), dtype=np.float32))


def build_embedder(name: str) -> Embedder:
    if name.startswith("hashing"):
        dim = int(name.split("-")[1]) if "-" in name else 512
        return HashingEmbedder(dim)
    return FastEmbedEmbedder(name)


def cached_embed(embedder: Embedder, texts: Sequence[str], cache_dir: Path) -> np.ndarray:
    """Embed ``texts``, caching the matrix on disk keyed by model + exact texts."""
    digest = hashlib.sha256((embedder.name + "\x00" + "\x00".join(texts)).encode()).hexdigest()
    path = cache_dir / f"emb_{digest[:24]}.npy"
    if path.exists():
        return np.load(path)
    vecs = embedder.embed(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs
