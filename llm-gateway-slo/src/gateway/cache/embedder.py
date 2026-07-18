"""Prompt embedders for the semantic cache.

An :class:`Embedder` turns text into an L2-normalized vector, so cosine similarity is a plain
dot product. Two implementations:

- :class:`SentenceTransformerEmbedder` — the ARCHITECTURE default (all-MiniLM-L6-v2, 384-d,
  local, ~$0). Heavy import (torch), so it's loaded lazily and behind the ``[embeddings]`` extra.
- :class:`HashingEmbedder` — a deterministic, dependency-light bag-of-tokens hashing vectorizer.
  Not semantically smart, but identical text maps to identical vectors, which is exactly what the
  cache *logic* tests need (no model download, no torch, fast CI).
"""

from __future__ import annotations

import abc
import re

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(abc.ABC):
    dim: int
    name: str = "local/unknown"  # reported by /v1/embeddings as the model actually used

    @abc.abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 array of L2-normalized row vectors."""


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class HashingEmbedder(Embedder):
    """Hashing bag-of-tokens vectorizer — deterministic, no external deps (test/offline use)."""

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.name = "local/hashing"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOKEN.findall(text.lower()):
                out[i, hash(tok) % self.dim] += 1.0
        return _normalize_rows(out)


def _model_dim(model) -> int:
    """Read a SentenceTransformer's output dimension across library versions.

    sentence-transformers has moved this accessor around between majors, and the naming is not
    a simple old→new rename: as of 5.3.0 ``get_sentence_embedding_dimension`` is the *only* one
    present, despite ``get_embedding_dimension`` being the documented successor elsewhere.
    Blindly renaming the call breaks the currently-installed version, so try each known
    accessor and fall back to measuring an actual encode — which is correct by construction and
    costs one short forward pass, once, at lazy load.
    """
    for attr in ("get_sentence_embedding_dimension", "get_embedding_dimension"):
        getter = getattr(model, attr, None)
        if callable(getter):
            dim = getter()
            if dim:
                return int(dim)
    return int(model.encode(["probe"], convert_to_numpy=True).shape[1])


class SentenceTransformerEmbedder(Embedder):
    """all-MiniLM-L6-v2 via sentence-transformers. Lazily loaded on first use."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None
        self.name = f"local/{model_name}"

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
            self.dim = _model_dim(self._model)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        model = self._ensure()
        vecs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.astype(np.float32)


def build_embedder(kind: str, model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    """Factory used by config wiring. ``kind`` is ``sentence-transformers`` or ``hashing``."""
    if kind in ("sentence-transformers", "st", "minilm"):
        return SentenceTransformerEmbedder(model_name)
    if kind == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder kind: {kind!r}")
