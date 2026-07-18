"""Exact-match + semantic response cache (ARCHITECTURE.md step ④).

Lookup order, cheapest first:

1. **Exact match** — SHA-256 of the normalized request (model class + messages + the sampling
   params that affect output). Free; no embedding needed.
2. **Semantic match** — embed the prompt, cosine-nearest-neighbor over cached entries *of the
   same model class*, served only above ``similarity_threshold``.

A wrong semantic hit is worse than a slow answer, so the threshold is chosen from a labeled eval
set (see ``docs/cache-eval.md``), not guessed. Entries carry a TTL and are pruned lazily. The
index is an in-process flat (brute-force) cosine scan over normalized vectors — the "FAISS flat
index" of the architecture, kept dependency-light; swap in faiss unchanged if scale demands.

Scope is small (single node), so the store is in-memory and rebuildable from the trace log.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass

import numpy as np

from gateway.cache.embedder import Embedder
from gateway.cache.guards import is_suspicious_pair
from gateway.schemas import ChatCompletionRequest, Usage

_WS = re.compile(r"\s+")


@dataclass
class _Entry:
    model_class: str
    exact_key: str
    embedding: np.ndarray  # 1-D, L2-normalized
    text: str  # the semantic_text, kept for the lexical guard
    content: str
    usage: Usage
    created_at: float
    group: str | None = None  # invalidation group (the inserting key), for targeted purges


@dataclass
class CacheHit:
    content: str
    usage: Usage
    kind: str  # "exact" | "semantic"
    similarity: float


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        similarity_threshold: float = 0.92,
        ttl_s: float = 86_400.0,
        max_entries: int = 10_000,
        clock=time.time,
    ):
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._ttl_s = ttl_s
        self._max_entries = max_entries
        self._clock = clock
        self._exact: dict[str, _Entry] = {}
        self._entries: list[_Entry] = []
        self._lock = asyncio.Lock()

    # -- normalization -----------------------------------------------------

    @staticmethod
    def exact_key(request: ChatCompletionRequest) -> str:
        """Stable hash of the parts of a request that determine the output."""
        payload = {
            "model": request.model,
            "messages": [
                {"role": m.role, "content": _WS.sub(" ", (m.content or "")).strip()}
                for m in request.messages
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def semantic_text(request: ChatCompletionRequest) -> str:
        """Text embedded for semantic matching: the conversation, roles included."""
        return "\n".join(
            f"{m.role}: {_WS.sub(' ', (m.content or '')).strip()}" for m in request.messages
        )

    # -- lookup / insert ---------------------------------------------------

    async def lookup(self, request: ChatCompletionRequest) -> tuple[CacheHit | None, np.ndarray]:
        """Return ``(hit_or_None, embedding)``. The embedding is returned so a caller that
        misses can pass it straight to :meth:`insert` without re-embedding."""
        key = self.exact_key(request)
        query_text = self.semantic_text(request)
        embedding = (await self._embed([query_text]))[0]

        async with self._lock:
            now = self._clock()
            self._prune(now)

            exact = self._exact.get(key)
            if exact is not None:
                return CacheHit(exact.content, exact.usage, "exact", 1.0), embedding

            best, score = self._nearest(request.model, embedding)
            # Accept a semantic hit only if above threshold AND the lexical guard does not flag it
            # as a polarity flip / argument swap (the known false-hit class; see the eval).
            if best is not None and score >= self._threshold and not is_suspicious_pair(
                query_text, best.text
            ):
                return CacheHit(best.content, best.usage, "semantic", score), embedding

        return None, embedding

    async def insert(
        self,
        request: ChatCompletionRequest,
        content: str,
        usage: Usage,
        embedding: np.ndarray,
        group: str | None = None,
    ) -> None:
        entry = _Entry(
            model_class=request.model,
            exact_key=self.exact_key(request),
            embedding=embedding,
            text=self.semantic_text(request),
            content=content,
            usage=usage,
            created_at=self._clock(),
            group=group,
        )
        async with self._lock:
            self._exact[entry.exact_key] = entry
            self._entries.append(entry)
            self._evict_if_needed()

    async def purge(self, group: str | None = None) -> int:
        """Drop cached entries. With a ``group``, only entries that group inserted (a key
        purging its own namespace after its knowledge changes); with ``None``, everything.
        Returns the number of entries removed."""
        async with self._lock:
            if group is None:
                purged = len(self._entries)
                self._entries = []
                self._exact = {}
                return purged
            keep = [e for e in self._entries if e.group != group]
            purged = len(self._entries) - len(keep)
            self._entries = keep
            self._exact = {e.exact_key: e for e in keep}
            return purged

    # -- internals ---------------------------------------------------------

    async def _embed(self, texts: list[str]) -> np.ndarray:
        # Encoding is CPU-bound (and torch blocks); keep it off the event loop.
        return await asyncio.to_thread(self._embedder.embed, texts)

    def _nearest(self, model_class: str, query: np.ndarray) -> tuple[_Entry | None, float]:
        candidates = [e for e in self._entries if e.model_class == model_class]
        if not candidates:
            return None, 0.0
        matrix = np.stack([e.embedding for e in candidates])  # (n, dim), normalized
        scores = matrix @ query  # cosine, since both are L2-normalized
        idx = int(np.argmax(scores))
        return candidates[idx], float(scores[idx])

    def _prune(self, now: float) -> None:
        if not self._entries:
            return
        cutoff = now - self._ttl_s
        live = [e for e in self._entries if e.created_at >= cutoff]
        if len(live) != len(self._entries):
            self._entries = live
            self._exact = {e.exact_key: e for e in live}

    def _evict_if_needed(self) -> None:
        # Simple FIFO cap; entries are append-ordered oldest-first.
        while len(self._entries) > self._max_entries:
            victim = self._entries.pop(0)
            if self._exact.get(victim.exact_key) is victim:
                del self._exact[victim.exact_key]
