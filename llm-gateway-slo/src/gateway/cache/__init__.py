"""Semantic cache (Phase 3): exact-match + embedding nearest-neighbor lookup."""

from gateway.cache.embedder import Embedder, HashingEmbedder, build_embedder
from gateway.cache.semantic_cache import CacheHit, SemanticCache

__all__ = ["CacheHit", "Embedder", "HashingEmbedder", "SemanticCache", "build_embedder"]
