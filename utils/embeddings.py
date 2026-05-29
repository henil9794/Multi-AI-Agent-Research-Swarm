"""Embedding generation with caching, pluggable providers, and a local fallback.

The active provider is chosen by ``settings.embedding_provider``:

* ``"chromadb"``              — ChromaDB's built-in ONNX ``all-MiniLM-L6-v2``
  (384-dim, fully local, no API key). This is the default.
* ``"openrouter"``            — OpenRouter embeddings endpoint (frequently
  unavailable; kept for completeness).
* ``"openai"``                — OpenAI ``text-embedding-3-small`` (needs
  ``OPENAI_API_KEY``).
* ``"sentence_transformers"`` — a local SentenceTransformer model (needs torch).

Two cross-cutting safety nets wrap every provider:

1. An in-memory LRU cache so identical texts are never re-embedded.
2. A deterministic local hashing fallback (``settings.embedding_dim`` dims) used
   if the chosen provider errors, so the pipeline never hard-fails.

All vectors within a run share the same dimensionality so they stay compatible
inside one ChromaDB collection.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import List, Tuple

import numpy as np

from config.settings import settings
from utils import llm_client
from utils.logger import get_logger

logger = get_logger(__name__)

# Lazily-initialized singletons for the heavier providers.
_chroma_ef = None
_st_model = None
_openai_client = None


def _local_embedding(text: str, dim: int) -> List[float]:
    """Deterministic, dependency-light fallback embedding.

    Bag-of-hashed-tokens projection: each token is hashed into the vector space
    and accumulated, then L2-normalized. Not semantically rich, but stable and
    lets the system run end-to-end without any external/optional embedder.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = text.lower().split()
    if not tokens:
        tokens = [text.lower()]
    for token in tokens:
        h = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(h[:8], "little") % dim
        sign = 1.0 if h[8] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def _chromadb_embedding(text: str) -> List[float]:
    """Embed via ChromaDB's built-in ONNX all-MiniLM-L6-v2 (384-dim)."""
    global _chroma_ef
    if _chroma_ef is None:
        from chromadb.utils import embedding_functions

        # First use downloads the ~80MB ONNX model and caches it locally.
        _chroma_ef = embedding_functions.DefaultEmbeddingFunction()
    result = _chroma_ef([text])
    return [float(x) for x in result[0]]


def _sentence_transformer_embedding(text: str) -> List[float]:
    """Embed via a local SentenceTransformer model (requires torch)."""
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer

        _st_model = SentenceTransformer(settings.sentence_transformer_model)
    vec = _st_model.encode(text, normalize_embeddings=True)
    return [float(x) for x in vec]


def _openai_embedding(text: str) -> List[float]:
    """Embed via OpenAI directly (requires OPENAI_API_KEY)."""
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI

        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set for the 'openai' embedding provider")
        _openai_client = OpenAI(api_key=settings.openai_api_key)
    resp = _openai_client.embeddings.create(
        model=settings.openrouter_embed_model.split("/")[-1],  # e.g. text-embedding-3-small
        input=text[:8000],
    )
    return [float(x) for x in resp.data[0].embedding]


def _provider_embedding(text: str) -> List[float]:
    """Dispatch to the configured embedding provider."""
    provider = (settings.embedding_provider or "chromadb").lower()
    if provider == "chromadb":
        return _chromadb_embedding(text)
    if provider == "sentence_transformers":
        return _sentence_transformer_embedding(text)
    if provider == "openai":
        return _openai_embedding(text)
    # "openrouter" (or anything unrecognized) -> OpenRouter endpoint.
    return llm_client.get_embedding(text)


@lru_cache(maxsize=2048)
def _cached_embedding(text: str) -> Tuple[float, ...]:
    """Return a cached embedding for ``text`` as a hashable tuple."""
    try:
        return tuple(float(x) for x in _provider_embedding(text))
    except Exception as e:  # noqa: BLE001
        if not settings.embedding_use_local_fallback:
            logger.error(f"Embedding provider '{settings.embedding_provider}' failed: {e}")
            raise
        logger.warning(
            f"Embedding provider '{settings.embedding_provider}' failed ({e}); "
            f"using local hashing fallback"
        )
        return tuple(_local_embedding(text, settings.embedding_dim))


def get_embedding(text: str) -> List[float]:
    """Return an embedding vector for ``text`` (cached)."""
    return list(_cached_embedding(text))


def clear_cache() -> None:
    """Clear the in-memory embedding cache (useful in tests)."""
    _cached_embedding.cache_clear()
