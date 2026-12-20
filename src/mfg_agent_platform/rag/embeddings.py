"""Embeddings through an OpenAI-compatible /v1/embeddings endpoint (Ollama, vLLM, LiteLLM)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from openai import OpenAI

from ..config import EmbeddingProfile


class Embedder(Protocol):
    model_id: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class OpenAICompatibleEmbedder:
    """Returns L2-normalized float32 vectors, so a dot product is cosine similarity.

    Some models are trained with task prefixes (nomic-embed-text uses
    "search_document: " and "search_query: "); without them queries and
    documents land in less comparable parts of the vector space.
    """

    def __init__(self, profile: EmbeddingProfile):
        self.profile = profile
        self.model_id = f"{profile.model}|{profile.document_prefix}|{profile.query_prefix}"
        self._client = OpenAI(base_url=profile.base_url, api_key=profile.api_key,
                              timeout=profile.timeout_s, max_retries=2)

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.profile.batch_size):
            batch = texts[i:i + self.profile.batch_size]
            response = self._client.embeddings.create(model=self.profile.model, input=batch)
            out.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
        return _normalize(np.asarray(out, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return self._embed([self.profile.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.profile.query_prefix + text])[0]
