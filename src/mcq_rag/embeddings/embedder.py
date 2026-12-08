"""Dense embedding backends (SentenceTransformers + deterministic offline HashingEmbedder)."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from mcq_rag.config.settings import EmbeddingConfig
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import tokenize_lexical

logger = get_logger(__name__)


class Embedder(Protocol):
    """Protocol implemented by all dense embedding backends."""

    model_name: str
    dimension: int

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Encode document chunks into contiguous float32 matrix of shape (N, D)."""

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into contiguous float32 array of shape (1, D)."""


class SentenceTransformerEmbedder:
    """CPU-compatible SentenceTransformer embedder supporting asymmetric query prefixes."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        passage_prefix: str = "",
        batch_size: int = 32,
        normalize: bool = True,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.normalize = normalize
        self.model = SentenceTransformer(model_name, device=device)
        dim_fn = getattr(
            self.model,
            "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        dim = dim_fn()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for {model_name}")
        self.dimension = int(dim)
        logger.info("Loaded SentenceTransformer embedder %s (dim=%d)", model_name, self.dimension)

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prefixed = [f"{self.passage_prefix}{t}" for t in texts] if self.passage_prefix else texts
        arr = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
        )
        return np.ascontiguousarray(arr, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        prefixed_query = f"{self.query_prefix}{query}" if self.query_prefix else query
        arr = self.model.encode(
            [prefixed_query],
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(arr, dtype=np.float32)


class HashingEmbedder:
    """Fast deterministic feature-hashing embedder for offline tests and CI without HF downloads."""

    def __init__(self, dimension: int = 384, normalize: bool = True) -> None:
        self.model_name = f"hashing-{dimension}"
        self.dimension = dimension
        self.normalize = normalize

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = tokenize_lexical(text)
        features = list(tokens)
        # Add word bigrams for phrase discrimination
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        if self.normalize:
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
        return vec

    def encode_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        mat = np.vstack([self._embed_single(t) for t in texts])
        return np.ascontiguousarray(mat, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        vec = self._embed_single(query).reshape(1, self.dimension)
        return np.ascontiguousarray(vec, dtype=np.float32)


def build_embedder(config: EmbeddingConfig) -> Embedder:
    """Create configured embedding backend."""
    if config.backend == "hashing":
        return HashingEmbedder(dimension=config.hashing_dim, normalize=config.normalize)
    if config.backend == "sentence_transformer":
        return SentenceTransformerEmbedder(
            model_name=config.model_name,
            query_prefix=config.query_prefix,
            passage_prefix=config.passage_prefix,
            batch_size=config.batch_size,
            normalize=config.normalize,
        )
    raise ValueError(f"Unsupported embedding backend: {config.backend}")
