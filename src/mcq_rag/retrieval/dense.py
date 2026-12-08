"""Safe FAISS dense retriever with index validation, clamping, and native persistence."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from mcq_rag.embeddings.embedder import Embedder
from mcq_rag.schemas import Chunk, RetrievedChunk
from mcq_rag.utils.logging import get_logger

logger = get_logger(__name__)


class FAISSRetriever:
    """FAISS inner-product dense retriever with boundary checks and clean reload semantics."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.dimension = embedder.dimension
        self.index: faiss.Index = faiss.IndexFlatIP(self.dimension)
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Build a fresh FAISS index from aligned chunks and embeddings."""
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}")
        if arr.shape[0] != len(chunks):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embeddings rows ({arr.shape[0]})"
            )
        if arr.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dim ({arr.shape[1]}) does not match embedder dim ({self.dimension})"
            )

        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = list(chunks)
        if len(self.chunks) > 0:
            self.index.add(arr)
        logger.info("Built FAISS index with %d vectors (dim=%d)", self.index.ntotal, self.dimension)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-k chunks by inner product, safely clamping k and ignoring -1 sentinels."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip() or self.index.ntotal == 0 or not self.chunks:
            return []

        effective_k = min(top_k, self.index.ntotal)
        query_vec = self.embedder.encode_query(query)
        scores, indices = self.index.search(query_vec, effective_k)

        results: list[RetrievedChunk] = []
        rank = 1
        for raw_idx, raw_score in zip(indices[0].tolist(), scores[0].tolist(), strict=True):
            if raw_idx < 0 or raw_idx >= len(self.chunks):
                continue
            score = float(raw_score)
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[raw_idx],
                    score=score,
                    rank=rank,
                    retriever_name="dense",
                    dense_score=score,
                )
            )
            rank += 1
        return results

    def save(self, index_path: Path) -> None:
        """Write native FAISS index to disk."""
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))

    def load(self, index_path: Path, chunks: list[Chunk]) -> None:
        """Load native FAISS index from disk and validate chunk alignment."""
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        loaded_index = faiss.read_index(str(index_path))
        if loaded_index.ntotal != len(chunks):
            raise ValueError(
                f"FAISS vector count ({loaded_index.ntotal}) != chunk count ({len(chunks)})"
            )
        if loaded_index.d != self.dimension:
            raise ValueError(
                f"FAISS index dim ({loaded_index.d}) != embedder dim ({self.dimension})"
            )
        self.index = loaded_index
        self.chunks = list(chunks)
        logger.info("Loaded FAISS index with %d vectors from %s", self.index.ntotal, index_path)
