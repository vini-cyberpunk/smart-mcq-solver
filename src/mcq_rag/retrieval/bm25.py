"""Sparse BM25 lexical retriever with title boosting and clean JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from mcq_rag.schemas import Chunk, RetrievedChunk
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import tokenize_lexical

logger = get_logger(__name__)


class BM25Retriever:
    """Sparse BM25Okapi retriever over chunk title + body tokens."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        """Build BM25Okapi index from chunks."""
        self.chunks = list(chunks)
        self.tokenized_corpus = [
            tokenize_lexical(f"{c.title} {c.text}") or ["_empty_"] for c in self.chunks
        ]
        self._bm25 = BM25Okapi(self.tokenized_corpus) if self.chunks else None
        logger.info("Built BM25 index over %d chunks", len(self.chunks))

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return up to top_k lexically matching chunks with strictly positive BM25 score."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip() or self._bm25 is None or not self.chunks:
            return []

        tokens = tokenize_lexical(query)
        if not tokens:
            return []

        scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        pos_indices = np.flatnonzero(scores > 0.0)
        if len(pos_indices) == 0:
            return []

        sorted_pos = pos_indices[np.argsort(-scores[pos_indices], kind="stable")][:top_k]
        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(sorted_pos.tolist(), start=1):
            score = float(scores[idx])
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    rank=rank,
                    retriever_name="bm25",
                    bm25_score=score,
                )
            )
        return results

    def save(self, corpus_path: Path) -> None:
        """Save tokenized BM25 corpus cleanly as JSON."""
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        corpus_path.write_text(json.dumps(self.tokenized_corpus), encoding="utf-8")

    def load(self, corpus_path: Path, chunks: list[Chunk]) -> None:
        """Load tokenized corpus and reconstruct BM25Okapi."""
        if not corpus_path.exists():
            raise FileNotFoundError(f"BM25 corpus file not found: {corpus_path}")
        tokenized = json.loads(corpus_path.read_text(encoding="utf-8"))
        if len(tokenized) != len(chunks):
            raise ValueError(
                f"BM25 corpus size ({len(tokenized)}) != chunk count ({len(chunks)})"
            )
        self.chunks = list(chunks)
        self.tokenized_corpus = tokenized
        self._bm25 = BM25Okapi(self.tokenized_corpus) if self.chunks else None
        logger.info("Loaded BM25 index over %d chunks", len(self.chunks))
