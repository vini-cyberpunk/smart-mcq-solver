"""Hybrid Dense + BM25 retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass

from mcq_rag.config.settings import RetrievalConfig
from mcq_rag.retrieval.bm25 import BM25Retriever
from mcq_rag.retrieval.dense import FAISSRetriever
from mcq_rag.schemas import Chunk, MCQQuestion, RetrievedChunk
from mcq_rag.utils.text import build_search_query


@dataclass
class _FusionAccumulator:
    chunk: Chunk
    rrf_score: float = 0.0
    dense_score: float | None = None
    bm25_score: float | None = None


def reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int = 15,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse rankings via weighted Reciprocal Rank Fusion."""
    accum: dict[str, _FusionAccumulator] = {}

    for hit in dense_hits:
        cid = hit.chunk.chunk_id
        entry = accum.setdefault(cid, _FusionAccumulator(chunk=hit.chunk))
        entry.rrf_score += dense_weight / (rrf_k + hit.rank)
        entry.dense_score = hit.dense_score if hit.dense_score is not None else hit.score

    for hit in bm25_hits:
        cid = hit.chunk.chunk_id
        entry = accum.setdefault(cid, _FusionAccumulator(chunk=hit.chunk))
        entry.rrf_score += bm25_weight / (rrf_k + hit.rank)
        entry.bm25_score = hit.bm25_score if hit.bm25_score is not None else hit.score

    ranked = sorted(accum.values(), key=lambda x: x.rrf_score, reverse=True)[:top_k]
    return [
        RetrievedChunk(
            chunk=item.chunk,
            score=item.rrf_score,
            rank=idx,
            retriever_name="hybrid_rrf",
            dense_score=item.dense_score,
            bm25_score=item.bm25_score,
        )
        for idx, item in enumerate(ranked, start=1)
    ]


class HybridRetriever:
    """Unified retriever supporting dense-only, bm25-only, and RRF hybrid search."""

    def __init__(
        self,
        dense_retriever: FAISSRetriever,
        bm25_retriever: BM25Retriever,
        config: RetrievalConfig,
    ) -> None:
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.config = config

    def retrieve_query(
        self,
        query: str,
        top_k: int | None = None,
        mode_override: str | None = None,
    ) -> list[RetrievedChunk]:
        """Execute configured retrieval mode for a raw search query string."""
        mode = mode_override or self.config.mode
        k_out = top_k or self.config.fusion_top_k

        if mode == "dense":
            return self.dense.retrieve(query, top_k=k_out)
        if mode == "bm25":
            return self.bm25.retrieve(query, top_k=k_out)
        if mode == "hybrid":
            dense_hits = self.dense.retrieve(query, top_k=max(k_out, self.config.dense_top_k))
            bm25_hits = self.bm25.retrieve(query, top_k=max(k_out, self.config.bm25_top_k))
            return reciprocal_rank_fusion(
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                rrf_k=self.config.rrf_k,
                dense_weight=self.config.dense_weight,
                bm25_weight=self.config.bm25_weight,
                top_k=k_out,
            )
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    def retrieve_for_question(
        self,
        question: MCQQuestion,
        query_override: str | None = None,
        top_k: int | None = None,
    ) -> tuple[str, list[RetrievedChunk]]:
        """Format question query according to config.query_mode and retrieve candidates."""
        query = query_override or build_search_query(question, mode=self.config.query_mode)
        hits = self.retrieve_query(query, top_k=top_k)
        return query, hits
