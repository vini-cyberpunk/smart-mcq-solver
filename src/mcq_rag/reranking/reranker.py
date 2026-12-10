"""CrossEncoder reranking, deterministic fallback reranker, and multi-chunk context assembly."""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from typing import Protocol

import numpy as np

from mcq_rag.config.settings import RerankingConfig
from mcq_rag.schemas import RetrievedChunk
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import tokenize_lexical

logger = get_logger(__name__)


class BaseReranker(Protocol):
    """Protocol for chunk rerankers."""

    model_name: str

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Re-score and sort candidate chunks in descending relevance."""


class NoOpReranker:
    """Pass-through reranker used for no-rerank ablation comparisons."""

    model_name = "none"

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        return [c.model_copy(update={"rank": idx}) for idx, c in enumerate(candidates, start=1)]


class LexicalOverlapReranker:
    """Fast deterministic reranker for offline tests without CrossEncoder weights."""

    model_name = "lexical-overlap"

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = set(tokenize_lexical(query))
        scored: list[tuple[float, RetrievedChunk]] = []
        for cand in candidates:
            c_tokens = set(tokenize_lexical(f"{cand.chunk.title} {cand.chunk.text}"))
            overlap = (len(q_tokens & c_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
            combined = float(overlap * 5.0 + cand.score)
            scored.append((combined, cand))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            cand.model_copy(update={"rerank_score": sc, "score": sc, "rank": idx})
            for idx, (sc, cand) in enumerate(scored, start=1)
        ]


class CrossEncoderReranker:
    """Neural CrossEncoder reranker with CUDA FP16 acceleration and CPU-safe fallback."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        *,
        use_fp16: bool | None = None,
        batch_size: int = 32,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = resolved_device
        self.use_fp16 = (
            resolved_device.startswith("cuda")
            if use_fp16 is None
            else (bool(use_fp16) and resolved_device.startswith("cuda"))
        )
        self.model = CrossEncoder(model_name, device=resolved_device)
        if self.use_fp16:
            try:
                if hasattr(self.model, "half"):
                    self.model.half()
                elif getattr(self.model, "model", None) is not None:
                    self.model.model.half()
            except Exception as exc:
                logger.warning(
                    "Could not convert %s to FP16; falling back to autocast: %s",
                    model_name,
                    exc,
                )
        logger.info(
            "Loaded CrossEncoder reranker: %s (device=%s, fp16=%s)",
            model_name,
            resolved_device,
            self.use_fp16,
        )

    def _predict_scores(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        import torch

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self.use_fp16
            else nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            try:
                raw = self.model.predict(
                    pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )
            except TypeError:
                raw = self.model.predict(pairs, show_progress_bar=False)
        return np.asarray(raw, dtype=np.float64)

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, f"{c.chunk.title}: {c.chunk.text}") for c in candidates]
        raw_scores = self._predict_scores(pairs)
        order = np.argsort(-raw_scores, kind="stable").tolist()
        reranked: list[RetrievedChunk] = []
        for rank, idx in enumerate(order, start=1):
            sc = float(raw_scores[idx])
            reranked.append(
                candidates[idx].model_copy(
                    update={"rerank_score": sc, "score": sc, "rank": rank}
                )
            )
        return reranked

    def rerank_dual(
        self,
        clean_query: str,
        option_query: str,
        candidates: list[RetrievedChunk],
        clean_weight: float = 0.60,
    ) -> list[RetrievedChunk]:
        """Score both stem-only and option-contrast queries in a single CrossEncoder batch."""
        if not candidates:
            return []
        if clean_query.strip() == option_query.strip():
            return self.rerank(clean_query, candidates)
        clean_pairs = [(clean_query, f"{c.chunk.title}: {c.chunk.text}") for c in candidates]
        opt_pairs = [(option_query, f"{c.chunk.title}: {c.chunk.text}") for c in candidates]
        all_scores = self._predict_scores(clean_pairs + opt_pairs)
        n = len(candidates)
        clean_scores = all_scores[:n]
        opt_scores = all_scores[n:]
        return _fuse_dual_scores(candidates, clean_scores, opt_scores, clean_weight)


def _fuse_dual_scores(
    candidates: list[RetrievedChunk],
    clean_scores: np.ndarray,
    opt_scores: np.ndarray,
    clean_weight: float,
) -> list[RetrievedChunk]:
    """Combine clean-prompt and option-contrast score vectors while preserving raw clean logits."""
    c_span = max(1e-6, float(clean_scores.max() - clean_scores.min()))
    o_span = max(1e-6, float(opt_scores.max() - opt_scores.min()))
    c_norm = (clean_scores - clean_scores.min()) / c_span
    o_norm = (opt_scores - opt_scores.min()) / o_span
    fused = clean_weight * c_norm + (1.0 - clean_weight) * o_norm
    order = np.argsort(-fused, kind="stable").tolist()
    out: list[RetrievedChunk] = []
    for rank, idx in enumerate(order, start=1):
        # Preserve raw clean_prompt logit for calibrated evidence threshold & min_rerank_score checks
        raw_clean = float(clean_scores[idx])
        out.append(
            candidates[idx].model_copy(
                update={"rerank_score": raw_clean, "score": float(fused[idx]), "rank": rank}
            )
        )
    return out


def apply_reranking(
    reranker: BaseReranker | None,
    clean_query: str,
    option_query: str,
    candidates: list[RetrievedChunk],
    config: RerankingConfig,
) -> list[RetrievedChunk]:
    """Dispatch single-view or dual-fusion reranking consistently across workflows."""
    if reranker is None or not candidates:
        return candidates
    if config.rerank_query_mode == "clean_prompt":
        return reranker.rerank(clean_query, candidates)
    if config.rerank_query_mode == "dual_fusion":
        if isinstance(reranker, CrossEncoderReranker):
            return reranker.rerank_dual(
                clean_query,
                option_query,
                candidates,
                clean_weight=config.dual_clean_weight,
            )
        r_clean = reranker.rerank(clean_query, candidates)
        r_opt = reranker.rerank(option_query, candidates)
        clean_map = {h.chunk.chunk_id: (h.rerank_score if h.rerank_score is not None else h.score) for h in r_clean}
        opt_map = {h.chunk.chunk_id: (h.rerank_score if h.rerank_score is not None else h.score) for h in r_opt}
        c_arr = np.asarray([clean_map[c.chunk.chunk_id] for c in candidates], dtype=np.float64)
        o_arr = np.asarray([opt_map[c.chunk.chunk_id] for c in candidates], dtype=np.float64)
        return _fuse_dual_scores(candidates, c_arr, o_arr, config.dual_clean_weight)
    return reranker.rerank(option_query, candidates)


def build_reranker(config: RerankingConfig, offline_fallback: bool = False) -> BaseReranker:
    """Instantiate configured reranker backend."""
    if not config.enabled:
        return NoOpReranker()
    if offline_fallback:
        return LexicalOverlapReranker()
    return CrossEncoderReranker(model_name=config.model_name)


class ContextAssembler:
    """Selects diverse, deduplicated multi-chunk evidence within word/token budgets."""

    def __init__(self, config: RerankingConfig) -> None:
        self.config = config

    def assemble(
        self,
        ranked_chunks: list[RetrievedChunk],
    ) -> tuple[str, list[RetrievedChunk], dict[str, RetrievedChunk]]:
        """Assemble top-N diverse chunks into citation-tagged context text.

        Returns:
            formatted_context: Citation-tagged context block `[C1] ...`
            selected_chunks: Ordered list of selected RetrievedChunk items
            citation_map: Mapping from citation tag (`C1`) and chunk_id to RetrievedChunk
        """
        if not ranked_chunks:
            return "No relevant context retrieved.", [], {}

        selected: list[RetrievedChunk] = []
        doc_counts: dict[str, int] = defaultdict(int)
        seen_token_sets: list[set[str]] = []
        seen_parent_ids: set[str] = set()
        total_words = 0

        for cand in ranked_chunks:
            if len(selected) >= self.config.top_n_context:
                break
            if (
                selected
                and cand.rerank_score is not None
                and cand.rerank_score < self.config.min_rerank_score
            ):
                continue
            if doc_counts[cand.chunk.doc_id] >= self.config.max_chunks_per_doc:
                continue

            use_parent = (
                self.config.use_parent_text
                and cand.chunk.parent_text is not None
                and cand.chunk.parent_id is not None
            )
            if use_parent:
                assert cand.chunk.parent_id is not None
                if cand.chunk.parent_id in seen_parent_ids:
                    continue
                passage_text = cand.chunk.parent_text or cand.chunk.text
            else:
                passage_text = cand.chunk.text

            toks = set(tokenize_lexical(passage_text))
            is_near_dup = any(
                (len(toks & prev) / max(1, len(toks | prev))) >= 0.85 for prev in seen_token_sets
            )
            if is_near_dup:
                continue

            words_in_passage = len(passage_text.split())
            if selected and (total_words + words_in_passage > self.config.max_context_words):
                continue

            selected.append(cand)
            doc_counts[cand.chunk.doc_id] += 1
            seen_token_sets.append(toks)
            if use_parent and cand.chunk.parent_id is not None:
                seen_parent_ids.add(cand.chunk.parent_id)
            total_words += words_in_passage

        # Ensure at least the top candidate is included even if longer than max_context_words
        if not selected:
            selected.append(ranked_chunks[0])

        lines: list[str] = []
        citation_map: dict[str, RetrievedChunk] = {}
        for idx, item in enumerate(selected, start=1):
            cite_tag = f"C{idx}"
            text_body = (
                item.chunk.parent_text
                if (self.config.use_parent_text and item.chunk.parent_text)
                else item.chunk.text
            )
            lines.append(f"[{cite_tag}] (Source: {item.chunk.title} | ID: {item.chunk.chunk_id})\n{text_body}")
            citation_map[cite_tag] = item
            citation_map[item.chunk.chunk_id] = item

        return "\n\n".join(lines), selected, citation_map
