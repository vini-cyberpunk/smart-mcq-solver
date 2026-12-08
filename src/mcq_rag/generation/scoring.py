"""Zero-LLM retrieval-grounded option ranker for fast CPU-only end-to-end RAG evaluation."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from mcq_rag.reranking.reranker import CrossEncoderReranker
from mcq_rag.schemas import OPTION_LETTERS, MCQPrediction, MCQQuestion, OptionLetter, RetrievedChunk


class EvidenceCrossEncoderScorer:
    """Scores MCQ options A-E by CrossEncoder passage-entailment over retrieved chunks.

    Enables genuine end-to-end RAG evaluation (Closed-book vs BM25 vs Dense vs Hybrid)
    on CPU without hosted API keys, while producing valid citations to top-scoring chunks.
    """

    def __init__(self, reranker: CrossEncoderReranker | Any) -> None:
        self.reranker = reranker

    def score_question(
        self,
        question: MCQQuestion,
        context_chunks: list[RetrievedChunk],
        query_used: str = "",
        query_rewritten: bool = False,
        attempts: int = 1,
    ) -> MCQPrediction:
        t0 = time.perf_counter()
        prompt_text = question.clean_prompt or question.prompt
        option_scores: dict[OptionLetter, float] = {}
        best_chunk_for_top: str | None = None

        if not context_chunks:
            # Closed-book fallback using CrossEncoder query-option matching
            pairs = [(prompt_text, question.options[opt]) for opt in OPTION_LETTERS]
            raw = np.asarray(self.reranker.model.predict(pairs, show_progress_bar=False), dtype=np.float64)
            for opt, sc in zip(OPTION_LETTERS, raw.tolist(), strict=True):
                option_scores[opt] = float(sc)
        else:
            # Score every (question + option, chunk) pair so MS-MARCO CrossEncoder matches
            # natural passage granularity without concatenating unrelated chunks.
            pairs = []
            pair_meta: list[tuple[OptionLetter, str]] = []
            for opt in OPTION_LETTERS:
                opt_query = f"{prompt_text} {question.options[opt]}"
                for idx, rc in enumerate(context_chunks):
                    cite_tag = f"C{idx + 1}"
                    body = rc.chunk.parent_text or rc.chunk.text
                    pairs.append((opt_query, f"{rc.chunk.title}: {body}"))
                    pair_meta.append((opt, cite_tag))

            raw = np.asarray(self.reranker.model.predict(pairs, show_progress_bar=False), dtype=np.float64)
            per_opt: dict[OptionLetter, list[tuple[float, str]]] = {o: [] for o in OPTION_LETTERS}
            for (opt, cite_tag), sc in zip(pair_meta, raw.tolist(), strict=True):
                per_opt[opt].append((float(sc), cite_tag))

            best_cite_by_opt: dict[OptionLetter, str] = {}
            for opt in OPTION_LETTERS:
                best_sc, best_tag = max(per_opt[opt], key=lambda x: x[0])
                option_scores[opt] = best_sc
                best_cite_by_opt[opt] = best_tag

            top_opt = max(OPTION_LETTERS, key=lambda o: option_scores[o])
            best_chunk_for_top = best_cite_by_opt[top_opt]

        ranked = sorted(OPTION_LETTERS, key=lambda o: option_scores[o], reverse=True)[:3]
        scores_arr = np.array([option_scores[o] for o in OPTION_LETTERS], dtype=np.float64)
        exp = np.exp(scores_arr - np.max(scores_arr))
        probs = exp / np.sum(exp)
        top_prob = float(np.max(probs))
        cites = [best_chunk_for_top] if best_chunk_for_top else []
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return MCQPrediction(
            question_id=question.question_id,
            ranked_options=list(ranked),
            formatted_top3=" ".join(ranked),
            evidence_sufficient=bool(context_chunks),
            abstained=False,
            is_valid_output=True,
            parse_method="scorer",
            cited_chunk_ids=cites,
            valid_citations=cites,
            citation_validity=1.0 if cites else 0.0,
            rationale="Ranked options by CrossEncoder passage-entailment score.",
            confidence=round(top_prob, 4),
            latency_ms=latency_ms,
            query_rewritten=query_rewritten,
            attempts=attempts,
            used_query=query_used,
            retrieved_chunks=context_chunks,
        )
