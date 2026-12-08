"""Clean single-pass RAG pipeline and shared prediction/query helpers."""

from __future__ import annotations

import time
from typing import Any

from mcq_rag.config.settings import AppConfig
from mcq_rag.generation.parser import (
    ParsedMCQOutput,
    format_top3,
    parse_mcq_output,
    parse_pairwise_verify_output,
    validate_citations,
)
from mcq_rag.generation.prompts import (
    build_closed_book_mcq_prompt,
    build_grounded_mcq_prompt,
    build_pairwise_verify_prompt,
)
from mcq_rag.generation.providers import LLMProvider
from mcq_rag.generation.scoring import EvidenceCrossEncoderScorer
from mcq_rag.reranking.reranker import BaseReranker, ContextAssembler, apply_reranking
from mcq_rag.retrieval.hybrid import HybridRetriever
from mcq_rag.schemas import MCQPrediction, MCQQuestion, RetrievedChunk
from mcq_rag.utils.text import build_search_query, tokenize_lexical


def build_rewritten_query(question: MCQQuestion) -> str:
    """Reformulate query using salient stem terms (>=2 chars) plus rarest option contrasts."""
    contrast = build_search_query(question, mode="option_contrast")
    tokens = tokenize_lexical(contrast)
    salient = [t for t in tokens if len(t) >= 2]
    if not salient:
        return contrast
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in salient:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return " ".join(ordered[:18])


def compute_lexical_overlap(query: str, chunks: list[RetrievedChunk]) -> float:
    """Compute fraction of query tokens covered by the top retrieved chunks."""
    q_toks = {t for t in tokenize_lexical(query) if len(t) > 2}
    if not q_toks or not chunks:
        return 0.0
    doc_toks: set[str] = set()
    for rc in chunks[:3]:
        doc_toks.update(tokenize_lexical(f"{rc.chunk.title} {rc.chunk.text}"))
    return len(q_toks & doc_toks) / len(q_toks)


def options_lexical_jaccard(question: MCQQuestion, opt_a: str, opt_b: str) -> float:
    """Measure lexical overlap between two option texts to spot minimal-pair clause swaps."""
    tok_a = set(tokenize_lexical(question.options.get(opt_a, "")))  # type: ignore[call-overload]
    tok_b = set(tokenize_lexical(question.options.get(opt_b, "")))  # type: ignore[call-overload]
    union = tok_a | tok_b
    return (len(tok_a & tok_b) / len(union)) if union else 0.0


def run_pairwise_verification(
    llm_provider: LLMProvider,
    question: MCQQuestion,
    context_text: str,
    parsed: ParsedMCQOutput,
    *,
    require_order_invariant: bool = True,
    min_confidence: str = "high",
) -> tuple[ParsedMCQOutput, bool, int, int, int, float]:
    """Compare Top-1 vs Top-2 challenge-first and flip only on confirmed (optionally order-invariant) wins."""
    if not parsed.is_valid or len(parsed.ranked_options) < 2:
        return parsed, False, 0, 0, 0, 0.0
    opt_a, opt_b = parsed.ranked_options[0], parsed.ranked_options[1]
    allowed = {"high"} if min_confidence == "high" else {"high", "medium"}

    resp1 = llm_provider.generate(
        build_pairwise_verify_prompt(question, context_text, opt_a, opt_b, challenge_first=True),
        json_mode=True,
    )
    winner1, conf1 = parse_pairwise_verify_output(resp1.content, opt_a, opt_b)
    p_tok, c_tok, t_tok, cost = (
        resp1.prompt_tokens,
        resp1.completion_tokens,
        resp1.total_tokens,
        resp1.estimated_cost_usd,
    )

    should_flip = winner1 == opt_b and conf1 in allowed
    if should_flip and require_order_invariant:
        resp2 = llm_provider.generate(
            build_pairwise_verify_prompt(question, context_text, opt_a, opt_b, challenge_first=False),
            json_mode=True,
        )
        winner2, conf2 = parse_pairwise_verify_output(resp2.content, opt_a, opt_b)
        p_tok += resp2.prompt_tokens
        c_tok += resp2.completion_tokens
        t_tok += resp2.total_tokens
        cost += resp2.estimated_cost_usd
        should_flip = winner2 == opt_b and conf2 != "low"

    updated_parsed = parsed
    if should_flip:
        new_ranked = [opt_b, opt_a, *parsed.ranked_options[2:]]
        updated_parsed = ParsedMCQOutput(
            ranked_options=new_ranked,
            evidence_sufficient=parsed.evidence_sufficient,
            cited_chunk_ids=parsed.cited_chunk_ids,
            rationale=f"{parsed.rationale} [Verified flip {opt_a}->{opt_b}]".strip(),
            is_valid=True,
            parse_method=parsed.parse_method,
        )
    return updated_parsed, should_flip, p_tok, c_tok, t_tok, cost


def finalize_llm_prediction(
    question: MCQQuestion,
    raw_content: str,
    selected_chunks: list[RetrievedChunk],
    citation_map: dict[str, RetrievedChunk],
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    estimated_cost_usd: float,
    latency_ms: float,
    used_query: str,
    query_rewritten: bool = False,
    pairwise_verified: bool = False,
    pairwise_flipped: bool = False,
    attempts: int = 1,
    abstain_on_low_evidence: bool = False,
    backfill_for_submission: bool = False,
    parsed_override: ParsedMCQOutput | None = None,
) -> MCQPrediction:
    """Parse raw LLM text, verify citations against supplied context, and build MCQPrediction."""
    parsed = parsed_override if parsed_override is not None else parse_mcq_output(raw_content)
    valid_cites, cite_rate = validate_citations(parsed.cited_chunk_ids, set(citation_map.keys()))
    abstained = abstain_on_low_evidence and (
        (not parsed.evidence_sufficient) or (not selected_chunks)
    )
    formatted = format_top3(
        parsed.ranked_options,
        backfill_for_submission=backfill_for_submission,
    )
    confidence = 1.0 if (parsed.is_valid and len(parsed.ranked_options) == 3 and not abstained) else (
        0.5 if parsed.is_valid else 0.0
    )
    return MCQPrediction(
        question_id=question.question_id,
        ranked_options=parsed.ranked_options,
        formatted_top3=formatted,
        evidence_sufficient=parsed.evidence_sufficient,
        abstained=abstained,
        is_valid_output=parsed.is_valid,
        parse_method=parsed.parse_method,
        cited_chunk_ids=parsed.cited_chunk_ids,
        valid_citations=valid_cites,
        citation_validity=cite_rate,
        rationale=parsed.rationale,
        confidence=confidence,
        latency_ms=round(latency_ms, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd,
        query_rewritten=query_rewritten,
        pairwise_verified=pairwise_verified,
        pairwise_flipped=pairwise_flipped,
        attempts=attempts,
        used_query=used_query,
        raw_output=raw_content,
        retrieved_chunks=selected_chunks,
    )


class SinglePassRAGPipeline:
    """Deterministic single-pass RAG pipeline: retrieve -> rerank -> assemble -> generate."""

    def __init__(
        self,
        retriever: HybridRetriever | None,
        reranker: BaseReranker | None,
        config: AppConfig,
        llm_provider: LLMProvider | None = None,
        option_scorer: EvidenceCrossEncoderScorer | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.config = config
        self.llm_provider = llm_provider
        self.option_scorer = option_scorer
        self.context_assembler = ContextAssembler(config.reranking)

    def run(
        self,
        question: MCQQuestion,
        *,
        closed_book: bool = False,
        backfill_for_submission: bool = False,
    ) -> MCQPrediction:
        """Solve a single MCQ with optional closed-book (no retrieval) mode."""
        t0 = time.perf_counter()
        query_used = ""
        selected_chunks: list[RetrievedChunk] = []
        citation_map: dict[str, RetrievedChunk] = {}
        context_text = ""

        if not closed_book:
            if self.retriever is None:
                raise ValueError("Retriever is required unless closed_book=True.")
            query_used, candidates = self.retriever.retrieve_for_question(question)
            clean_query = question.clean_prompt or question.prompt
            reranked = apply_reranking(
                self.reranker,
                clean_query=clean_query,
                option_query=query_used,
                candidates=candidates,
                config=self.config.reranking,
            )
            context_text, selected_chunks, citation_map = self.context_assembler.assemble(reranked)

        if self.option_scorer is not None:
            pred = self.option_scorer.score_question(
                question=question,
                context_chunks=[] if closed_book else selected_chunks,
                query_used=query_used,
            )
            pred.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return pred

        if self.llm_provider is None:
            raise ValueError("Either llm_provider or option_scorer must be configured.")

        messages = (
            build_closed_book_mcq_prompt(question)
            if closed_book
            else build_grounded_mcq_prompt(
                question,
                context_text,
                allow_abstention=self.config.workflow.abstain_on_low_evidence,
            )
        )
        llm_resp = self.llm_provider.generate(messages, json_mode=True)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return finalize_llm_prediction(
            question=question,
            raw_content=llm_resp.content,
            selected_chunks=selected_chunks,
            citation_map=citation_map,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            total_tokens=llm_resp.total_tokens,
            estimated_cost_usd=llm_resp.estimated_cost_usd,
            latency_ms=total_ms,
            used_query=query_used,
            abstain_on_low_evidence=self.config.workflow.abstain_on_low_evidence,
            backfill_for_submission=backfill_for_submission,
        )

    def run_batch(self, questions: list[MCQQuestion], **kwargs: Any) -> list[MCQPrediction]:
        return [self.run(q, **kwargs) for q in questions]
