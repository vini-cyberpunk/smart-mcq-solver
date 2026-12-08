"""Conditional LangGraph MCQ workflow with evidence assessment, query rewrite, and repair."""

from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from mcq_rag.config.settings import AppConfig
from mcq_rag.generation.parser import ParsedMCQOutput, parse_mcq_output
from mcq_rag.generation.prompts import build_grounded_mcq_prompt, build_repair_prompt
from mcq_rag.generation.providers import LLMProvider
from mcq_rag.generation.scoring import EvidenceCrossEncoderScorer
from mcq_rag.reranking.reranker import BaseReranker, ContextAssembler, apply_reranking
from mcq_rag.retrieval.hybrid import HybridRetriever
from mcq_rag.schemas import MCQPrediction, MCQQuestion, RetrievedChunk
from mcq_rag.utils.text import build_search_query
from mcq_rag.workflows.pipeline import (
    build_rewritten_query,
    compute_lexical_overlap,
    finalize_llm_prediction,
    options_lexical_jaccard,
    run_pairwise_verification,
)


class AgentState(TypedDict):
    """Typed graph state passed explicitly through every LangGraph node."""

    question: MCQQuestion
    query: str
    query_rewritten: bool
    pairwise_verified: bool
    pairwise_flipped: bool
    rewrite_attempts: int
    repair_attempts: int
    raw_hits: list[RetrievedChunk]
    reranked_hits: list[RetrievedChunk]
    evidence_ok: bool
    context_text: str
    selected_chunks: list[RetrievedChunk]
    citation_map: dict[str, RetrievedChunk]
    raw_output: str
    parsed: ParsedMCQOutput | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    scorer_prediction: MCQPrediction | None
    final_prediction: MCQPrediction | None
    start_time: float
    backfill_for_submission: bool


class AgenticMCQWorkflow:
    """LangGraph workflow implementing stateful retrieve -> rerank -> assess -> rewrite -> generate -> verify."""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: BaseReranker,
        config: AppConfig,
        llm_provider: LLMProvider | None = None,
        option_scorer: EvidenceCrossEncoderScorer | None = None,
    ) -> None:
        if llm_provider is None and option_scorer is None:
            raise ValueError("Either llm_provider or option_scorer must be provided.")
        self.retriever = retriever
        self.reranker = reranker
        self.config = config
        self.llm_provider = llm_provider
        self.option_scorer = option_scorer
        self.context_assembler = ContextAssembler(config.reranking)
        self.graph = self._build_graph()

    def _normalize_node(self, state: AgentState) -> dict[str, Any]:
        query = build_search_query(state["question"], mode=self.config.retrieval.query_mode)
        return {"query": query}

    def _retrieve_node(self, state: AgentState) -> dict[str, Any]:
        k = self.config.retrieval.fusion_top_k * (2 if state["query_rewritten"] else 1)
        hits = self.retriever.retrieve_query(state["query"], top_k=k)
        return {"raw_hits": hits}

    def _rerank_node(self, state: AgentState) -> dict[str, Any]:
        clean_query = state["question"].clean_prompt or state["question"].prompt
        reranked = apply_reranking(
            self.reranker,
            clean_query=clean_query,
            option_query=state["query"],
            candidates=state["raw_hits"],
            config=self.config.reranking,
        )
        return {"reranked_hits": reranked}

    def _assess_evidence_node(self, state: AgentState) -> dict[str, Any]:
        hits = state["reranked_hits"]
        if not hits:
            return {"evidence_ok": False}
        top_hit = hits[0]
        overlap = compute_lexical_overlap(state["query"], hits)
        if top_hit.rerank_score is not None:
            score_ok = top_hit.rerank_score >= self.config.workflow.evidence_score_threshold
        else:
            score_ok = overlap >= 0.20
        return {"evidence_ok": bool(score_ok and overlap >= 0.12)}

    def _route_after_evidence(self, state: AgentState) -> str:
        # Pure read-only routing predicate (state mutations happen strictly in nodes)
        if (
            not state["evidence_ok"]
            and state["rewrite_attempts"] < self.config.workflow.max_rewrites
        ):
            return "rewrite"
        return "assemble"

    def _rewrite_query_node(self, state: AgentState) -> dict[str, Any]:
        rewritten = build_rewritten_query(state["question"])
        return {
            "query": rewritten,
            "query_rewritten": True,
            "rewrite_attempts": state["rewrite_attempts"] + 1,
        }

    def _assemble_node(self, state: AgentState) -> dict[str, Any]:
        context_text, selected, citation_map = self.context_assembler.assemble(state["reranked_hits"])
        return {
            "context_text": context_text,
            "selected_chunks": selected,
            "citation_map": citation_map,
        }

    def _generate_node(self, state: AgentState) -> dict[str, Any]:
        if self.option_scorer is not None:
            pred = self.option_scorer.score_question(
                question=state["question"],
                context_chunks=state["selected_chunks"],
                query_used=state["query"],
                query_rewritten=state["query_rewritten"],
                attempts=1 + state["rewrite_attempts"],
            )
            return {"scorer_prediction": pred}

        assert self.llm_provider is not None
        messages = build_grounded_mcq_prompt(
            question=state["question"],
            context=state["context_text"],
            allow_abstention=self.config.workflow.abstain_on_low_evidence,
        )
        resp = self.llm_provider.generate(messages, json_mode=True)
        parsed = parse_mcq_output(resp.content)
        return {
            "raw_output": resp.content,
            "parsed": parsed,
            "prompt_tokens": state["prompt_tokens"] + resp.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + resp.completion_tokens,
            "total_tokens": state["total_tokens"] + resp.total_tokens,
            "estimated_cost_usd": state["estimated_cost_usd"] + resp.estimated_cost_usd,
        }

    def _route_after_generate(self, state: AgentState) -> str:
        if state["scorer_prediction"] is not None:
            return "finalize"
        parsed = state["parsed"]
        if (
            (parsed is None or not parsed.is_valid)
            and state["repair_attempts"] < self.config.workflow.max_repairs
            and self.llm_provider is not None
        ):
            return "repair"
        if self._should_pairwise_verify(state):
            return "verify"
        return "finalize"

    def _should_pairwise_verify(self, state: AgentState) -> bool:
        if not self.config.workflow.enable_pairwise_verifier or self.llm_provider is None:
            return False
        parsed = state["parsed"]
        if parsed is None or not parsed.is_valid or len(parsed.ranked_options) < 2:
            return False
        hits = state["selected_chunks"]
        if not hits:
            return False
        if not parsed.evidence_sufficient:
            return True
        if (
            options_lexical_jaccard(
                state["question"], parsed.ranked_options[0], parsed.ranked_options[1]
            )
            >= self.config.workflow.verify_option_jaccard
        ):
            return True
        top_score = hits[0].rerank_score
        if top_score is None:
            return True
        return top_score < self.config.workflow.verify_score_threshold

    def _verify_node(self, state: AgentState) -> dict[str, Any]:
        assert self.llm_provider is not None and state["parsed"] is not None
        updated_parsed, flipped, p_tok, c_tok, t_tok, cost = run_pairwise_verification(
            self.llm_provider,
            state["question"],
            state["context_text"],
            state["parsed"],
            require_order_invariant=self.config.workflow.require_order_invariant_verify,
            min_confidence=self.config.workflow.verifier_min_confidence,
        )
        return {
            "parsed": updated_parsed,
            "pairwise_verified": True,
            "pairwise_flipped": flipped,
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
            "total_tokens": state["total_tokens"] + t_tok,
            "estimated_cost_usd": state["estimated_cost_usd"] + cost,
        }

    def _repair_node(self, state: AgentState) -> dict[str, Any]:
        assert self.llm_provider is not None
        err = state["parsed"].error if state["parsed"] else "empty_output"
        messages = build_repair_prompt(
            question=state["question"],
            context=state["context_text"],
            invalid_output=state["raw_output"],
            error_reason=err or "invalid_json",
        )
        resp = self.llm_provider.generate(messages, json_mode=True)
        parsed = parse_mcq_output(resp.content)
        return {
            "raw_output": resp.content,
            "parsed": parsed,
            "repair_attempts": state["repair_attempts"] + 1,
            "prompt_tokens": state["prompt_tokens"] + resp.prompt_tokens,
            "completion_tokens": state["completion_tokens"] + resp.completion_tokens,
            "total_tokens": state["total_tokens"] + resp.total_tokens,
            "estimated_cost_usd": state["estimated_cost_usd"] + resp.estimated_cost_usd,
        }

    def _finalize_node(self, state: AgentState) -> dict[str, Any]:
        total_ms = (time.perf_counter() - state["start_time"]) * 1000.0
        if state["scorer_prediction"] is not None:
            pred = state["scorer_prediction"].model_copy(
                update={"latency_ms": round(total_ms, 2)}
            )
            return {"final_prediction": pred}

        pred = finalize_llm_prediction(
            question=state["question"],
            raw_content=state["raw_output"],
            selected_chunks=state["selected_chunks"],
            citation_map=state["citation_map"],
            prompt_tokens=state["prompt_tokens"],
            completion_tokens=state["completion_tokens"],
            total_tokens=state["total_tokens"],
            estimated_cost_usd=state["estimated_cost_usd"],
            latency_ms=total_ms,
            used_query=state["query"],
            query_rewritten=state["query_rewritten"],
            pairwise_verified=state["pairwise_verified"],
            pairwise_flipped=state["pairwise_flipped"],
            attempts=1 + state["rewrite_attempts"] + state["repair_attempts"],
            abstain_on_low_evidence=self.config.workflow.abstain_on_low_evidence,
            backfill_for_submission=state["backfill_for_submission"],
            parsed_override=state["parsed"],
        )
        return {"final_prediction": pred}

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("normalize", self._normalize_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("rerank", self._rerank_node)
        graph.add_node("assess_evidence", self._assess_evidence_node)
        graph.add_node("rewrite_query", self._rewrite_query_node)
        graph.add_node("assemble", self._assemble_node)
        graph.add_node("generate", self._generate_node)
        graph.add_node("repair", self._repair_node)
        graph.add_node("verify", self._verify_node)
        graph.add_node("finalize", self._finalize_node)

        graph.set_entry_point("normalize")
        graph.add_edge("normalize", "retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "assess_evidence")
        graph.add_conditional_edges(
            "assess_evidence",
            self._route_after_evidence,
            {"rewrite": "rewrite_query", "assemble": "assemble"},
        )
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("assemble", "generate")
        graph.add_conditional_edges(
            "generate",
            self._route_after_generate,
            {"repair": "repair", "verify": "verify", "finalize": "finalize"},
        )
        graph.add_conditional_edges(
            "repair",
            self._route_after_generate,
            {"repair": "repair", "verify": "verify", "finalize": "finalize"},
        )
        graph.add_edge("verify", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def run(
        self,
        question: MCQQuestion,
        *,
        backfill_for_submission: bool = False,
    ) -> MCQPrediction:
        initial: AgentState = {
            "question": question,
            "query": "",
            "query_rewritten": False,
            "pairwise_verified": False,
            "pairwise_flipped": False,
            "rewrite_attempts": 0,
            "repair_attempts": 0,
            "raw_hits": [],
            "reranked_hits": [],
            "evidence_ok": False,
            "context_text": "",
            "selected_chunks": [],
            "citation_map": {},
            "raw_output": "",
            "parsed": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "scorer_prediction": None,
            "final_prediction": None,
            "start_time": time.perf_counter(),
            "backfill_for_submission": backfill_for_submission,
        }
        result = self.graph.invoke(initial)
        final_pred = result["final_prediction"]
        assert isinstance(final_pred, MCQPrediction)
        return final_pred

    def run_batch(self, questions: list[MCQQuestion], **kwargs: Any) -> list[MCQPrediction]:
        return [self.run(q, **kwargs) for q in questions]
