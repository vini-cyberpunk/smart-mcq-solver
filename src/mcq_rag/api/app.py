"""Lean FastAPI serving layer for RAG MCQ solving."""

from __future__ import annotations

from typing import Protocol

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from mcq_rag import __version__
from mcq_rag.config.settings import AppConfig, load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.generation.providers import build_llm_provider
from mcq_rag.generation.scoring import EvidenceCrossEncoderScorer
from mcq_rag.reranking.reranker import CrossEncoderReranker, build_reranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.schemas import OPTION_LETTERS, MCQPrediction, MCQQuestion, OptionLetter
from mcq_rag.utils.logging import configure_logging, get_logger
from mcq_rag.workflows.agent_graph import AgenticMCQWorkflow
from mcq_rag.workflows.pipeline import SinglePassRAGPipeline

logger = get_logger(__name__)


class SolverProtocol(Protocol):
    def run(self, question: MCQQuestion, *, backfill_for_submission: bool = False) -> MCQPrediction:
        """Solve an MCQQuestion and return structured MCQPrediction."""


class SolveRequest(BaseModel):
    """Validated API request payload for solving an MCQ."""

    question_id: str = Field(default="api-req-1", min_length=1)
    prompt: str = Field(min_length=3)
    options: dict[OptionLetter, str]


class SourceReference(BaseModel):
    """Source attribution entry returned alongside an MCQ answer."""

    cite_tag: str
    chunk_id: str
    doc_id: str
    title: str
    url: str
    score: float
    excerpt: str


class SolveResponse(BaseModel):
    """Structured API response payload."""

    question_id: str
    ranked_options: list[OptionLetter]
    formatted_top3: str
    evidence_sufficient: bool
    abstained: bool
    is_valid_output: bool
    rationale: str
    confidence: float
    citation_validity: float
    citations: list[SourceReference]
    query_rewritten: bool
    latency_ms: float
    total_tokens: int


def build_runtime_solver(config: AppConfig) -> SolverProtocol:
    """Instantiate configured index, embedder, reranker, generator/scorer, and workflow."""
    cfg, env = load_config()
    active = config or cfg
    embedder = build_embedder(active.embedding)
    bundle = IndexStore.load(embedder=embedder, config=active)
    reranker = build_reranker(active.reranking)

    if active.generation.provider == "cross_encoder_scorer":
        if not isinstance(reranker, CrossEncoderReranker):
            reranker = CrossEncoderReranker(active.reranking.model_name)
        scorer = EvidenceCrossEncoderScorer(reranker)
        if active.workflow.mode == "agentic":
            return AgenticMCQWorkflow(
                retriever=bundle.hybrid,
                reranker=reranker,
                config=active,
                option_scorer=scorer,
            )
        return SinglePassRAGPipeline(
            retriever=bundle.hybrid,
            reranker=reranker,
            config=active,
            option_scorer=scorer,
        )

    llm = build_llm_provider(active.generation, env)
    if active.workflow.mode == "agentic":
        return AgenticMCQWorkflow(
            retriever=bundle.hybrid,
            reranker=reranker,
            config=active,
            llm_provider=llm,
        )
    return SinglePassRAGPipeline(
        retriever=bundle.hybrid,
        reranker=reranker,
        config=active,
        llm_provider=llm,
    )


def create_app(
    solver: SolverProtocol | None = None,
    config: AppConfig | None = None,
) -> FastAPI:
    """Create configured FastAPI application (supports injected solver for offline testing)."""
    configure_logging()
    app = FastAPI(
        title="rag-mcq-solver API",
        version=__version__,
        description="Evaluation-driven Hybrid RAG API for multiple-choice question answering.",
    )
    app.state.config = config
    app.state.solver = solver

    def _get_solver() -> SolverProtocol:
        if app.state.solver is None:
            cfg, _ = load_config()
            active = app.state.config or cfg
            app.state.solver = build_runtime_solver(active)
        return app.state.solver  # type: ignore[no-any-return]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        try:
            _get_solver()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Solver not ready: {exc}") from exc
        return {"status": "ready"}

    @app.post("/solve", response_model=SolveResponse)
    def solve(req: SolveRequest, request: Request) -> SolveResponse:
        missing = [opt for opt in OPTION_LETTERS if opt not in req.options or not req.options[opt].strip()]
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing or empty options: {missing}")

        question = MCQQuestion(
            question_id=req.question_id,
            prompt=req.prompt.strip(),
            options=req.options,
        )
        try:
            active_solver = _get_solver()
            pred = active_solver.run(question)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Error solving request %s", req.question_id)
            raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc

        refs = [
            SourceReference(
                cite_tag=f"C{idx}",
                chunk_id=rc.chunk.chunk_id,
                doc_id=rc.chunk.doc_id,
                title=rc.chunk.title,
                url=rc.chunk.url,
                score=round(rc.score, 4),
                excerpt=rc.chunk.text[:240],
            )
            for idx, rc in enumerate(pred.retrieved_chunks, start=1)
        ]
        logger.info(
            "POST %s qid=%s valid=%s top3=%s latency_ms=%.1f",
            request.url.path,
            req.question_id,
            pred.is_valid_output,
            pred.formatted_top3,
            pred.latency_ms,
        )
        return SolveResponse(
            question_id=pred.question_id,
            ranked_options=pred.ranked_options,
            formatted_top3=pred.formatted_top3,
            evidence_sufficient=pred.evidence_sufficient,
            abstained=pred.abstained,
            is_valid_output=pred.is_valid_output,
            rationale=pred.rationale,
            confidence=pred.confidence,
            citation_validity=pred.citation_validity,
            citations=refs,
            query_rewritten=pred.query_rewritten,
            latency_ms=pred.latency_ms,
            total_tokens=pred.total_tokens,
        )

    return app
