"""Core typed data contracts used across ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

OptionLetter = Literal["A", "B", "C", "D", "E"]
OPTION_LETTERS: tuple[OptionLetter, ...] = ("A", "B", "C", "D", "E")


class MCQQuestion(BaseModel):
    """Canonical representation of a five-option multiple-choice question."""

    question_id: str
    prompt: str
    options: dict[OptionLetter, str]
    answer: OptionLetter | None = None
    canonical_id: str | None = None
    clean_prompt: str | None = None

    @field_validator("options")
    @classmethod
    def validate_all_options_present(cls, value: dict[OptionLetter, str]) -> dict[OptionLetter, str]:
        missing = [opt for opt in OPTION_LETTERS if opt not in value or not str(value[opt]).strip()]
        if missing:
            raise ValueError(f"Missing or empty MCQ options: {missing}")
        return {opt: str(value[opt]).strip() for opt in OPTION_LETTERS}

    @classmethod
    def from_record(cls, record: dict[str, Any], idx: int = 0) -> MCQQuestion:
        """Construct an MCQQuestion from a raw CSV row or dictionary."""
        qid = str(record.get("id", idx))
        raw_ans = record.get("answer")
        ans: OptionLetter | None = None
        if raw_ans is not None and str(raw_ans).strip():
            norm_ans = str(raw_ans).strip().upper()
            if norm_ans not in OPTION_LETTERS:
                raise ValueError(f"Invalid answer label {norm_ans!r} for question {qid}")
            ans = norm_ans
        return cls(
            question_id=qid,
            prompt=str(record["prompt"]).strip(),
            options={opt: str(record[opt]).strip() for opt in OPTION_LETTERS},
            answer=ans,
            canonical_id=record.get("canonical_id"),
            clean_prompt=record.get("clean_prompt"),
        )


class Document(BaseModel):
    """Source document with explicit provenance metadata."""

    doc_id: str
    title: str
    url: str = ""
    source: str = "wikipedia"
    text: str
    origin_queries: list[str] = Field(default_factory=list)
    fetched_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class Chunk(BaseModel):
    """Chunked retrieval unit retaining parent document identity and optional parent text."""

    chunk_id: str
    doc_id: str
    title: str
    url: str = ""
    source: str = "wikipedia"
    chunk_index: int
    text: str
    parent_id: str | None = None
    parent_text: str | None = None
    word_count: int = 0


class RetrievedChunk(BaseModel):
    """Retrieved and optionally reranked chunk with score provenance."""

    chunk: Chunk
    score: float
    rank: int
    retriever_name: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


class IndexManifest(BaseModel):
    """Metadata manifest stored alongside persisted indices to prevent stale-cache bugs."""

    index_name: str
    corpus_sha256: str
    embedding_model: str
    embedding_backend: str
    embedding_dim: int
    passage_prefix: str
    chunker_strategy: str
    chunker_params: dict[str, Any]
    num_documents: int
    num_chunks: int
    dense_passage_format: str = "text_only"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class MCQPrediction(BaseModel):
    """Structured prediction output with groundedness, validity, and telemetry fields."""

    question_id: str
    ranked_options: list[OptionLetter] = Field(default_factory=list)
    formatted_top3: str = ""
    evidence_sufficient: bool = True
    abstained: bool = False
    is_valid_output: bool = True
    parse_method: Literal["json", "strict_fallback", "scorer", "invalid"] = "json"
    cited_chunk_ids: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    citation_validity: float = 0.0
    rationale: str = ""
    confidence: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    query_rewritten: bool = False
    pairwise_verified: bool = False
    pairwise_flipped: bool = False
    attempts: int = 1
    used_query: str = ""
    raw_output: str = ""
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
