"""Typed configuration management combining YAML files, .env files, and env vars."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProjectConfig(BaseModel):
    name: str = "rag-mcq-solver"
    seed: int = 42


class DataConfig(BaseModel):
    raw_train_path: Path = Path("data/raw/train.csv")
    raw_test_path: Path = Path("data/raw/test.csv")
    sample_submission_path: Path = Path("data/raw/sample_submission.csv")
    processed_dir: Path = Path("data/processed")
    eval_qrels_path: Path = Path("data/eval/retrieval_qrels.jsonl")
    knowledge_base_dir: Path = Path("data/knowledge_base")
    index_name: str = "wikipedia_hybrid_v1"


class WikipediaConfig(BaseModel):
    language: str = "en"
    user_agent: str = "rag-mcq-solver/0.2"
    results_limit: int = Field(default=3, ge=1, le=10)
    cache_path: Path = Path("data/knowledge_base/wiki_cache.jsonl")
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=15.0, gt=0.0)
    request_delay_seconds: float = Field(default=0.1, ge=0.0)


class ChunkingConfig(BaseModel):
    strategy: Literal["legacy_sentence", "sentence_window", "recursive_token", "parent_child"] = (
        "sentence_window"
    )
    sentences_per_chunk: int = Field(default=4, ge=1, le=20)
    sentence_overlap: int = Field(default=1, ge=0, le=10)
    chunk_words: int = Field(default=160, ge=20, le=1000)
    overlap_words: int = Field(default=32, ge=0, le=500)
    parent_words: int = Field(default=320, ge=40, le=2000)
    max_words: int = Field(default=220, ge=20, le=1000)


class EmbeddingConfig(BaseModel):
    backend: Literal["sentence_transformer", "hashing"] = "sentence_transformer"
    model_name: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    passage_prefix: str = ""
    batch_size: int = Field(default=32, ge=1, le=512)
    normalize: bool = True
    hashing_dim: int = Field(default=384, ge=16, le=4096)


class RetrievalConfig(BaseModel):
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    query_mode: Literal["option_contrast", "prompt_only"] = "option_contrast"
    dense_top_k: int = Field(default=20, ge=1, le=200)
    bm25_top_k: int = Field(default=20, ge=1, le=200)
    fusion_top_k: int = Field(default=15, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    dense_weight: float = Field(default=1.0, ge=0.0)
    bm25_weight: float = Field(default=1.0, ge=0.0)


class RerankingConfig(BaseModel):
    enabled: bool = True
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_query_mode: Literal["inherit", "clean_prompt", "dual_fusion"] = "inherit"
    dual_clean_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    top_n_context: int = Field(default=4, ge=1, le=20)
    max_chunks_per_doc: int = Field(default=2, ge=1, le=10)
    max_context_words: int = Field(default=700, ge=50, le=8000)
    min_rerank_score: float = -5.0
    use_parent_text: bool = False


class GenerationConfig(BaseModel):
    provider: Literal[
        "gemini",
        "groq",
        "openai_compatible",
        "huggingface",
        "cross_encoder_scorer",
        "mock",
    ] = "gemini"
    model_name: str = "gemini-3.5-flash-lite"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=16, le=8192)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=6, ge=0, le=12)
    requests_per_minute: float | None = Field(default=None, gt=0.0)
    thinking_budget: int | None = Field(default=None, ge=0, le=24576)
    fallback_models: list[str] = Field(default_factory=list)
    base_url: str | None = None


class WorkflowConfig(BaseModel):
    mode: Literal["agentic", "single_pass"] = "agentic"
    evidence_score_threshold: float = -2.0
    max_rewrites: int = Field(default=1, ge=0, le=3)
    max_repairs: int = Field(default=1, ge=0, le=3)
    abstain_on_low_evidence: bool = False
    enable_pairwise_verifier: bool = False
    verify_score_threshold: float = Field(default=12.0, ge=-10.0, le=25.0)
    verify_option_jaccard: float = Field(default=0.90, ge=0.0, le=1.01)
    require_order_invariant_verify: bool = True
    verifier_min_confidence: Literal["high", "medium"] = "high"


class EvaluationConfig(BaseModel):
    seed: int = 42
    n_splits: int = Field(default=5, ge=2, le=10)
    retrieval_ks: list[int] = Field(default_factory=lambda: [1, 3, 5, 10, 15])


class EnvSettings(BaseSettings):
    """Runtime credentials and environment flags loaded from .env / environment."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    mcq_rag_log_level: str = Field(default="INFO", alias="MCQ_RAG_LOG_LEVEL")
    mcq_rag_config: str = Field(default="configs/default.yaml", alias="MCQ_RAG_CONFIG")


class AppConfig(BaseModel):
    """Complete validated application configuration."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    wikipedia: WikipediaConfig = Field(default_factory=WikipediaConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranking: RerankingConfig = Field(default_factory=RerankingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    comatch_training: dict[str, Any] = Field(default_factory=dict)

    def index_dir(self) -> Path:
        return self.data.knowledge_base_dir / self.data.index_name


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> tuple[AppConfig, EnvSettings]:
    """Load YAML configuration (plus optional overrides) and .env credentials."""
    load_dotenv(override=False)
    env = EnvSettings()
    resolved_path = Path(config_path or os.environ.get("MCQ_RAG_CONFIG") or "configs/default.yaml")
    raw_yaml: dict[str, Any] = {}
    if resolved_path.exists():
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw_yaml = loaded
    elif config_path is not None:
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    if overrides:
        raw_yaml = _deep_merge(raw_yaml, overrides)

    cfg = AppConfig.model_validate(raw_yaml)
    return cfg, env
