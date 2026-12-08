"""Offline integration tests covering Wikipedia cache, LangGraph agentic routing, and FastAPI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from tests.fixtures.sample_corpus import (
    make_mock_wikipedia_transport,
    make_sample_documents,
    make_sample_questions,
)

from mcq_rag.api.app import create_app
from mcq_rag.config.settings import (
    AppConfig,
    EmbeddingConfig,
    RerankingConfig,
    WikipediaConfig,
    WorkflowConfig,
)
from mcq_rag.embeddings.embedder import HashingEmbedder
from mcq_rag.generation.providers import MockLLMProvider
from mcq_rag.ingestion.wikipedia import WikipediaIngestor
from mcq_rag.reranking.reranker import LexicalOverlapReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.workflows.agent_graph import AgenticMCQWorkflow
from mcq_rag.workflows.pipeline import SinglePassRAGPipeline


def test_wikipedia_ingestor_retries_and_resumes_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "wiki_cache.jsonl"
    questions = make_sample_questions()
    with WikipediaIngestor(
        WikipediaConfig(cache_path=cache_file, max_retries=2, request_delay_seconds=0.0),
        transport=make_mock_wikipedia_transport(),
    ) as ingestor:
        docs, missed = ingestor.ingest_questions(questions[:2])

    assert len(docs) == 1
    assert docs[0].title == "Martin Heidegger"
    assert len(missed) == 1
    assert cache_file.exists()

    # Second run with failing transport must still recover cached doc without network calls
    with WikipediaIngestor(
        WikipediaConfig(cache_path=cache_file, max_retries=0, request_delay_seconds=0.0),
        transport=make_mock_wikipedia_transport(),
    ) as ingestor2:
        docs2, _ = ingestor2.ingest_questions([questions[0]])
    assert len(docs2) == 1
    assert docs2[0].doc_id == docs[0].doc_id


def test_single_pass_and_agentic_workflow_behaviors(tmp_path: Path) -> None:
    docs = make_sample_documents()
    questions = make_sample_questions()
    cfg = AppConfig(
        embedding=EmbeddingConfig(backend="hashing", hashing_dim=128),
        reranking=RerankingConfig(enabled=True, top_n_context=2),
        workflow=WorkflowConfig(mode="agentic", evidence_score_threshold=100.0, max_rewrites=1, max_repairs=1),
    )
    cfg.data.knowledge_base_dir = tmp_path / "kb"
    embedder = HashingEmbedder(dimension=128)
    bundle = IndexStore.build_and_save(docs, embedder=embedder, config=cfg)
    reranker = LexicalOverlapReranker()

    # 1. Single-pass: context reaches LLM and LLM called exactly once
    mock_llm = MockLLMProvider()
    single = SinglePassRAGPipeline(bundle.hybrid, reranker, cfg, llm_provider=mock_llm)
    pred = single.run(questions[0])
    assert pred.is_valid_output
    assert len(mock_llm.call_history) == 1
    assert "[C1]" in mock_llm.call_history[0][-1]["content"]
    assert pred.citation_validity == 1.0

    # 2. Agentic workflow: triggers rewrite when threshold high, AND triggers repair on invalid JSON!
    call_counter = {"n": 0}

    def flaky_responder(_: list[dict[str, str]]) -> str:
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return "Sorry, I am unsure and rambling without JSON."
        return json.dumps(
            {
                "ranked_options": ["B", "A", "C"],
                "evidence_sufficient": True,
                "cited_chunk_ids": ["C1"],
                "rationale": "Grounded in [C1].",
            }
        )

    flaky_llm = MockLLMProvider(responder=flaky_responder)
    agent = AgenticMCQWorkflow(bundle.hybrid, reranker, cfg, llm_provider=flaky_llm)
    agent_pred = agent.run(questions[0])

    assert agent_pred.query_rewritten is True
    assert agent_pred.attempts == 3  # initial + 1 rewrite + 1 repair
    assert agent_pred.is_valid_output is True
    assert agent_pred.ranked_options == ["B", "A", "C"]

    # 3. Pairwise semantic verification node flips Top-1 <-> Top-2 when verifier prefers rank-2
    verify_calls = {"n": 0}

    def verifier_responder(_: list[dict[str, str]]) -> str:
        verify_calls["n"] += 1
        if verify_calls["n"] == 1:
            return json.dumps(
                {
                    "ranked_options": ["B", "C", "A"],
                    "evidence_sufficient": True,
                    "cited_chunk_ids": ["C1"],
                    "rationale": "Initial pick B.",
                }
            )
        return json.dumps({"winner": "C", "confidence": "high", "reason": "C matches [C1] polarity."})

    verify_cfg = cfg.model_copy(
        update={
            "workflow": WorkflowConfig(
                mode="agentic",
                evidence_score_threshold=-5.0,
                enable_pairwise_verifier=True,
                verify_score_threshold=20.0,
            )
        }
    )
    verify_agent = AgenticMCQWorkflow(
        bundle.hybrid, reranker, verify_cfg, llm_provider=MockLLMProvider(responder=verifier_responder)
    )
    v_pred = verify_agent.run(questions[0])
    assert v_pred.pairwise_verified is True
    assert v_pred.pairwise_flipped is True
    assert v_pred.ranked_options == ["C", "B", "A"]

    # Position bias guard: if verifier always picks whichever option appears first, do NOT flip
    def position_biased_responder(messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"]
        if "Compare ONLY these two candidate options" not in user_msg:
            return json.dumps(
                {
                    "ranked_options": ["B", "C", "A"],
                    "evidence_sufficient": True,
                    "cited_chunk_ids": ["C1"],
                    "rationale": "Initial pick B.",
                }
            )
        after_header = user_msg.split("against the retrieved evidence:\n", 1)[1]
        first_letter = after_header.strip()[0]
        return json.dumps({"winner": first_letter, "confidence": "high", "reason": "Primacy bias."})

    bias_agent = AgenticMCQWorkflow(
        bundle.hybrid, reranker, verify_cfg, llm_provider=MockLLMProvider(responder=position_biased_responder)
    )
    bias_pred = bias_agent.run(questions[0])
    assert bias_pred.pairwise_verified is True
    assert bias_pred.pairwise_flipped is False
    assert bias_pred.ranked_options == ["B", "C", "A"]


def test_fastapi_endpoints_end_to_end(tmp_path: Path) -> None:
    docs = make_sample_documents()
    cfg = AppConfig(embedding=EmbeddingConfig(backend="hashing", hashing_dim=128))
    cfg.data.knowledge_base_dir = tmp_path / "kb"
    embedder = HashingEmbedder(dimension=128)
    bundle = IndexStore.build_and_save(docs, embedder=embedder, config=cfg)
    pipeline = SinglePassRAGPipeline(bundle.hybrid, LexicalOverlapReranker(), cfg, llm_provider=MockLLMProvider())

    app = create_app(solver=pipeline, config=cfg)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200

    resp = client.post(
        "/solve",
        json={
            "question_id": "test-q1",
            "prompt": "What is the photometric redshift of CEERS-93316?",
            "options": {
                "A": "z = 6.0",
                "B": "z = 16.7 corresponding to 235.8 million years after the Big Bang",
                "C": "z = 3.0",
                "D": "z = 10.0",
                "E": "z = 1.0",
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_valid_output"] is True
    assert body["ranked_options"][0] == "B"
    assert len(body["citations"]) >= 1

    # Invalid payload missing option E returns 422
    bad = client.post(
        "/solve",
        json={"prompt": "Valid prompt?", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}},
    )
    assert bad.status_code == 422
