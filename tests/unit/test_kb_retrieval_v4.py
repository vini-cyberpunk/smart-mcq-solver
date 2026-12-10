"""Unit tests for kb_retrieval_v4.yaml config and scripts/build_rag_cache_v4.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_rag_cache_v4 import (
    audit_canonical_cache_health,
    build_or_load_v4_index,
    collect_ingestion_questions,
    format_audit_report,
    populate_context_cache,
    seed_wiki_cache_docs,
)
from tests.fixtures.sample_corpus import make_mock_wikipedia_transport, make_sample_questions

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import HashingEmbedder
from mcq_rag.reranking.reranker import LexicalOverlapReranker
from mcq_rag.schemas import Document
from mcq_rag.training.dl_rag import RAGContextCache


def test_kb_retrieval_v4_config_loads_expected_settings() -> None:
    cfg, _ = load_config(Path("configs/experiments/kb_retrieval_v4.yaml"))

    assert cfg.data.index_name == "wikipedia_parent_child_v4"

    assert cfg.wikipedia.results_limit == 8
    assert cfg.wikipedia.request_delay_seconds == 0.15
    assert cfg.wikipedia.cache_path == Path("data/knowledge_base/wiki_cache_v4.jsonl")

    assert cfg.chunking.strategy == "parent_child"
    assert cfg.chunking.chunk_words == 140
    assert cfg.chunking.overlap_words == 28
    assert cfg.chunking.parent_words == 360

    assert cfg.embedding.model_name == "BAAI/bge-base-en-v1.5"
    assert cfg.embedding.query_prefix == "Represent this sentence for searching relevant passages: "
    assert cfg.embedding.batch_size == 64
    assert cfg.embedding.normalize is True

    assert cfg.retrieval.mode == "hybrid"
    assert cfg.retrieval.query_mode == "option_contrast"
    assert cfg.retrieval.dense_top_k == 50
    assert cfg.retrieval.bm25_top_k == 50
    assert cfg.retrieval.fusion_top_k == 30

    assert cfg.reranking.model_name == "BAAI/bge-reranker-v2-m3"
    assert cfg.reranking.rerank_query_mode == "dual_fusion"
    assert cfg.reranking.dual_clean_weight == 0.55
    assert cfg.reranking.top_n_context == 5
    assert cfg.reranking.max_chunks_per_doc == 3
    assert cfg.reranking.max_context_words == 2000
    assert cfg.reranking.min_rerank_score == -100.0
    assert cfg.reranking.use_parent_text is True


def test_seed_wiki_cache_docs_reuses_docs_without_copying_stale_queries(tmp_path: Path) -> None:
    seed_path = tmp_path / "wiki_cache_v2.jsonl"
    target_path = tmp_path / "wiki_cache_v4.jsonl"

    d1 = Document(
        doc_id="wiki_1",
        title="Spin valve",
        text="A spin valve consists of ferromagnetic and antiferromagnetic layers.",
        origin_queries=["old query"],
    )
    d2 = Document(
        doc_id="wiki_2",
        title="Maximal acceleration",
        text="Eduardo R. Caianiello proposed the concept of maximal acceleration.",
    )
    records = [
        {"type": "doc", "document": d1.model_dump()},
        {"type": "doc", "document": d1.model_dump()},  # duplicate doc_id
        {"type": "query", "query": "stale query", "doc_ids": ["wiki_1"]},
        {"type": "doc", "document": d2.model_dump()},
    ]
    seed_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    seeded = seed_wiki_cache_docs(target_path, seed_path)
    assert seeded == 2

    lines = [json.loads(line) for line in target_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert all(rec["type"] == "doc" for rec in lines)
    assert all(rec["document"]["origin_queries"] == [] for rec in lines)

    # Idempotent on repeated call
    assert seed_wiki_cache_docs(target_path, seed_path) == 0


def test_build_rag_cache_v4_resumable_pipeline_and_audit(tmp_path: Path) -> None:
    cfg, _ = load_config(Path("configs/experiments/kb_retrieval_v4.yaml"))
    cfg = cfg.model_copy(
        update={
            "data": cfg.data.model_copy(update={"knowledge_base_dir": tmp_path / "kb"}),
            "wikipedia": cfg.wikipedia.model_copy(
                update={"cache_path": tmp_path / "kb" / "wiki_cache_v4.jsonl", "request_delay_seconds": 0.0}
            ),
            "embedding": cfg.embedding.model_copy(update={"backend": "hashing", "hashing_dim": 64}),
        }
    )

    sample_qs = make_sample_questions()
    # Give sample questions target canonical IDs to verify target cluster reporting
    canon_qs = [
        sample_qs[0].model_copy(update={"canonical_id": "C017"}),
        sample_qs[2].model_copy(update={"canonical_id": "C021"}),
    ]
    test_qs = [
        sample_qs[0].model_copy(update={"question_id": "test-0"}),  # duplicate clean_prompt
        sample_qs[2].model_copy(update={"question_id": "test-1"}),
    ]
    ing_qs = collect_ingestion_questions(canon_qs, test_qs)
    assert len(ing_qs) == 2

    embedder = HashingEmbedder(dimension=64)
    bundle = build_or_load_v4_index(
        cfg,
        ing_qs,
        embedder=embedder,
        expand_existing=True,
        ingestor_transport=make_mock_wikipedia_transport(),
    )
    assert bundle.manifest.index_name == "wikipedia_parent_child_v4"
    assert bundle.manifest.dense_passage_format == "title_colon_text"

    # Second call with resume=True loads persisted index instead of calling Wikipedia
    resumed_bundle = build_or_load_v4_index(
        cfg,
        ing_qs,
        embedder=embedder,
        resume=True,
    )
    assert resumed_bundle.manifest.corpus_sha256 == bundle.manifest.corpus_sha256

    ctx_path = tmp_path / "rag_contexts_v4.jsonl"
    ctx_cache = RAGContextCache(ctx_path)
    added_first = populate_context_cache(
        questions=[canon_qs[0]],
        ctx_cache=ctx_cache,
        bundle=resumed_bundle,
        reranker=LexicalOverlapReranker(),
        cfg=cfg,
        flush_every=1,
    )
    assert added_first == 1

    # Resume with second question; first must be skipped
    ctx_cache_reloaded = RAGContextCache(ctx_path)
    added_second = populate_context_cache(
        questions=canon_qs + test_qs,
        ctx_cache=ctx_cache_reloaded,
        bundle=resumed_bundle,
        reranker=LexicalOverlapReranker(),
        cfg=cfg,
        flush_every=1,
    )
    assert added_second == 1
    assert len(ctx_cache_reloaded) == 2

    audit = audit_canonical_cache_health(canon_qs, ctx_cache_reloaded)
    assert audit["total_canonical"] == 2
    assert audit["empty_count"] == 0
    assert "C017" in audit["target_clusters"]
    assert "C021" in audit["target_clusters"]
    report = format_audit_report(audit)
    assert "Canonical Cache Health & Retrieval Coverage Audit" in report
    assert "C017:" in report and "C021:" in report
