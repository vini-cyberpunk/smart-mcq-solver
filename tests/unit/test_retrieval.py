"""Unit tests for FAISS, BM25, Hybrid RRF retrieval, and manifest validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fixtures.sample_corpus import make_sample_documents

from mcq_rag.chunking.chunkers import SentenceWindowChunker
from mcq_rag.config.settings import AppConfig, EmbeddingConfig
from mcq_rag.embeddings.embedder import HashingEmbedder
from mcq_rag.retrieval.bm25 import BM25Retriever
from mcq_rag.retrieval.dense import FAISSRetriever
from mcq_rag.retrieval.hybrid import reciprocal_rank_fusion
from mcq_rag.retrieval.index_store import IndexStore, _chunk_fingerprint
from mcq_rag.schemas import Chunk


def test_faiss_handles_small_corpus_empty_index_and_invalid_top_k() -> None:
    embedder = HashingEmbedder(dimension=64)
    retriever = FAISSRetriever(embedder)

    # Empty index returns [] rather than crashing
    assert retriever.retrieve("anything", top_k=5) == []

    with pytest.raises(ValueError):
        retriever.retrieve("anything", top_k=0)

    docs = make_sample_documents()[:2]
    chunks = SentenceWindowChunker(sentences_per_chunk=3, sentence_overlap=0).chunk_documents(docs)
    embs = embedder.encode_passages([c.text for c in chunks])
    retriever.build(chunks, embs)

    # Requesting top_k > ntotal must clamp cleanly without -1 negative indexing
    hits = retriever.retrieve("Heidegger time", top_k=100)
    assert len(hits) == len(chunks)
    assert all(h.rank == idx for idx, h in enumerate(hits, start=1))

    # Rebuilding resets instead of duplicating vectors
    retriever.build(chunks, embs)
    assert retriever.index.ntotal == len(chunks)


def test_bm25_exact_acronym_matching_and_positive_filter() -> None:
    docs = make_sample_documents()
    chunks = SentenceWindowChunker().chunk_documents(docs)
    bm25 = BM25Retriever()
    bm25.build(chunks)

    hits = bm25.retrieve("CEERS-93316 redshift", top_k=5)
    assert len(hits) >= 1
    assert hits[0].chunk.title == "CEERS-93316"
    assert all(h.score > 0.0 for h in hits)
    assert bm25.retrieve("zzzzunseenword1234", top_k=5) == []


def test_rrf_fuses_dense_and_bm25_and_manifest_validates(tmp_path: Path) -> None:
    docs = make_sample_documents()
    cfg = AppConfig(
        embedding=EmbeddingConfig(backend="hashing", hashing_dim=64),
    )
    cfg.data.knowledge_base_dir = tmp_path / "kb"
    embedder = HashingEmbedder(dimension=64)

    bundle = IndexStore.build_and_save(docs, embedder=embedder, config=cfg)
    assert bundle.manifest.num_documents == 4

    dense_hits = bundle.dense.retrieve("Heidegger time existence", top_k=4)
    bm25_hits = bundle.bm25.retrieve("Heidegger time existence", top_k=4)
    fused = reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=3)
    assert len(fused) <= 3
    assert fused[0].chunk.title == "Martin Heidegger"

    # Reload with matching config succeeds
    reloaded = IndexStore.load(embedder=embedder, config=cfg)
    assert reloaded.manifest.corpus_sha256 == bundle.manifest.corpus_sha256

    # Mismatched embedder fails loudly instead of silently returning corrupt results
    wrong_embedder = HashingEmbedder(dimension=128)
    with pytest.raises(ValueError, match="embedding_model mismatch"):
        IndexStore.load(embedder=wrong_embedder, config=cfg)


def test_incremental_sibling_embedding_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs = make_sample_documents()
    cfg_v1 = AppConfig(embedding=EmbeddingConfig(backend="hashing", hashing_dim=64))
    cfg_v1.data.knowledge_base_dir = tmp_path / "kb"
    cfg_v1.data.index_name = "idx_v1"
    embedder = HashingEmbedder(dimension=64)
    IndexStore.build_and_save(docs[:3], embedder=embedder, config=cfg_v1)

    encoded_batches: list[int] = []
    orig_encode = embedder.encode_passages

    def tracking_encode(texts: list[str], show_progress: bool = False):  # type: ignore[no-untyped-def]
        encoded_batches.append(len(texts))
        return orig_encode(texts, show_progress=show_progress)

    monkeypatch.setattr(embedder, "encode_passages", tracking_encode)

    cfg_v2 = AppConfig(embedding=EmbeddingConfig(backend="hashing", hashing_dim=64))
    cfg_v2.data.knowledge_base_dir = tmp_path / "kb"
    cfg_v2.data.index_name = "idx_v2"
    bundle_v2 = IndexStore.build_and_save(docs, embedder=embedder, config=cfg_v2)

    assert bundle_v2.manifest.num_documents == 4
    # Only chunks belonging to the 4th document are encoded; first 3 docs are reused
    assert len(encoded_batches) == 1
    assert encoded_batches[0] < bundle_v2.manifest.num_chunks


def test_dense_passage_includes_title_and_isolates_fingerprints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = make_sample_documents()[:2]
    cfg_v1 = AppConfig(embedding=EmbeddingConfig(backend="hashing", hashing_dim=64))
    cfg_v1.data.knowledge_base_dir = tmp_path / "kb"
    cfg_v1.data.index_name = "idx_title_v1"
    embedder = HashingEmbedder(dimension=64)

    encoded_inputs: list[str] = []
    orig_encode = embedder.encode_passages

    def capture_encode(texts: list[str], show_progress: bool = False):  # type: ignore[no-untyped-def]
        encoded_inputs.extend(texts)
        return orig_encode(texts, show_progress=show_progress)

    monkeypatch.setattr(embedder, "encode_passages", capture_encode)
    bundle_v1 = IndexStore.build_and_save(docs, embedder=embedder, config=cfg_v1)

    assert bundle_v1.manifest.dense_passage_format == "title_colon_text"
    assert encoded_inputs[0] == f"{bundle_v1.chunks[0].title}: {bundle_v1.chunks[0].text}"

    # Fingerprint depends on title as well as chunk_id + text
    c_a = Chunk(chunk_id="c0", doc_id="d1", title="Title One", chunk_index=0, text="Same body.")
    c_b = Chunk(chunk_id="c0", doc_id="d1", title="Title Two", chunk_index=0, text="Same body.")
    assert _chunk_fingerprint(c_a) != _chunk_fingerprint(c_b)

    # Simulate legacy title-less manifest on disk: must NOT be silently reused
    manifest_file = cfg_v1.index_dir() / "manifest.json"
    raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    raw_manifest.pop("dense_passage_format", None)
    manifest_file.write_text(json.dumps(raw_manifest), encoding="utf-8")

    encoded_inputs.clear()
    cfg_v2 = AppConfig(embedding=EmbeddingConfig(backend="hashing", hashing_dim=64))
    cfg_v2.data.knowledge_base_dir = tmp_path / "kb"
    cfg_v2.data.index_name = "idx_title_v2"
    bundle_v2 = IndexStore.build_and_save(docs, embedder=embedder, config=cfg_v2)
    assert len(encoded_inputs) == bundle_v2.manifest.num_chunks
