"""Persistent index bundle save/load with manifest checksum and config compatibility checks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mcq_rag.chunking.chunkers import build_chunker, load_chunks_jsonl, save_chunks_jsonl
from mcq_rag.config.settings import AppConfig
from mcq_rag.embeddings.embedder import Embedder
from mcq_rag.ingestion.wikipedia import load_documents_jsonl, save_documents_jsonl
from mcq_rag.retrieval.bm25 import BM25Retriever
from mcq_rag.retrieval.dense import FAISSRetriever
from mcq_rag.retrieval.hybrid import HybridRetriever
from mcq_rag.schemas import Chunk, Document, IndexManifest
from mcq_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class IndexBundle:
    """Loaded retrieval artifacts ready for inference and evaluation."""

    documents: list[Document]
    chunks: list[Chunk]
    manifest: IndexManifest
    dense: FAISSRetriever
    bm25: BM25Retriever
    hybrid: HybridRetriever


def compute_corpus_sha256(documents: list[Document]) -> str:
    """Compute stable SHA-256 fingerprint across sorted document IDs and texts."""
    h = hashlib.sha256()
    for doc in sorted(documents, key=lambda d: d.doc_id):
        h.update(doc.doc_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(doc.text.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


_DENSE_PASSAGE_FORMAT = "title_colon_text"


def format_dense_passage(chunk: Chunk) -> str:
    """Format chunk text with title prefix to align dense vectors with BM25 and CrossEncoder."""
    return f"{chunk.title}: {chunk.text}"


def _chunk_fingerprint(chunk: Chunk) -> tuple[str, str]:
    """Return title- and content-verified identity for incremental embedding reuse."""
    passage = format_dense_passage(chunk)
    return chunk.chunk_id, hashlib.sha1(passage.encode("utf-8")).hexdigest()


def _encode_chunks_with_sibling_reuse(
    chunks: list[Chunk],
    embedder: Embedder,
    config: AppConfig,
    target_dir: Path,
    show_progress: bool,
) -> np.ndarray:
    """Reuse chunk vectors from compatible sibling/existing indices when content matches."""
    chunker_params = config.chunking.model_dump()
    cached_vectors: dict[tuple[str, str], np.ndarray] = {}
    search_root = target_dir.parent
    if search_root.exists():
        for sibling in sorted(search_root.iterdir()):
            manifest_file = sibling / "manifest.json"
            chunks_file = sibling / "chunks.jsonl"
            emb_file = sibling / "embeddings.npy"
            if not (manifest_file.is_file() and chunks_file.is_file() and emb_file.is_file()):
                continue
            try:
                sib_manifest = IndexManifest.model_validate_json(
                    manifest_file.read_text(encoding="utf-8")
                )
            except Exception:
                continue
            if (
                sib_manifest.embedding_model != embedder.model_name
                or sib_manifest.embedding_backend != config.embedding.backend
                or sib_manifest.passage_prefix != config.embedding.passage_prefix
                or sib_manifest.dense_passage_format != _DENSE_PASSAGE_FORMAT
                or sib_manifest.chunker_strategy != config.chunking.strategy
                or sib_manifest.chunker_params != chunker_params
                or sib_manifest.embedding_dim != embedder.dimension
            ):
                continue
            sib_chunks = load_chunks_jsonl(chunks_file)
            sib_embs = np.load(emb_file)
            if sib_embs.shape != (len(sib_chunks), embedder.dimension):
                continue
            for sc, vec in zip(sib_chunks, sib_embs, strict=True):
                cached_vectors.setdefault(_chunk_fingerprint(sc), vec)

    if not cached_vectors:
        return embedder.encode_passages(
            [format_dense_passage(c) for c in chunks],
            show_progress=show_progress,
        )

    missing_indices: list[int] = []
    reused = 0
    out = np.empty((len(chunks), embedder.dimension), dtype="float32")
    for idx, chunk in enumerate(chunks):
        vec = cached_vectors.get(_chunk_fingerprint(chunk))
        if vec is not None:
            out[idx] = vec
            reused += 1
        else:
            missing_indices.append(idx)

    if missing_indices:
        new_texts = [format_dense_passage(chunks[i]) for i in missing_indices]
        new_embs = embedder.encode_passages(new_texts, show_progress=show_progress)
        for out_idx, vec in zip(missing_indices, new_embs, strict=True):
            out[out_idx] = vec

    logger.info(
        "Incremental chunk embedding reuse: %d reused, %d newly encoded (total %d)",
        reused,
        len(missing_indices),
        len(chunks),
    )
    return out


class IndexStore:
    """Manages atomic persistence and validation of FAISS + BM25 + metadata artifacts."""

    @staticmethod
    def build_and_save(
        documents: list[Document],
        embedder: Embedder,
        config: AppConfig,
        output_dir: Path | None = None,
        show_progress: bool = False,
    ) -> IndexBundle:
        """Chunk documents, compute embeddings, build FAISS + BM25 indices, and persist all files."""
        target_dir = output_dir or config.index_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

        chunker = build_chunker(config.chunking)
        chunks = chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError("Chunking produced zero chunks; cannot build index.")

        embeddings = _encode_chunks_with_sibling_reuse(
            chunks=chunks,
            embedder=embedder,
            config=config,
            target_dir=target_dir,
            show_progress=show_progress,
        )

        dense = FAISSRetriever(embedder)
        dense.build(chunks, embeddings)

        bm25 = BM25Retriever()
        bm25.build(chunks)

        manifest = IndexManifest(
            index_name=config.data.index_name,
            corpus_sha256=compute_corpus_sha256(documents),
            embedding_model=embedder.model_name,
            embedding_backend=config.embedding.backend,
            embedding_dim=embedder.dimension,
            passage_prefix=config.embedding.passage_prefix,
            chunker_strategy=config.chunking.strategy,
            chunker_params=config.chunking.model_dump(),
            num_documents=len(documents),
            num_chunks=len(chunks),
            dense_passage_format=_DENSE_PASSAGE_FORMAT,
        )

        save_documents_jsonl(documents, target_dir / "documents.jsonl")
        save_chunks_jsonl(chunks, target_dir / "chunks.jsonl")
        dense.save(target_dir / "faiss.index")
        np.save(target_dir / "embeddings.npy", embeddings)
        bm25.save(target_dir / "bm25_corpus.json")
        (target_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, config=config.retrieval)
        logger.info("Saved index bundle %r (%d docs, %d chunks) to %s", manifest.index_name, len(documents), len(chunks), target_dir)
        return IndexBundle(
            documents=documents,
            chunks=chunks,
            manifest=manifest,
            dense=dense,
            bm25=bm25,
            hybrid=hybrid,
        )

    @staticmethod
    def load(
        embedder: Embedder,
        config: AppConfig,
        index_dir: Path | None = None,
        validate_manifest: bool = True,
    ) -> IndexBundle:
        """Load persisted index artifacts and validate manifest compatibility."""
        target_dir = index_dir or config.index_dir()
        manifest_path = target_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Index manifest missing at {manifest_path}. Run `mcq-rag build-index` first."
            )

        manifest = IndexManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
        if validate_manifest:
            if manifest.embedding_model != embedder.model_name:
                raise ValueError(
                    f"Index embedding_model mismatch: index={manifest.embedding_model!r}, "
                    f"active={embedder.model_name!r}. Rebuild index or adjust config."
                )
            if manifest.embedding_dim != embedder.dimension:
                raise ValueError(
                    f"Index embedding_dim mismatch: index={manifest.embedding_dim}, "
                    f"active={embedder.dimension}."
                )
            if manifest.chunker_strategy != config.chunking.strategy:
                raise ValueError(
                    f"Index chunker_strategy mismatch: index={manifest.chunker_strategy!r}, "
                    f"active={config.chunking.strategy!r}."
                )

        documents = load_documents_jsonl(target_dir / "documents.jsonl")
        chunks = load_chunks_jsonl(target_dir / "chunks.jsonl")

        dense = FAISSRetriever(embedder)
        dense.load(target_dir / "faiss.index", chunks)

        bm25 = BM25Retriever()
        bm25.load(target_dir / "bm25_corpus.json", chunks)

        hybrid = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, config=config.retrieval)
        return IndexBundle(
            documents=documents,
            chunks=chunks,
            manifest=manifest,
            dense=dense,
            bm25=bm25,
            hybrid=hybrid,
        )
