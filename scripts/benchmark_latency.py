# CPU latency and throughput profiler across chunkers, retrievers, and rerankers
from __future__ import annotations

import json
import time
from pathlib import Path

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.ingestion.dataset import load_canonical_questions
from mcq_rag.reranking.reranker import CrossEncoderReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.utils.logging import configure_logging
from mcq_rag.utils.text import build_search_query


def main() -> None:
    configure_logging()
    cfg, _ = load_config()
    canon_rows = load_canonical_questions(cfg.data.processed_dir / "canonical_questions.jsonl")
    val_qs = [q for q, _, sp in canon_rows if sp == "val"][:20]

    embedder = build_embedder(cfg.embedding)
    bundle = IndexStore.load(embedder=embedder, config=cfg)
    reranker = CrossEncoderReranker(cfg.reranking.model_name)

    t_dense, t_bm25, t_hybrid, t_rerank = [], [], [], []
    for q in val_qs:
        query = build_search_query(q, mode=cfg.retrieval.query_mode)

        t0 = time.perf_counter()
        _ = bundle.dense.retrieve(query, top_k=20)
        t_dense.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = bundle.bm25.retrieve(query, top_k=20)
        t_bm25.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        hits = bundle.hybrid.retrieve_query(query, top_k=15, mode_override="hybrid")
        t_hybrid.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = reranker.rerank(query, hits)
        t_rerank.append((time.perf_counter() - t0) * 1000.0)

    def _stats(vals: list[float]) -> dict[str, float]:
        s = sorted(vals)
        return {
            "mean_ms": round(sum(vals) / len(vals), 2),
            "p50_ms": round(s[len(s) // 2], 2),
            "p95_ms": round(s[int(0.95 * (len(s) - 1))], 2),
        }

    report = {
        "index_name": bundle.manifest.index_name,
        "num_chunks": bundle.manifest.num_chunks,
        "num_queries": len(val_qs),
        "dense_top20": _stats(t_dense),
        "bm25_top20": _stats(t_bm25),
        "hybrid_rrf_top15": _stats(t_hybrid),
        "cross_encoder_rerank15": _stats(t_rerank),
    }
    out_path = Path("artifacts/experiments/latency_profile.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
