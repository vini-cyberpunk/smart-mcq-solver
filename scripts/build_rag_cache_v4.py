"""Resumable v4 Wikipedia KB builder, hybrid index creator, and RAG context cache populator."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from mcq_rag.config.settings import AppConfig, load_config
from mcq_rag.embeddings.embedder import Embedder, SentenceTransformerEmbedder, build_embedder
from mcq_rag.ingestion.dataset import (
    load_canonical_questions,
    load_mcq_csv,
    write_processed_splits,
)
from mcq_rag.ingestion.wikipedia import WikipediaIngestor
from mcq_rag.reranking.reranker import BaseReranker, CrossEncoderReranker, build_reranker
from mcq_rag.retrieval.index_store import IndexBundle, IndexStore
from mcq_rag.schemas import OPTION_LETTERS, Document, MCQQuestion
from mcq_rag.training.dl_rag import RAGContextCache, question_signature
from mcq_rag.utils.logging import configure_logging, get_logger
from mcq_rag.utils.seeding import set_global_seed
from mcq_rag.utils.text import _STOPWORDS, strip_prompt_wrappers, tokenize_lexical

logger = get_logger(__name__)

TARGET_AUDIT_CLUSTERS: tuple[str, ...] = (
    "C017",
    "C021",
    "C158",
    "C173",
    "C149",
    "C170",
    "C193",
    "C119",
    "C054",
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/kb_retrieval_v4.yaml"),
        help="Path to v4 retrieval YAML config",
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v4.jsonl"),
        help="Output JSONL path for populated RAG contexts",
    )
    parser.add_argument(
        "--seed-wiki-cache",
        type=Path,
        default=Path("data/knowledge_base/wiki_cache_v2.jsonl"),
        help="Optional prior Wikipedia JSONL cache whose docs are reused when --expand-existing is set",
    )
    parser.add_argument(
        "--expand-existing",
        action="store_true",
        help="Seed/reuse cached Wikipedia docs from --seed-wiki-cache and expand queries up to results_limit",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing v4 index bundle if present and append only missing context cache entries",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force rebuilding the FAISS + BM25 index even if manifest.json exists",
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Overwrite --context-cache instead of resuming existing entries",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Skip ingestion/indexing/population and audit an existing --context-cache",
    )
    parser.add_argument(
        "--flush-every",
        type=_positive_int,
        default=10,
        help="Flush context cache to disk every N unique questions",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override (e.g. cuda or cpu) for embedder and reranker",
    )
    return parser


def seed_wiki_cache_docs(
    target_cache_path: Path,
    seed_cache_path: Path,
) -> int:
    """Seed unique `doc` records from a prior Wikipedia cache into `target_cache_path`.

    Only `doc` payloads are copied (never stale prior `query -> doc_ids` mappings), so
    all queries still execute with updated search extraction while avoiding redundant
    `prop=extracts` downloads for already-cached Wikipedia articles.
    """
    if not seed_cache_path.is_file():
        return 0

    existing_doc_ids: set[str] = set()
    if target_cache_path.is_file():
        with target_cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get("type") == "doc":
                    doc_obj = entry.get("document") or {}
                    if "doc_id" in doc_obj:
                        existing_doc_ids.add(str(doc_obj["doc_id"]))

    seeded_docs: list[Document] = []
    with seed_cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("type") != "doc":
                continue
            doc = Document.model_validate(entry["document"])
            if doc.doc_id in existing_doc_ids:
                continue
            existing_doc_ids.add(doc.doc_id)
            # Clear stale prior origin_queries so v4 tracks clean provenance
            seeded_docs.append(doc.model_copy(update={"origin_queries": []}))

    if not seeded_docs:
        return 0

    target_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with target_cache_path.open("a", encoding="utf-8") as fh:
        for doc in seeded_docs:
            fh.write(json.dumps({"type": "doc", "document": doc.model_dump()}) + "\n")
        fh.flush()
    return len(seeded_docs)


def load_or_create_canonical_questions(cfg: AppConfig) -> list[MCQQuestion]:
    """Load all 200 canonical questions, creating processed splits if absent."""
    canonical_path = cfg.data.processed_dir / "canonical_questions.jsonl"
    if not canonical_path.is_file():
        train_qs = load_mcq_csv(cfg.data.raw_train_path)
        test_qs = load_mcq_csv(cfg.data.raw_test_path) if cfg.data.raw_test_path.is_file() else None
        write_processed_splits(
            train_questions=train_qs,
            test_questions=test_qs,
            output_dir=cfg.data.processed_dir,
            n_splits=cfg.evaluation.n_splits,
            seed=cfg.evaluation.seed,
        )
    rows = load_canonical_questions(canonical_path)
    return [q for q, _, _ in rows]


def collect_ingestion_questions(
    canonical_questions: list[MCQQuestion],
    test_questions: list[MCQQuestion],
) -> list[MCQQuestion]:
    """Combine all canonical questions with any unique clean prompts from test.csv."""
    combined: list[MCQQuestion] = []
    seen_prompts: set[str] = set()
    for q in [*canonical_questions, *test_questions]:
        clean_p = (q.clean_prompt or strip_prompt_wrappers(q.prompt, lowercase=False)).strip()
        if clean_p and clean_p not in seen_prompts:
            seen_prompts.add(clean_p)
            combined.append(q)
    return combined


def _build_runtime_embedder(cfg: AppConfig, device: str | None = None) -> Embedder:
    if device is not None and cfg.embedding.backend == "sentence_transformer":
        return SentenceTransformerEmbedder(
            model_name=cfg.embedding.model_name,
            query_prefix=cfg.embedding.query_prefix,
            passage_prefix=cfg.embedding.passage_prefix,
            batch_size=cfg.embedding.batch_size,
            normalize=cfg.embedding.normalize,
            device=device,
        )
    return build_embedder(cfg.embedding)


def _build_runtime_reranker(cfg: AppConfig, device: str | None = None) -> BaseReranker:
    if not cfg.reranking.enabled:
        return build_reranker(cfg.reranking)
    return CrossEncoderReranker(model_name=cfg.reranking.model_name, device=device)


def build_or_load_v4_index(
    cfg: AppConfig,
    ingestion_questions: list[MCQQuestion],
    *,
    embedder: Embedder,
    seed_wiki_cache: Path | None = None,
    expand_existing: bool = False,
    resume: bool = False,
    rebuild_index: bool = False,
    ingestor_transport: Any = None,
) -> IndexBundle:
    """Load an existing v4 index bundle or ingest Wikipedia + build a fresh one."""
    manifest_path = cfg.index_dir() / "manifest.json"
    if resume and not rebuild_index and manifest_path.is_file():
        logger.info("Resuming from existing index bundle at %s", cfg.index_dir())
        return IndexStore.load(embedder=embedder, config=cfg)

    if expand_existing and seed_wiki_cache is not None:
        seeded = seed_wiki_cache_docs(cfg.wikipedia.cache_path, seed_wiki_cache)
        if seeded > 0:
            logger.info("Seeded %d Wikipedia docs from %s into %s", seeded, seed_wiki_cache, cfg.wikipedia.cache_path)

    with WikipediaIngestor(cfg.wikipedia, transport=ingestor_transport) as ingestor:
        documents, missed = ingestor.ingest_questions(
            ingestion_questions,
            cache_path=cfg.wikipedia.cache_path,
            expand_existing=expand_existing,
        )
    logger.info(
        "Wikipedia ingestion finished: %d unique documents, %d missed queries",
        len(documents),
        len(missed),
    )
    return IndexStore.build_and_save(
        documents=documents,
        embedder=embedder,
        config=cfg,
        show_progress=True,
    )


def populate_context_cache(
    questions: list[MCQQuestion],
    ctx_cache: RAGContextCache,
    bundle: IndexBundle,
    reranker: BaseReranker | None,
    cfg: AppConfig,
    *,
    flush_every: int = 10,
) -> int:
    """Populate unseen unique MCQ signatures in flushed batches of `flush_every`."""
    unique_todo: list[MCQQuestion] = []
    seen_sigs: set[str] = set()
    for q in questions:
        sig = question_signature(q)
        if ctx_cache.get(q) is None and sig not in seen_sigs:
            seen_sigs.add(sig)
            unique_todo.append(q)

    total_todo = len(unique_todo)
    if total_todo == 0:
        logger.info("Context cache already complete (%d entries).", len(ctx_cache))
        return 0

    total_added = 0
    t0 = time.perf_counter()
    for start in range(0, total_todo, flush_every):
        batch = unique_todo[start : start + flush_every]
        added = ctx_cache.populate(batch, bundle.hybrid, reranker, cfg)
        total_added += added
        done = min(total_todo, start + len(batch))
        elapsed = time.perf_counter() - t0
        rate = done / max(1e-6, elapsed)
        eta_s = (total_todo - done) / max(1e-6, rate)
        print(
            f"[v4 cache] {done}/{total_todo} unseen populated (+{added}, total cached={len(ctx_cache)}, "
            f"elapsed={elapsed:.1f}s, eta={eta_s:.1f}s)",
            flush=True,
        )
    return total_added


def _gold_distinctive_tokens(question: MCQQuestion) -> set[str]:
    """Return distinctive non-stopword lexical tokens from the gold option."""
    if question.answer is None:
        return set()
    doc_freq: Counter[str] = Counter()
    opt_tokens: dict[str, set[str]] = {}
    for opt in OPTION_LETTERS:
        toks = {
            t
            for t in tokenize_lexical(question.options[opt])
            if t not in _STOPWORDS and (len(t) > 1 or ord(t) > 127)
        }
        opt_tokens[opt] = toks
        for tok in toks:
            doc_freq[tok] += 1
    gold_toks = opt_tokens[question.answer]
    distinctive = {t for t in gold_toks if doc_freq[t] <= 2}
    return distinctive if distinctive else gold_toks


def audit_canonical_cache_health(
    canonical_questions: list[MCQQuestion],
    ctx_cache: RAGContextCache,
    *,
    target_ids: tuple[str, ...] = TARGET_AUDIT_CLUSTERS,
) -> dict[str, Any]:
    """Compute Cache Health & Retrieval Coverage Audit on the canonical clusters."""
    empty_count = 0
    one_chunk_count = 0
    lt3_chunk_count = 0
    five_chunk_count = 0
    chunk_counts: list[int] = []
    gold_coverages: list[float] = []
    zero_gold_ids: list[str] = []
    target_details: dict[str, dict[str, Any]] = {}

    target_set = set(target_ids)
    for q in canonical_questions:
        cid = q.canonical_id or q.question_id
        chunks = ctx_cache.get(q) or []
        n_chunks = len(chunks)
        chunk_counts.append(n_chunks)
        if n_chunks == 0:
            empty_count += 1
        if n_chunks == 1:
            one_chunk_count += 1
        if n_chunks < 3:
            lt3_chunk_count += 1
        if n_chunks >= 5:
            five_chunk_count += 1

        gold_dist = _gold_distinctive_tokens(q)
        ctx_toks: set[str] = set()
        for ch in chunks:
            ctx_toks.update(tokenize_lexical(f"{ch.get('title', '')} {ch.get('text', '')}"))
        matched = sorted(gold_dist & ctx_toks)
        cov = (len(matched) / len(gold_dist)) if gold_dist else 1.0
        gold_coverages.append(cov)
        if gold_dist and not matched:
            zero_gold_ids.append(cid)

        if cid in target_set:
            titles = list(dict.fromkeys(str(ch.get("title", "")) for ch in chunks if ch.get("title")))
            scores = [
                round(float(ch["rerank_score"]), 3)
                for ch in chunks
                if ch.get("rerank_score") is not None
            ]
            target_details[cid] = {
                "chunks": n_chunks,
                "titles": titles,
                "scores": scores,
                "gold_hits": len(matched),
                "gold_total": len(gold_dist),
                "gold_coverage": round(cov, 4),
                "matched_tokens": matched[:8],
                "missing_tokens": sorted(gold_dist - ctx_toks)[:8],
            }

    total = len(canonical_questions)
    mean_chunks = round(sum(chunk_counts) / max(1, total), 2)
    mean_gold_cov = round(sum(gold_coverages) / max(1, total), 4)
    return {
        "total_canonical": total,
        "empty_count": empty_count,
        "one_chunk_count": one_chunk_count,
        "lt3_chunk_count": lt3_chunk_count,
        "five_chunk_count": five_chunk_count,
        "mean_chunks": mean_chunks,
        "mean_gold_distinctive_coverage": mean_gold_cov,
        "zero_gold_coverage_count": len(zero_gold_ids),
        "zero_gold_cluster_ids": zero_gold_ids,
        "target_clusters": {cid: target_details[cid] for cid in target_ids if cid in target_details},
    }


def format_audit_report(audit: dict[str, Any]) -> str:
    """Format a concise human-readable Cache Health & Retrieval Coverage Audit."""
    lines = [
        "=== Canonical Cache Health & Retrieval Coverage Audit ===",
        (
            f"Canonical clusters: {audit['total_canonical']} | "
            f"empty={audit['empty_count']} | 1-chunk={audit['one_chunk_count']} | "
            f"<3-chunk={audit['lt3_chunk_count']} | 5-chunk={audit['five_chunk_count']} | "
            f"mean_chunks={audit['mean_chunks']:.2f}"
        ),
        (
            f"Gold distinctive-token coverage: mean={audit['mean_gold_distinctive_coverage']:.4f} | "
            f"zero-coverage={audit['zero_gold_coverage_count']} {audit['zero_gold_cluster_ids']}"
        ),
        "Target cluster status:",
    ]
    for cid, info in audit["target_clusters"].items():
        lines.append(
            f"  {cid}: chunks={info['chunks']} | "
            f"gold_cov={info['gold_hits']}/{info['gold_total']} ({info['gold_coverage']:.2f}) | "
            f"titles={info['titles']} | missing={info['missing_tokens']}"
        )
    return "\n".join(lines)


def main() -> None:
    args = build_parser().parse_args()
    cfg, _ = load_config(args.config)
    configure_logging()
    set_global_seed(cfg.project.seed)

    canonical_questions = load_or_create_canonical_questions(cfg)

    if args.overwrite_cache and not args.audit_only and args.context_cache.exists():
        args.context_cache.unlink()

    ctx_cache = RAGContextCache(args.context_cache)
    if not args.audit_only:
        train_questions = load_mcq_csv(cfg.data.raw_train_path)
        test_questions = load_mcq_csv(cfg.data.raw_test_path) if cfg.data.raw_test_path.is_file() else []
        ingestion_questions = collect_ingestion_questions(canonical_questions, test_questions)

        embedder = _build_runtime_embedder(cfg, device=args.device)
        bundle = build_or_load_v4_index(
            cfg,
            ingestion_questions,
            embedder=embedder,
            seed_wiki_cache=args.seed_wiki_cache,
            expand_existing=args.expand_existing,
            resume=args.resume,
            rebuild_index=args.rebuild_index,
        )
        reranker = _build_runtime_reranker(cfg, device=args.device)
        populate_context_cache(
            questions=train_questions + test_questions,
            ctx_cache=ctx_cache,
            bundle=bundle,
            reranker=reranker,
            cfg=cfg,
            flush_every=args.flush_every,
        )

    audit = audit_canonical_cache_health(canonical_questions, ctx_cache)
    print(format_audit_report(audit), flush=True)


if __name__ == "__main__":
    main()
