"""Unified Typer CLI entrypoint (`mcq-rag`) for audit, indexing, evaluation, serving, and prediction."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

from mcq_rag.api.app import SolverProtocol, build_runtime_solver, create_app
from mcq_rag.config.settings import AppConfig, load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.evaluation.metrics import compute_mcq_metrics, compute_retrieval_metrics
from mcq_rag.evaluation.rag_eval import evaluate_rag_groundedness
from mcq_rag.evaluation.tracker import ExperimentRecord, ExperimentTracker
from mcq_rag.generation.providers import MockLLMProvider, build_llm_provider
from mcq_rag.generation.scoring import EvidenceCrossEncoderScorer
from mcq_rag.ingestion.dataset import (
    load_canonical_questions,
    load_mcq_csv,
    write_processed_splits,
)
from mcq_rag.ingestion.wikipedia import WikipediaIngestor, load_documents_jsonl
from mcq_rag.reranking.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    NoOpReranker,
    build_reranker,
)
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.schemas import MCQQuestion
from mcq_rag.submission import load_expected_submission_ids, validate_submission_rows
from mcq_rag.utils.logging import configure_logging
from mcq_rag.utils.seeding import set_global_seed
from mcq_rag.workflows.agent_graph import AgenticMCQWorkflow
from mcq_rag.workflows.consensus import apply_canonical_cluster_consensus
from mcq_rag.workflows.pipeline import SinglePassRAGPipeline

app = typer.Typer(
    name="mcq-rag",
    help="Evaluation-Driven Hybrid RAG CLI for Multiple-Choice Question Answering.",
    no_args_is_help=True,
)


@app.command("audit-data")
def audit_data(
    config: Annotated[Path | None, typer.Option("--config", help="Path to YAML config")] = None,
) -> None:
    """Audit raw competition CSVs and generate leak-free canonical grouped splits."""
    cfg, _ = load_config(config)
    configure_logging()
    set_global_seed(cfg.evaluation.seed)
    train_qs = load_mcq_csv(cfg.data.raw_train_path)
    test_qs = load_mcq_csv(cfg.data.raw_test_path) if cfg.data.raw_test_path.exists() else None
    report = write_processed_splits(
        train_questions=train_qs,
        test_questions=test_qs,
        output_dir=cfg.data.processed_dir,
        n_splits=cfg.evaluation.n_splits,
        seed=cfg.evaluation.seed,
    )
    typer.echo(json.dumps(report, indent=2))


@app.command("build-index")
def build_index(
    config: Annotated[Path | None, typer.Option("--config", help="Path to YAML config")] = None,
    split: Annotated[
        str,
        typer.Option("--split", help="Canonical split to ingest: all | train | val | test_dev"),
    ] = "all",
    documents_path: Annotated[
        Path | None,
        typer.Option("--documents", help="Reuse an existing documents.jsonl instead of calling Wikipedia"),
    ] = None,
    expand_existing: Annotated[
        bool,
        typer.Option("--expand-existing", help="Expand cached queries that have fewer than results_limit docs"),
    ] = False,
    include_test_queries: Annotated[
        bool,
        typer.Option("--include-test-queries", help="Also ingest Wikipedia articles for unlabelled test prompts"),
    ] = False,
) -> None:
    """Ingest Wikipedia corpus (with restart-safe cache) and build FAISS + BM25 index bundle."""
    cfg, _ = load_config(config)
    configure_logging()
    set_global_seed(cfg.project.seed)

    if documents_path is not None:
        documents = load_documents_jsonl(documents_path)
    else:
        canonical_file = cfg.data.processed_dir / "canonical_questions.jsonl"
        if not canonical_file.exists():
            train_qs = load_mcq_csv(cfg.data.raw_train_path)
            write_processed_splits(
                train_questions=train_qs,
                test_questions=None,
                output_dir=cfg.data.processed_dir,
                n_splits=cfg.evaluation.n_splits,
                seed=cfg.evaluation.seed,
            )
        rows = load_canonical_questions(canonical_file)
        if split != "all":
            questions = [q for q, _, sp in rows if sp == split]
        else:
            questions = [q for q, _, _ in rows]
        if include_test_queries and cfg.data.raw_test_path.exists():
            questions = questions + load_mcq_csv(cfg.data.raw_test_path)
        with WikipediaIngestor(cfg.wikipedia) as ingestor:
            documents, missed = ingestor.ingest_questions(
                questions,
                expand_existing=expand_existing,
            )
        typer.echo(f"Ingested {len(documents)} documents (missed queries: {len(missed)})")

    embedder = build_embedder(cfg.embedding)
    bundle = IndexStore.build_and_save(
        documents=documents,
        embedder=embedder,
        config=cfg,
        show_progress=True,
    )
    typer.echo(
        json.dumps(
            {
                "index_name": bundle.manifest.index_name,
                "num_documents": bundle.manifest.num_documents,
                "num_chunks": bundle.manifest.num_chunks,
                "embedding_model": bundle.manifest.embedding_model,
                "chunker_strategy": bundle.manifest.chunker_strategy,
                "index_dir": str(cfg.index_dir()),
            },
            indent=2,
        )
    )


@app.command("evaluate")
def evaluate(
    config: Annotated[Path | None, typer.Option("--config", help="Path to YAML config")] = None,
    split: Annotated[str, typer.Option("--split", help="Canonical split: val | test_dev | train")] = "val",
    experiment_id: Annotated[str, typer.Option("--experiment-id")] = "eval_run",
    closed_book: Annotated[bool, typer.Option("--closed-book", help="Disable retrieval")] = False,
) -> None:
    """Evaluate configured RAG pipeline on a grouped canonical split and log experiment metrics."""
    cfg, env = load_config(config)
    configure_logging()
    set_global_seed(cfg.evaluation.seed)

    canon_rows = load_canonical_questions(cfg.data.processed_dir / "canonical_questions.jsonl")
    eval_qs = [q for q, _, sp in canon_rows if sp == split]
    if not eval_qs:
        raise ValueError(f"No questions found for split={split!r}")

    t0 = time.perf_counter()
    reranker: BaseReranker | None = None
    if closed_book and cfg.generation.provider != "cross_encoder_scorer":
        llm = build_llm_provider(cfg.generation, env)
        preds = SinglePassRAGPipeline(None, None, cfg, llm_provider=llm).run_batch(
            eval_qs, closed_book=True
        )
    else:
        embedder = build_embedder(cfg.embedding)
        bundle = IndexStore.load(embedder=embedder, config=cfg)
        reranker = build_reranker(cfg.reranking)

        if cfg.generation.provider == "cross_encoder_scorer":
            scorer_reranker = (
                reranker
                if isinstance(reranker, CrossEncoderReranker)
                else CrossEncoderReranker(cfg.reranking.model_name)
            )
            scorer = EvidenceCrossEncoderScorer(scorer_reranker)
            if cfg.workflow.mode == "agentic" and not closed_book:
                preds = AgenticMCQWorkflow(
                    bundle.hybrid, reranker, cfg, option_scorer=scorer
                ).run_batch(eval_qs)
            else:
                pipe = SinglePassRAGPipeline(bundle.hybrid, reranker, cfg, option_scorer=scorer)
                preds = [pipe.run(q, closed_book=closed_book) for q in eval_qs]
        else:
            llm = build_llm_provider(cfg.generation, env)
            if cfg.workflow.mode == "agentic" and not closed_book:
                preds = AgenticMCQWorkflow(
                    bundle.hybrid, reranker, cfg, llm_provider=llm
                ).run_batch(eval_qs)
            else:
                preds = SinglePassRAGPipeline(
                    bundle.hybrid, reranker, cfg, llm_provider=llm
                ).run_batch(eval_qs, closed_book=closed_book)

    elapsed = round(time.perf_counter() - t0, 3)
    merged_metrics: dict[str, float] = {
        **compute_mcq_metrics(eval_qs, preds),
        **evaluate_rag_groundedness(eval_qs, preds),
    }

    if cfg.data.eval_qrels_path.exists() and not closed_book:
        qrels: dict[str, set[str]] = {}
        with cfg.data.eval_qrels_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    qrels[str(rec["question_id"])] = {str(d) for d in rec["relevant_doc_ids"]}
        ret_ids = {
            q.question_id: [rc.chunk.doc_id for rc in p.retrieved_chunks]
            for q, p in zip(eval_qs, preds, strict=True)
            if q.question_id in qrels
        }
        scoped = {qid: rel for qid, rel in qrels.items() if qid in ret_ids}
        if scoped:
            merged_metrics.update(
                compute_retrieval_metrics(scoped, ret_ids, ks=cfg.evaluation.retrieval_ks)
            )

    tracker = ExperimentTracker()
    record = ExperimentRecord(
        experiment_id=experiment_id,
        dataset_version="canonical_v1",
        split_name=split,
        num_questions=len(eval_qs),
        embedding_model="none" if closed_book else cfg.embedding.model_name,
        chunking_strategy="none" if closed_book else cfg.chunking.strategy,
        retrieval_method="closed_book" if closed_book else f"{cfg.retrieval.mode}+{cfg.retrieval.query_mode}",
        reranker_model=(
            "none"
            if (reranker is None or isinstance(reranker, NoOpReranker))
            else reranker.model_name
        ),
        generation_model=cfg.generation.model_name,
        workflow_mode="closed_book" if closed_book else cfg.workflow.mode,
        metrics=merged_metrics,
        execution_time_s=elapsed,
        config_snapshot=cfg.model_dump(mode="json"),
    )
    out_file = tracker.log(record)
    tracker.write_markdown_report()
    typer.echo(json.dumps({"experiment_file": str(out_file), "metrics": merged_metrics}, indent=2))


def _prediction_cache_key(question: MCQQuestion, cfg: AppConfig) -> str:
    """Stable hash of stripped prompt, options, and active inference configuration."""
    payload = {
        "prompt_schema": "v2_rationale_first",
        "clean_prompt": question.clean_prompt,
        "options": [question.options[k] for k in ("A", "B", "C", "D", "E")],
        "provider": cfg.generation.provider,
        "model": cfg.generation.model_name,
        "thinking_budget": cfg.generation.thinking_budget,
        "max_tokens": cfg.generation.max_tokens,
        "workflow_mode": cfg.workflow.mode,
        "evidence_score_threshold": cfg.workflow.evidence_score_threshold,
        "enable_pairwise_verifier": cfg.workflow.enable_pairwise_verifier,
        "verify_score_threshold": cfg.workflow.verify_score_threshold,
        "verify_option_jaccard": cfg.workflow.verify_option_jaccard,
        "require_order_invariant_verify": cfg.workflow.require_order_invariant_verify,
        "verifier_min_confidence": cfg.workflow.verifier_min_confidence,
        "retrieval_mode": cfg.retrieval.mode,
        "query_mode": cfg.retrieval.query_mode,
        "dense_top_k": cfg.retrieval.dense_top_k,
        "bm25_top_k": cfg.retrieval.bm25_top_k,
        "fusion_top_k": cfg.retrieval.fusion_top_k,
        "reranking_enabled": cfg.reranking.enabled,
        "reranker_model": cfg.reranking.model_name,
        "rerank_query_mode": cfg.reranking.rerank_query_mode,
        "dual_clean_weight": cfg.reranking.dual_clean_weight,
        "top_n_context": cfg.reranking.top_n_context,
        "max_chunks_per_doc": cfg.reranking.max_chunks_per_doc,
        "max_context_words": cfg.reranking.max_context_words,
        "min_rerank_score": cfg.reranking.min_rerank_score,
        "use_parent_text": cfg.reranking.use_parent_text,
        "chunk_strategy": cfg.chunking.strategy,
        "chunk_words": cfg.chunking.chunk_words,
        "parent_words": cfg.chunking.parent_words,
        "index_name": cfg.data.index_name,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@app.command("predict")
def predict(
    input_csv: Annotated[Path, typer.Option("--input", help="Input MCQ CSV path")],
    output_csv: Annotated[Path, typer.Option("--output", help="Output submission CSV path")] = Path(
        "submission.csv"
    ),
    config: Annotated[Path | None, typer.Option("--config", help="Path to YAML config")] = None,
    sample_submission: Annotated[
        Path,
        typer.Option("--sample-submission", help="CSV whose ordered IDs define valid output"),
    ] = Path("data/raw/sample_submission.csv"),
    provider: Annotated[
        str | None,
        typer.Option(
            "--provider",
            help="Override the configured provider (mock runs closed-book and needs no index)",
        ),
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Optional row limit")] = None,
    cache_path: Annotated[Path, typer.Option("--cache-path", help="Incremental cache JSONL")] = Path(
        "artifacts/cache/predict_cache.jsonl"
    ),
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Disable dedup/resume cache")] = False,
    cluster_consensus: Annotated[
        bool,
        typer.Option("--cluster-consensus", help="Apply unsupervised paraphrase majority consensus per canonical cluster"),
    ] = False,
) -> None:
    """Run RAG predictions on an MCQ CSV and export Kaggle-formatted predictions."""
    cfg, _ = load_config(config)
    if provider is not None:
        cfg = cfg.model_copy(
            update={
                "generation": cfg.generation.model_copy(
                    update={"provider": provider}
                )
            }
        )
        if provider not in {
            "gemini",
            "groq",
            "openai_compatible",
            "huggingface",
            "cross_encoder_scorer",
            "mock",
        }:
            raise typer.BadParameter(f"Unsupported provider: {provider}")
    configure_logging()
    set_global_seed(cfg.project.seed)

    questions = load_mcq_csv(input_csv)
    if limit is not None:
        if limit < 1:
            raise typer.BadParameter("--limit must be positive.")
        questions = questions[:limit]
    expected_ids = load_expected_submission_ids(sample_submission)
    if len(questions) > len(expected_ids):
        raise ValueError(
            f"Input has {len(questions)} rows but sample submission has only {len(expected_ids)} IDs."
        )
    expected_ids = expected_ids[: len(questions)]

    cache: dict[str, tuple[str, bool]] = {}
    if not no_cache and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    formatted = str(rec["formatted_top3"])
                    valid = bool(rec["is_valid_output"])
                    tokens = formatted.split()
                    if valid and len(tokens) == 3 and len(set(tokens)) == 3 and all(
                        len(token) == 1 and token in "ABCDE" for token in tokens
                    ):
                        cache[str(rec["key"])] = (formatted, valid)

    mock_mode = cfg.generation.provider == "mock"
    mock_solver: SinglePassRAGPipeline | None = None
    runtime_solver: SolverProtocol | None = None
    if mock_mode:
        mock_solver = SinglePassRAGPipeline(
            None,
            None,
            cfg,
            llm_provider=MockLLMProvider(model_name=cfg.generation.model_name),
        )
    else:
        runtime_solver = build_runtime_solver(cfg)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not no_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, str]] = []
    invalid_count = 0
    cache_hits = 0
    total = len(questions)

    cache_fh = cache_path.open("a", encoding="utf-8") if not no_cache else None
    try:
        for idx, q in enumerate(questions, start=1):
            key = _prediction_cache_key(q, cfg) if not no_cache else ""
            if not no_cache and key in cache:
                formatted_top3, is_valid = cache[key]
                cache_hits += 1
            else:
                if mock_solver is not None:
                    pred = mock_solver.run(
                        q, closed_book=True, backfill_for_submission=True
                    )
                else:
                    assert runtime_solver is not None
                    pred = runtime_solver.run(q, backfill_for_submission=True)
                formatted_top3 = pred.formatted_top3
                is_valid = pred.is_valid_output
                if not no_cache and cache_fh is not None and is_valid:
                    cache[key] = (formatted_top3, is_valid)
                    cache_fh.write(
                        json.dumps({"key": key, "formatted_top3": formatted_top3, "is_valid_output": is_valid})
                        + "\n"
                    )
                    cache_fh.flush()
            if not is_valid:
                invalid_count += 1
            rows_out.append({"ID": q.question_id, "Prediction": formatted_top3})
            if idx % 25 == 0 or idx == total:
                typer.echo(
                    f"Predicted {idx}/{total} (cache_hits: {cache_hits}, raw invalid: {invalid_count})"
                )
    finally:
        if cache_fh is not None:
            cache_fh.close()

    if cluster_consensus and rows_out:
        top3_map = {r["ID"]: r["Prediction"] for r in rows_out}
        cons_map, cons_stats = apply_canonical_cluster_consensus(questions, top3_map)
        for row in rows_out:
            row["Prediction"] = cons_map[row["ID"]]
        typer.echo(
            f"Applied canonical cluster consensus across {cons_stats['clusters']} clusters "
            f"(updated {cons_stats['rows_updated']} rows)"
        )

    validate_submission_rows(rows_out, expected_ids)
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["ID", "Prediction"])
        writer.writeheader()
        writer.writerows(rows_out)

    typer.echo(
        f"Saved {len(rows_out)} predictions to {output_csv} "
        f"(cache_hits: {cache_hits}, raw invalid outputs backfilled: {invalid_count})"
    )
    typer.echo(f"Validated {len(rows_out)} ordered sample IDs and three distinct A-E choices.")


@app.command("serve")
def serve(
    config: Annotated[Path | None, typer.Option("--config", help="Path to YAML config")] = None,
    host: Annotated[str, typer.Option("--host")] = "0.0.0.0",
    port: Annotated[int, typer.Option("--port")] = 8000,
) -> None:
    """Launch FastAPI inference server."""
    cfg, _ = load_config(config)
    fastapi_app = create_app(config=cfg)
    uvicorn.run(fastapi_app, host=host, port=port)
