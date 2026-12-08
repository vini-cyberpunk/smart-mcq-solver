"""Run complete retrieval, reranking, workflow, and robustness ablations on the full index."""

from __future__ import annotations

import json
import time
from pathlib import Path

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.evaluation.metrics import compute_mcq_metrics, compute_retrieval_metrics
from mcq_rag.evaluation.rag_eval import evaluate_rag_groundedness
from mcq_rag.evaluation.tracker import ExperimentRecord, ExperimentTracker
from mcq_rag.generation.scoring import EvidenceCrossEncoderScorer
from mcq_rag.ingestion.dataset import load_canonical_questions, load_mcq_csv
from mcq_rag.reranking.reranker import CrossEncoderReranker, NoOpReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.utils.logging import configure_logging
from mcq_rag.utils.seeding import set_global_seed
from mcq_rag.workflows.agent_graph import AgenticMCQWorkflow
from mcq_rag.workflows.pipeline import SinglePassRAGPipeline


def _load_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                qrels[str(r["question_id"])] = set(r["relevant_doc_ids"])
    return qrels


def main() -> None:
    configure_logging()
    set_global_seed(42)
    cfg, _ = load_config()
    embedder = build_embedder(cfg.embedding)
    bundle = IndexStore.load(embedder=embedder, config=cfg)
    reranker_ce = CrossEncoderReranker(cfg.reranking.model_name)
    reranker_noop = NoOpReranker()
    scorer = EvidenceCrossEncoderScorer(reranker_ce)

    canon_rows = load_canonical_questions(cfg.data.processed_dir / "canonical_questions.jsonl")
    val_qs = [q for q, _, sp in canon_rows if sp == "val"]
    test_dev_qs = [q for q, _, sp in canon_rows if sp == "test_dev"]
    val_aug_qs = load_mcq_csv(cfg.data.processed_dir / "val_grouped.csv")
    qrels = _load_qrels(cfg.data.eval_qrels_path)

    tracker = ExperimentTracker()

    # 1. Retrieval mode + query formulation + reranking ablations on 39 val qrels (full 555-doc index)
    retrieval_ablations = []
    for mode in ["dense", "bm25", "hybrid"]:
        for qmode in ["prompt_only", "option_contrast"]:
            for use_rerank in [False, True]:
                t0 = time.perf_counter()
                ret_docs: dict[str, list[str]] = {}
                bundle.hybrid.config.mode = mode  # type: ignore[assignment]
                bundle.hybrid.config.query_mode = qmode  # type: ignore[assignment]
                active_rr = reranker_ce if use_rerank else reranker_noop
                for q in val_qs:
                    qry, hits = bundle.hybrid.retrieve_for_question(q, top_k=15)
                    ranked = active_rr.rerank(qry, hits)
                    ret_docs[q.question_id] = [h.chunk.doc_id for h in ranked]
                dt = round(time.perf_counter() - t0, 3)
                m = compute_retrieval_metrics(qrels, ret_docs, ks=[1, 3, 5, 10, 15])
                entry = {
                    "mode": mode,
                    "query_mode": qmode,
                    "reranker": use_rerank,
                    "elapsed_s": dt,
                    "metrics": m,
                }
                retrieval_ablations.append(entry)
                print("RET_ABL:", json.dumps(entry))

    Path("artifacts/experiments/full_index_retrieval_ablations.json").write_text(
        json.dumps(retrieval_ablations, indent=2), encoding="utf-8"
    )

    # 2. End-to-end MCQ answer ablations using deterministic CrossEncoder scorer (zero API cost)
    e2e_runs = [
        ("closed_book_ce", "val", val_qs, True, "dense", "prompt_only", False, 1, "single_pass"),
        ("bm25_multichunk_ce", "val", val_qs, False, "bm25", "option_contrast", True, 4, "single_pass"),
        ("dense_1chunk_prompt_ce", "val", val_qs, False, "dense", "prompt_only", True, 1, "single_pass"),
        ("dense_multichunk_ce", "val", val_qs, False, "dense", "option_contrast", True, 4, "single_pass"),
        ("hybrid_norerank_multichunk_ce", "val", val_qs, False, "hybrid", "option_contrast", False, 4, "single_pass"),
        ("hybrid_rerank_singlepass_ce", "val", val_qs, False, "hybrid", "option_contrast", True, 4, "single_pass"),
        ("hybrid_rerank_agentic_ce", "val", val_qs, False, "hybrid", "option_contrast", True, 4, "agentic"),
        ("hybrid_rerank_singlepass_test_dev", "test_dev", test_dev_qs, False, "hybrid", "option_contrast", True, 4, "single_pass"),
        ("hybrid_rerank_agentic_test_dev", "test_dev", test_dev_qs, False, "hybrid", "option_contrast", True, 4, "agentic"),
        ("hybrid_rerank_singlepass_val_aug396", "val_grouped_396", val_aug_qs, False, "hybrid", "option_contrast", True, 4, "single_pass"),
    ]

    for exp_id, split_name, qs, is_closed, rmode, qmode, use_rr, top_n, wf_mode in e2e_runs:
        t0 = time.perf_counter()
        cfg.retrieval.mode = rmode  # type: ignore[assignment]
        cfg.retrieval.query_mode = qmode  # type: ignore[assignment]
        cfg.reranking.top_n_context = top_n
        cfg.reranking.max_chunks_per_doc = 1 if top_n == 1 else 2
        bundle.hybrid.config = cfg.retrieval
        active_rr = reranker_ce if use_rr else reranker_noop

        if wf_mode == "agentic" and not is_closed:
            preds = AgenticMCQWorkflow(
                bundle.hybrid, active_rr, cfg, option_scorer=scorer
            ).run_batch(qs)
        else:
            pipe = SinglePassRAGPipeline(
                bundle.hybrid, active_rr, cfg, option_scorer=scorer
            )
            preds = [pipe.run(q, closed_book=is_closed) for q in qs]

        elapsed = round(time.perf_counter() - t0, 3)
        mcq_m = compute_mcq_metrics(qs, preds)
        rag_m = evaluate_rag_groundedness(qs, preds)
        merged = {**mcq_m, **rag_m}
        if not is_closed and split_name == "val":
            ret_ids = {
                q.question_id: [rc.chunk.doc_id for rc in p.retrieved_chunks]
                for q, p in zip(qs, preds, strict=True)
            }
            merged.update(compute_retrieval_metrics(qrels, ret_ids, ks=[1, 3, 5]))

        rec = ExperimentRecord(
            experiment_id=exp_id,
            dataset_version="canonical_v1",
            split_name=split_name,
            num_questions=len(qs),
            embedding_model="none" if is_closed else cfg.embedding.model_name,
            chunking_strategy="none" if is_closed else cfg.chunking.strategy,
            retrieval_method="closed_book" if is_closed else f"{rmode}+{qmode}(top{top_n})",
            reranker_model=active_rr.model_name,
            generation_model=cfg.reranking.model_name,
            workflow_mode="closed_book" if is_closed else wf_mode,
            metrics=merged,
            execution_time_s=elapsed,
        )
        tracker.log(rec)
        print(f"E2E [{exp_id}]:", json.dumps(merged))

    tracker.write_markdown_report()
    print("FULL ABLATIONS COMPLETE!")


if __name__ == "__main__":
    main()
