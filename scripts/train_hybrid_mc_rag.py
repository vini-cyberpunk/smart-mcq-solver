"""Resumable 5-fold hybrid dual-family Cross-Encoder + meta-ranker CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.ingestion.dataset import load_mcq_csv
from mcq_rag.reranking.reranker import CrossEncoderReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.submission import load_expected_submission_ids
from mcq_rag.training.dl_rag import RAGContextCache
from mcq_rag.training.hybrid_mc_rag import HybridTrainingConfig, run_hybrid_5fold_cv
from mcq_rag.utils.seeding import set_global_seed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _parse_folds(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--folds must contain at least one fold index")
    return [int(p) for p in parts]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for family delta checkpoints, OOF/test logits, submission.csv, and report",
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v3.jsonl"),
    )
    parser.add_argument("--nli-backbone", type=str, default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument(
        "--rel-backbone",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-12-v2",
        help="Orthogonal relevance cross-encoder (or 'none' to disable Family 2)",
    )
    parser.add_argument("--n-splits", type=_positive_int, default=5)
    parser.add_argument("--folds", type=_parse_folds, default="0,1,2,3,4")
    parser.add_argument("--epochs", type=_positive_int, default=2)
    parser.add_argument("--keep-last-n-layers", type=_nonnegative_int, default=4)
    parser.add_argument("--top-k-chunks", type=_positive_int, default=3)
    parser.add_argument("--max-length", type=_positive_int, default=512)
    parser.add_argument("--max-window-words", type=_positive_int, default=240)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--grad-accum-steps", type=_positive_int, default=8)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--l2-sp-weight", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--cluster-weight-power", type=float, default=0.5)
    parser.add_argument("--no-slot-balance", action="store_true")
    parser.add_argument("--no-dedup-clean", action="store_true")
    parser.add_argument("--meta-reg-c", type=float, default=0.25)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=_nonnegative_int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip folds whose oof_logits.npz and test_logits.npz already exist",
    )
    parser.add_argument(
        "--meta-only",
        action="store_true",
        help="Skip neural fold training and fit/evaluate OOF meta-ranker over completed folds",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_global_seed(args.seed)
    cfg, _ = load_config(args.config)

    sample_sub_path = cfg.data.sample_submission_path
    expected_test_ids = (
        load_expected_submission_ids(sample_sub_path) if sample_sub_path.is_file() else None
    )

    train_questions = load_mcq_csv(cfg.data.raw_train_path)
    test_questions = load_mcq_csv(cfg.data.raw_test_path)

    ctx_cache = RAGContextCache(args.context_cache)
    all_needed = train_questions + test_questions
    if any(ctx_cache.get(q) is None for q in all_needed):
        print(f"Populating missing entries in context cache: {args.context_cache}", flush=True)
        cache_cfg = cfg.model_copy(
            update={
                "retrieval": cfg.retrieval.model_copy(update={"fusion_top_k": 15}),
                "reranking": cfg.reranking.model_copy(update={"rerank_query_mode": "clean_prompt"}),
            }
        )
        embedder = build_embedder(cache_cfg.embedding)
        bundle = IndexStore.load(embedder, cache_cfg)
        reranker = CrossEncoderReranker(cache_cfg.reranking.model_name)
        added = ctx_cache.populate(all_needed, bundle.hybrid, reranker, cache_cfg)
        print(f"Populated {added} new questions into {args.context_cache}", flush=True)

    rel_backbone = None if args.rel_backbone.strip().lower() == "none" else args.rel_backbone
    hybrid_cfg = HybridTrainingConfig(
        nli_backbone=args.nli_backbone,
        rel_backbone=rel_backbone,
        n_splits=args.n_splits,
        seed=args.seed,
        epochs=args.epochs,
        keep_last_n_layers=args.keep_last_n_layers,
        top_k_chunks=args.top_k_chunks,
        max_length=args.max_length,
        max_window_words=args.max_window_words,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        label_smoothing=args.label_smoothing,
        l2_sp_weight=args.l2_sp_weight,
        ema_decay=args.ema_decay,
        cluster_weight_power=args.cluster_weight_power,
        balance_option_slots=not args.no_slot_balance,
        deduplicate_clean_realizations=not args.no_dedup_clean,
        meta_reg_c=args.meta_reg_c,
        grad_checkpointing=args.grad_checkpointing,
    )

    report = run_hybrid_5fold_cv(
        train_questions=train_questions,
        test_questions=test_questions,
        context_cache=ctx_cache,
        output_dir=args.output_dir,
        config=hybrid_cfg,
        folds=args.folds,
        resume=args.resume,
        meta_only=args.meta_only,
        expected_test_ids=expected_test_ids,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
