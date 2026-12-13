"""Resumable 5-fold StratifiedGroupKFold CLI for CoMatchingOptionContrastNet (DCMN-Lite NLI-RAG)."""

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
from mcq_rag.training.comatch_mc_net import CoMatchTrainingConfig, run_comatch_5fold_cv
from mcq_rag.training.dl_rag import RAGContextCache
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
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/kb_retrieval_v4.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for fold delta checkpoints, OOF/test logits, submission.csv, and cv_report.json",
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v4.jsonl"),
    )
    parser.add_argument("--backbone", type=str, default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--n-splits", type=_positive_int, default=5)
    parser.add_argument("--folds", type=_parse_folds, default="0,1,2,3,4")
    parser.add_argument("--epochs", type=_positive_int, default=3)
    parser.add_argument("--keep-last-n-layers", type=_nonnegative_int, default=4)
    parser.add_argument("--top-k-chunks", type=_positive_int, default=3)
    parser.add_argument("--max-length", type=_positive_int, default=512)
    parser.add_argument("--max-window-words", type=_positive_int, default=240)
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--gate-lr", type=float, default=3e-3)
    parser.add_argument("--llrd", type=float, default=0.90)
    parser.add_argument("--grad-accum-steps", type=_positive_int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--beta-kl", type=float, default=0.25)
    parser.add_argument("--kl-temperature", type=float, default=2.0)
    parser.add_argument("--cluster-weight-power", type=float, default=0.5)
    parser.add_argument("--c1-rank-bonus", type=float, default=0.15)
    parser.add_argument("--no-slot-balance", action="store_true")
    parser.add_argument("--no-dedup-clean", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=_nonnegative_int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing zeroshot cache & skip folds whose oof_logits.npz and test_logits.npz already exist",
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
        embedder = build_embedder(cfg.embedding)
        bundle = IndexStore.load(embedder, cfg)
        reranker = CrossEncoderReranker(cfg.reranking.model_name)
        added = ctx_cache.populate(all_needed, bundle.hybrid, reranker, cfg)
        print(f"Populated {added} new questions into {args.context_cache}", flush=True)

    train_cfg = CoMatchTrainingConfig(
        backbone_name=args.backbone,
        n_splits=args.n_splits,
        seed=args.seed,
        epochs=args.epochs,
        keep_last_n_layers=args.keep_last_n_layers,
        top_k_chunks=args.top_k_chunks,
        max_length=args.max_length,
        max_window_words=args.max_window_words,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        gate_lr=args.gate_lr,
        llrd=args.llrd,
        grad_accum_steps=args.grad_accum_steps,
        warmup_ratio=args.warmup_ratio,
        label_smoothing=args.label_smoothing,
        beta_kl=args.beta_kl,
        kl_temperature=args.kl_temperature,
        cluster_weight_power=args.cluster_weight_power,
        balance_option_slots=not args.no_slot_balance,
        deduplicate_clean_realizations=not args.no_dedup_clean,
        grad_checkpointing=args.grad_checkpointing,
        c1_rank_bonus=args.c1_rank_bonus,
    )

    report = run_comatch_5fold_cv(
        train_questions=train_questions,
        test_questions=test_questions,
        context_cache=ctx_cache,
        output_dir=args.output_dir,
        config=train_cfg,
        folds=args.folds,
        resume=args.resume,
        expected_test_ids=expected_test_ids,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
