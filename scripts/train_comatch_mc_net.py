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
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--n-splits", type=_positive_int, default=None)
    parser.add_argument("--folds", type=_parse_folds, default="0,1,2,3,4")
    parser.add_argument("--epochs", type=_positive_int, default=None)
    parser.add_argument("--keep-last-n-layers", type=_nonnegative_int, default=None)
    parser.add_argument("--top-k-chunks", type=_positive_int, default=None)
    parser.add_argument("--max-length", type=_positive_int, default=None)
    parser.add_argument("--max-window-words", type=_positive_int, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--gate-lr", type=float, default=None)
    parser.add_argument("--llrd", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=_positive_int, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--beta-kl", type=float, default=None)
    parser.add_argument("--kl-temperature", type=float, default=None)
    parser.add_argument("--cluster-weight-power", type=float, default=None)
    parser.add_argument("--c1-rank-bonus", type=float, default=None)
    parser.add_argument("--no-slot-balance", action="store_true")
    parser.add_argument("--no-dedup-clean", action="store_true")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--seed", type=_nonnegative_int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing zeroshot cache & skip folds whose oof_logits.npz and test_logits.npz already exist",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg, _ = load_config(args.config)
    ct = cfg.comatch_training

    seed = int(args.seed if args.seed is not None else ct.get("seed", 42))
    set_global_seed(seed)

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
        backbone_name=str(
            args.backbone or ct.get("backbone_name", "cross-encoder/nli-deberta-v3-base")
        ),
        n_splits=int(args.n_splits if args.n_splits is not None else ct.get("n_splits", 5)),
        seed=seed,
        epochs=int(args.epochs if args.epochs is not None else ct.get("epochs", 3)),
        keep_last_n_layers=int(
            args.keep_last_n_layers
            if args.keep_last_n_layers is not None
            else ct.get("keep_last_n_layers", 4)
        ),
        top_k_chunks=int(
            args.top_k_chunks if args.top_k_chunks is not None else ct.get("top_k_chunks", 3)
        ),
        max_length=int(
            args.max_length if args.max_length is not None else ct.get("max_length", 512)
        ),
        max_window_words=int(
            args.max_window_words
            if args.max_window_words is not None
            else ct.get("max_window_words", 240)
        ),
        backbone_lr=float(
            args.backbone_lr if args.backbone_lr is not None else ct.get("backbone_lr", 2e-5)
        ),
        head_lr=float(args.head_lr if args.head_lr is not None else ct.get("head_lr", 1e-4)),
        gate_lr=float(args.gate_lr if args.gate_lr is not None else ct.get("gate_lr", 3e-3)),
        llrd=float(args.llrd if args.llrd is not None else ct.get("llrd", 0.90)),
        grad_accum_steps=int(
            args.grad_accum_steps
            if args.grad_accum_steps is not None
            else ct.get("grad_accum_steps", 8)
        ),
        warmup_ratio=float(
            args.warmup_ratio if args.warmup_ratio is not None else ct.get("warmup_ratio", 0.1)
        ),
        label_smoothing=float(
            args.label_smoothing
            if args.label_smoothing is not None
            else ct.get("label_smoothing", 0.05)
        ),
        beta_kl=float(args.beta_kl if args.beta_kl is not None else ct.get("beta_kl", 0.25)),
        kl_temperature=float(
            args.kl_temperature if args.kl_temperature is not None else ct.get("kl_temperature", 2.0)
        ),
        cluster_weight_power=float(
            args.cluster_weight_power
            if args.cluster_weight_power is not None
            else ct.get("cluster_weight_power", 0.5)
        ),
        balance_option_slots=(
            False if args.no_slot_balance else bool(ct.get("balance_option_slots", True))
        ),
        deduplicate_clean_realizations=(
            False if args.no_dedup_clean else bool(ct.get("deduplicate_clean_realizations", True))
        ),
        grad_checkpointing=bool(args.grad_checkpointing or ct.get("grad_checkpointing", False)),
        c1_rank_bonus=float(
            args.c1_rank_bonus if args.c1_rank_bonus is not None else ct.get("c1_rank_bonus", 0.15)
        ),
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
