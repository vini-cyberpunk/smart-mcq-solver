"""Resumable 5-fold StratifiedGroupKFold training, OOF evaluation, and blending CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.ingestion.dataset import load_mcq_csv
from mcq_rag.reranking.reranker import CrossEncoderReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.submission import load_expected_submission_ids
from mcq_rag.training.cv_pipeline import blend_cv_runs, run_5fold_cv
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
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for fold checkpoints, OOF/test logits, submission.csv, and cv_report.json",
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v3.jsonl"),
    )
    parser.add_argument("--backbone", type=str, default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--n-splits", type=_positive_int, default=5)
    parser.add_argument("--folds", type=_parse_folds, default="0,1,2,3,4")
    parser.add_argument("--epochs", type=_positive_int, default=2)
    parser.add_argument("--keep-last-n-layers", type=_nonnegative_int, default=4)
    parser.add_argument("--top-k-chunks", type=_positive_int, default=3)
    parser.add_argument("--max-length", type=_positive_int, default=384)
    parser.add_argument("--max-window-words", type=_positive_int, default=220)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=_nonnegative_int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip folds whose oof_logits.npz and test_logits.npz already exist",
    )
    parser.add_argument(
        "--blend-dirs",
        type=str,
        default=None,
        help="Optional comma-separated list of completed CV output dirs to blend without training",
    )
    parser.add_argument(
        "--blend-weights",
        type=str,
        default=None,
        help="Optional comma-separated weights matching --blend-dirs (defaults to equal weights)",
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

    if args.blend_dirs:
        run_dirs = [Path(p.strip()) for p in args.blend_dirs.split(",") if p.strip()]
        weights = (
            [float(w.strip()) for w in args.blend_weights.split(",") if w.strip()]
            if args.blend_weights
            else None
        )
        train_df = pd.read_csv(cfg.data.raw_train_path)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        blend_report = blend_cv_runs(
            run_dirs=run_dirs,
            weights=weights,
            train_df=train_df,
            output_csv=args.output_dir / "submission.csv",
            expected_test_ids=expected_test_ids,
        )
        report_path = args.output_dir / "blend_report.json"
        report_path.write_text(json.dumps(blend_report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(blend_report, indent=2), flush=True)
        return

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

    report = run_5fold_cv(
        train_questions=train_questions,
        test_questions=test_questions,
        context_cache=ctx_cache,
        output_dir=args.output_dir,
        backbone_name=args.backbone,
        n_splits=args.n_splits,
        folds=args.folds,
        epochs=args.epochs,
        keep_last_n_layers=args.keep_last_n_layers,
        top_k_chunks=args.top_k_chunks,
        max_length=args.max_length,
        max_window_words=args.max_window_words,
        lr=args.lr,
        seed=args.seed,
        resume=args.resume,
        expected_test_ids=expected_test_ids,
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
