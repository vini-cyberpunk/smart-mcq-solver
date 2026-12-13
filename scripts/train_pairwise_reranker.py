"""Train and evaluate the Stage-2 Pairwise Comparative Cross-Encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from mcq_rag.config.settings import load_config
from mcq_rag.ingestion.dataset import load_canonical_questions, load_mcq_csv
from mcq_rag.training.dl_rag import RAGContextCache
from mcq_rag.training.pairwise_reranker import (
    PairwiseComparativeNet,
    PairwiseScorer,
    evaluate_stage2_reranking,
    load_stage1_scorer,
    predict_stage1_split,
    train_pairwise_reranker,
)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--stage1-model-dir",
        type=Path,
        default=Path("artifacts/models/deberta_v3_base_rag"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/models/deberta_v3_base_pairwise"),
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v3.jsonl"),
    )
    parser.add_argument("--backbone", type=str, default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--epochs", type=_positive_int, default=4)
    parser.add_argument("--keep-last-n-layers", type=_nonnegative_int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=_positive_int, default=4)
    parser.add_argument("--grad-accum-steps", type=_positive_int, default=4)
    parser.add_argument("--top-k-chunks", type=_positive_int, default=3)
    parser.add_argument("--max-window-words", type=_positive_int, default=220)
    parser.add_argument("--max-length", type=_positive_int, default=512)
    parser.add_argument("--seed", type=_nonnegative_int, default=42)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the Stage-2 checkpoint already in --output-dir",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_path = args.output_dir / "best_model.pt"
    if args.eval_only and not checkpoint_path.is_file():
        raise FileNotFoundError(f"--eval-only requires an existing checkpoint: {checkpoint_path}")

    set_global_seed(args.seed)
    cfg, _ = load_config(args.config)
    processed_dir = cfg.data.processed_dir

    train_grouped = load_mcq_csv(processed_dir / "train_grouped.csv")
    val_grouped = load_mcq_csv(processed_dir / "val_grouped.csv")
    test_dev_grouped = load_mcq_csv(processed_dir / "test_dev_grouped.csv")
    canonical = load_canonical_questions(processed_dir / "canonical_questions.jsonl")
    val_canonical = [q for q, _, split in canonical if split == "val"]
    test_dev_canonical = [q for q, _, split in canonical if split == "test_dev"]

    ctx_cache = RAGContextCache(args.context_cache)
    print(f"Loaded RAGContextCache ({len(ctx_cache)} entries) from {args.context_cache}", flush=True)

    if args.eval_only:
        training_summary: dict[str, object] = {"checkpoint": str(checkpoint_path), "reused": True}
    else:
        training_summary = train_pairwise_reranker(
            train_questions=train_grouped,
            val_canonical=val_canonical,
            val_grouped=val_grouped,
            context_cache=ctx_cache,
            stage1_model_dir=args.stage1_model_dir,
            output_dir=args.output_dir,
            backbone_name=args.backbone,
            epochs=args.epochs,
            keep_last_n_layers=args.keep_last_n_layers,
            lr=args.lr,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            top_k_chunks=args.top_k_chunks,
            max_window_words=args.max_window_words,
            max_length=args.max_length,
            seed=args.seed,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_net, stage1_tok, stage1_ckpt = load_stage1_scorer(args.stage1_model_dir, device)
    splits = {
        "val_canonical": val_canonical,
        "val_grouped": val_grouped,
        "test_dev_canonical": test_dev_canonical,
        "test_dev_grouped": test_dev_grouped,
    }
    stage1_by_split = {
        name: predict_stage1_split(qs, ctx_cache, stage1_net, stage1_tok, stage1_ckpt, device)
        for name, qs in splits.items()
    }
    del stage1_net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ckpt["backbone_name"])
    model = PairwiseComparativeNet(ckpt["backbone_name"]).to(device=device, dtype=torch.float32)
    model.load_state_dict(ckpt["state_dict"])
    scorer = PairwiseScorer(
        model,
        tok,
        ctx_cache,
        top_k_chunks=int(ckpt.get("top_k_chunks", args.top_k_chunks)),
        max_window_words=int(ckpt.get("max_window_words", args.max_window_words)),
        max_length=int(ckpt.get("max_length", args.max_length)),
    )

    eval_results = evaluate_stage2_reranking(scorer, splits, stage1_by_split)
    report = {
        "run": {
            "stage1_model_dir": str(args.stage1_model_dir),
            "output_dir": str(args.output_dir),
            "context_cache": str(args.context_cache),
            "backbone": str(ckpt["backbone_name"]),
            "seed": args.seed,
            "epochs": args.epochs,
            "keep_last_n_layers": args.keep_last_n_layers,
            "device": str(device),
            "eval_only": args.eval_only,
        },
        "training": training_summary,
        "evaluation": eval_results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "pairwise_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved pairwise report to {report_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
