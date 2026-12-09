"""Train or evaluate the DeBERTa-RAG model without creating Kaggle submissions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcq_rag.config.settings import load_config
from mcq_rag.embeddings.embedder import build_embedder
from mcq_rag.ingestion.dataset import load_canonical_questions, load_mcq_csv
from mcq_rag.reranking.reranker import CrossEncoderReranker
from mcq_rag.retrieval.index_store import IndexStore
from mcq_rag.training.dl_rag import (
    RAGContextCache,
    evaluate_cached_split,
    train_deberta_rag,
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
        "--model-dir",
        type=Path,
        default=Path("artifacts/models/deberta_v3_rag"),
        help="Directory for best_model.pt and evaluation_report.json",
    )
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v3.jsonl"),
    )
    parser.add_argument("--backbone", type=str, default="cross-encoder/nli-deberta-v3-small")
    parser.add_argument("--epochs", type=_positive_int, default=3)
    parser.add_argument("--keep-last-n-layers", type=_nonnegative_int, default=2)
    parser.add_argument("--top-k-chunks", type=_positive_int, default=2)
    parser.add_argument("--max-length", type=_positive_int, default=384)
    parser.add_argument("--max-window-words", type=_positive_int, default=220)
    parser.add_argument(
        "--contrastive-focus",
        action="store_true",
        help="Enable contrastive diff-highlighted focus in option hypotheses",
    )
    parser.add_argument("--margin-loss-weight", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument(
        "--seed",
        type=_nonnegative_int,
        default=None,
        help="Defaults to the seed in --config",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the checkpoint already in --model-dir",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_path = args.model_dir / "best_model.pt"
    if args.eval_only and not checkpoint_path.is_file():
        raise FileNotFoundError(f"--eval-only requires an existing checkpoint: {checkpoint_path}")

    cfg, _ = load_config(args.config)
    seed = cfg.project.seed if args.seed is None else args.seed
    set_global_seed(seed)

    # Fast clean_prompt top-15 context caching across all splits (~10 min once, zero labels stored)
    cache_cfg = cfg.model_copy(
        update={
            "retrieval": cfg.retrieval.model_copy(update={"fusion_top_k": 15}),
            "reranking": cfg.reranking.model_copy(update={"rerank_query_mode": "clean_prompt"}),
        }
    )

    processed_dir = cfg.data.processed_dir
    train_grouped = load_mcq_csv(processed_dir / "train_grouped.csv")
    val_grouped = load_mcq_csv(processed_dir / "val_grouped.csv")
    test_dev_grouped = load_mcq_csv(processed_dir / "test_dev_grouped.csv")
    canonical = load_canonical_questions(processed_dir / "canonical_questions.jsonl")
    val_canonical = [q for q, _, split in canonical if split == "val"]
    test_dev_canonical = [q for q, _, split in canonical if split == "test_dev"]

    ctx_cache = RAGContextCache(args.context_cache)
    all_needed = train_grouped + val_grouped + test_dev_grouped + val_canonical + test_dev_canonical
    if any(ctx_cache.get(q) is None for q in all_needed):
        embedder = build_embedder(cache_cfg.embedding)
        bundle = IndexStore.load(embedder, cache_cfg)
        reranker = CrossEncoderReranker(cache_cfg.reranking.model_name)
        ctx_cache.populate(all_needed, bundle.hybrid, reranker, cache_cfg)

    if args.eval_only:
        summary = {"checkpoint": str(checkpoint_path), "reused": True}
    else:
        summary = train_deberta_rag(
            train_questions=train_grouped,
            val_canonical=val_canonical,
            context_cache=ctx_cache,
            output_dir=args.model_dir,
            backbone_name=args.backbone,
            epochs=args.epochs,
            keep_last_n_layers=args.keep_last_n_layers,
            grad_accum_steps=8,
            top_k_chunks=args.top_k_chunks,
            max_length=args.max_length,
            max_window_words=args.max_window_words,
            use_contrastive_focus=args.contrastive_focus,
            margin_loss_weight=args.margin_loss_weight,
            label_smoothing=args.label_smoothing,
            seed=seed,
        )

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from mcq_rag.training.dl_rag import DeBERTaRAGMultipleChoiceNet, DeBERTaRAGScorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ckpt["backbone_name"])
    backbone = AutoModelForSequenceClassification.from_pretrained(ckpt["backbone_name"])
    net = DeBERTaRAGMultipleChoiceNet(backbone).to(device=device, dtype=torch.float32)
    net.load_state_dict(ckpt["state_dict"])
    scorer = DeBERTaRAGScorer(
        net.float(),
        tok,
        top_k_chunks=ckpt["top_k_chunks"],
        max_length=ckpt["max_length"],
        max_window_words=ckpt.get("max_window_words", args.max_window_words),
        use_contrastive_focus=ckpt.get("use_contrastive_focus", False),
    )

    eval_report = {
        "run": {
            "config": str(args.config),
            "model_dir": str(args.model_dir),
            "context_cache": str(args.context_cache),
            "seed": seed,
            "epochs": args.epochs,
            "precision": "float32",
            "device": str(device),
            "eval_only": args.eval_only,
        },
        "training": summary,
        "val_canonical": evaluate_cached_split(scorer, val_canonical, ctx_cache)[0],
        "val_grouped": evaluate_cached_split(scorer, val_grouped, ctx_cache)[0],
        "test_dev_canonical": evaluate_cached_split(scorer, test_dev_canonical, ctx_cache)[0],
        "test_dev_grouped": evaluate_cached_split(scorer, test_dev_grouped, ctx_cache)[0],
    }

    args.model_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.model_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    main()
