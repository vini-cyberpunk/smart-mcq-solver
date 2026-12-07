"""Run leakage-free grouped out-of-fold evaluation for closed-book baselines."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from mcq_rag.evaluation.baselines import (
    evaluate_bilstm_cv,
    evaluate_majority_cv,
    evaluate_tfidf_cosine_cv,
    evaluate_tfidf_logreg_cv,
)
from mcq_rag.ingestion.dataset import assign_canonical_clusters, load_mcq_csv
from mcq_rag.utils.logging import configure_logging
from mcq_rag.utils.seeding import set_global_seed

NORMALIZATION_RULE = (
    "For exact prompt normalization: repeatedly strip known synthetic wrapper prefixes/suffixes, "
    "collapse whitespace, and lowercase. Canonical grouping additionally compares sets of "
    "alphanumeric tokens from the cleaned prompt and all five options, merging pairs at "
    "Jaccard >= 0.70 with transitive union-find."
)


def run_evaluation(
    train_path: Path,
    *,
    n_splits: int = 5,
    seed: int = 42,
    include_bilstm: bool = False,
    bilstm_epochs: int = 8,
) -> dict[str, Any]:
    """Evaluate baselines using the same canonical grouped fold assignment."""
    raw_questions = load_mcq_csv(train_path)
    questions, audit = assign_canonical_clusters(raw_questions)
    set_global_seed(seed)
    start = time.perf_counter()
    results = {
        "majority_prior": evaluate_majority_cv(questions, n_splits=n_splits, seed=seed),
        "tfidf_prompt_option_cosine": evaluate_tfidf_cosine_cv(
            questions, n_splits=n_splits, seed=seed
        ),
        "tfidf_logistic_regression": evaluate_tfidf_logreg_cv(
            questions, n_splits=n_splits, seed=seed, grouped=True
        ),
    }
    if include_bilstm:
        results["bilstm_from_scratch"] = evaluate_bilstm_cv(
            questions,
            n_splits=n_splits,
            seed=seed,
            grouped=True,
            epochs=bilstm_epochs,
        )
    return {
        "evaluation": "grouped_out_of_fold",
        "normalization": NORMALIZATION_RULE,
        "grouping": {
            "algorithm": "transitive union-find over prompt+options token Jaccard",
            "jaccard_threshold": 0.70,
            "splitter": "StratifiedGroupKFold",
            "n_splits": n_splits,
            "shuffle": True,
            "seed": seed,
            "unit": "all augmented rows retained; canonical_id groups never cross folds",
        },
        "dataset_audit": audit,
        "metrics": ["map3", "top1_accuracy", "recall@3", "mrr"],
        "retrieval_diagnostics": {
            "status": "not_applicable",
            "reason": "These closed-book baselines do not retrieve documents. Evaluate RAG with `mcq-rag evaluate`.",
        },
        "models": results,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/experiments/grouped_oof.json"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-bilstm", action="store_true")
    parser.add_argument("--bilstm-epochs", type=int, default=8)
    args = parser.parse_args()

    configure_logging()
    report = run_evaluation(
        args.train,
        n_splits=args.folds,
        seed=args.seed,
        include_bilstm=args.include_bilstm,
        bilstm_epochs=args.bilstm_epochs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
