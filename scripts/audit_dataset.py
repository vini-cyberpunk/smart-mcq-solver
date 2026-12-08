"""Audit raw competition CSVs, detect near-duplicate clusters, and write grouped splits."""

from __future__ import annotations

import json

from mcq_rag.config.settings import load_config
from mcq_rag.ingestion.dataset import load_mcq_csv, write_processed_splits
from mcq_rag.utils.logging import configure_logging
from mcq_rag.utils.seeding import set_global_seed


def main() -> None:
    cfg, _ = load_config()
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
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
