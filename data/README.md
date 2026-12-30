# Data Provenance, Licensing, and Split Policy

## 1. Raw Competition Data (`data/raw/`)

The files in `data/raw/` come from the academic Kaggle course competition **Smart MCQ Solver Challenge** (`smart-mcq-solver-challenge`, Term 2 2026):

- `train.csv` — 2,000 rows (`id`, `prompt`, `A`, `B`, `C`, `D`, `E`, `answer`)
- `test.csv` — 500 rows (`id`, `prompt`, `A`, `B`, `C`, `D`, `E`; labels withheld by Kaggle)
- `sample_submission.csv` — 500 rows (`ID`, `Prediction` formatted as three space-separated letters)

All files under `data/raw/` are preserved **unmodified**.

## 2. Empirical Dataset Structure & Leakage Finding

Independent auditing of `data/raw/` (reproducible via `mcq-rag audit-data` / `scripts/audit_dataset.py`) established:

- `train.csv` contains 1,758 distinct raw `prompt` strings, 415 distinct strings under the legacy `clean_prompt()` function, and **exactly 200 canonical underlying questions** (cluster sizes 3–21, median 10).
- Variations across rows within each canonical cluster consist of:
  1. Six prefix wrappers (`Pick the best possible answer:`, `Select the most accurate option:`, `Identify the correct statement:`, `Determine the correct option:`, `Choose the correct answer:`, `Which of the following is correct?`).
  2. Four suffix wrappers (`among the listed options.`, `based on the given context.`, `carefully.`, `from the following choices.`).
  3. Minor synonym substitutions across prompts and options (e.g., `essential/important/significant`, `difference/variation/distinction/contrast`, `mechanism/structure/framework`).
- Within every canonical cluster in `train.csv`, there are **0 answer label disagreements**, and the maximum inter-cluster Jaccard similarity between any two canonical questions is `0.3000`.
- All 500 rows of `test.csv` map to these 200 canonical clusters (minimum best Jaccard `0.8269` per `data/processed/audit_summary.json`). No test labels exist in this repository, and `test.csv` is **never** used for model selection or validation tuning.

## 3. Processed & Evaluation Artifacts

- `data/processed/canonical_questions.jsonl` — Deduplicated 200 canonical questions with `canonical_id` (`C000`–`C199`), cluster membership, and fixed 5-fold `GroupKFold` + grouped train/val/dev split assignments (`seed=42`).
- `data/processed/train_grouped.csv`, `val_grouped.csv`, `test_dev_grouped.csv` — Zero-leakage grouped splits where all augmented variants of a canonical question stay inside a single split.
- `data/eval/retrieval_qrels.jsonl` — Verified retrieval relevance ground-truth annotations (`doc_id` / `title` / supporting passage evidence) over canonical questions for measuring `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, and `HitRate@K`.

## 4. Licensing Separation

- **Source Code (`src/`, `scripts/`, `tests/`):** Licensed under **GNU General Public License v3.0** (see root [`LICENSE`](../LICENSE)).
- **Raw Dataset (`data/raw/`):** Subject to the original Kaggle competition data terms and underlying educational benchmark provenance (STEM Wikipedia MCQ corpus). Code license terms do not override upstream dataset redistribution terms.
- **Knowledge Base Text (`data/knowledge_base/`):** Retrieved dynamically from English Wikipedia via the MediaWiki/Wikipedia API, whose article text is governed by CC BY-SA 4.0 / GFDL. Built indices are excluded from git tracking (`.gitignore`).
