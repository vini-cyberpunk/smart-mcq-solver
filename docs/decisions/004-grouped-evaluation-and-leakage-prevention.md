# ADR-004: Canonical Clustering and Grouped Evaluation to Prevent Split Leakage

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

Auditing `data/raw/train.csv` (2,000 rows) revealed that the dataset is synthetically expanded from **200 canonical multiple-choice questions** via 6 prompt prefixes, 4 prompt suffixes, and minor synonym substitutions. Cluster sizes range from 3 to 21 rows, with 0 label disagreements within any cluster and a maximum inter-cluster Jaccard similarity of `0.3000`. All 500 rows in `data/raw/test.csv` map to those 200 canonical clusters (`min best Jaccard = 0.8269` per `data/processed/audit_summary.json`), and `test.csv` contains no ground-truth labels.

Previous notebooks applied `drop_duplicates(subset="prompt")` before wrapper normalization and then used random `train_test_split`, leaking variants of every canonical question across train and validation and inflating TF-IDF + LR and BiLSTM validation scores to `1.0`.

## Decision

1. **Deterministic canonicalization & clustering:** Strip all 6 known prompt prefixes and 4 suffixes recursively, normalize whitespace/punctuation, and cluster rows via token Jaccard similarity ($\ge 0.70$) on stripped prompt + options to assign a stable `canonical_id` (`C000`–`C199`).
2. **Grouped Splits Only:** All validation splits (`GroupKFold` / deterministic grouped train-val split with fixed seed `42`) group strictly by `canonical_id` so zero variants of a canonical question ever appear in both train and validation.
3. **Dual Evaluation Benchmarks:**
   - **Canonical Unique Split (200 unique representatives, or grouped fold splits):** Measures semantic generalization without duplicate inflation or redundant API cost.
   - **Full Augmented Split (grouped across all 2,000 rows):** Measures prediction consistency/robustness under synthetic prefix/suffix/synonym perturbations.
4. **Verified Retrieval Qrels (`data/eval/`):** Construct an explicit, manually/passage-verified retrieval ground-truth relevance dataset over canonical validation questions so `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, and `HitRate@K` measure true passage containment rather than synthetic proxies.
5. **Never use `data/raw/test.csv` labels (none exist) or tune retrieval hyperparameters on test rows.**

## Consequences

- Exposes true baseline generalization (replacing illusory `1.0` leakage metrics with honest grouped CV scores).
- Establishes trustworthy validation for every retrieval, chunking, and prompting change.
