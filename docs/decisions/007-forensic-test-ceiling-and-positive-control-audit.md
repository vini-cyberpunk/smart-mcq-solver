# ADR-007: Forensic Test Ceiling and Positive-Control Oracle Audit

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

In Notebook 01 (`notebooks/exploration/01_data_forensics_and_eda.ipynb`), pre-modeling forensics showed that every row in `data/raw/test.csv` (`N=500`) maps back to the `200` canonical clusters present in `data/raw/train.csv` (`0` unseen topics, minimum test-to-canonical Jaccard `0.93`):
- `455/500` (`91.0%`) match `(core_q, A..E)` verbatim after stripping synthetic prompt prefixes and suffixes.
- `3/500` (`0.6%`) introduce neutral prompt-synonym substitutions (`structures` vs `frameworks`) with identical option strings `A..E` and orderings.
- `42/500` (`8.4%`) replace neutral scaffold nouns inside options (`framework` / `mechanism` / `structure` / `system`) with `0` negation polarity flips.

Despite clean canonical OOF improvements from `0.9200` (`CoMatch Base`) to `0.9867` (`v34a` 4-family champion), external Kaggle evaluation scores compressed inside `0.73433`–`0.75399` overall MAP@3. Selecting final artifacts purely on Private LB (`N=99`) risked fitting split variance unless we quantified hidden label noise empirically.

## Decision

1. **Run a positive-control oracle audit (`diag_train_oracle_control`):** Evaluate a control submission transferring exact canonical ground-truth answers from `train.csv` onto the `500` test rows (`artifacts/experiments/kaggle_lb_ledger.json`). It scored **`0.74747` Private (`N=99`) / `0.74937` Public (`N=401`) = `0.74899` weighted overall** (`374.50 / 500` MAP@3 points, leaving `125.50` points lost).
2. **Establish both empirical test-key divergence bounds:**
   - **Exact-match subset strict lower bound:** On the `458` rows sharing identical option sets and ordering with `train.csv` (`455` exact `(core_q, A..E)` + `3` prompt-synonym), even if every single one of the `42` option-synonym rows scored `0.0` (`42.00` points lost), at least `125.50 - 42.00 = 83.50` exact-match rows must disagree with `train.csv` answers — proving **`>= 16.70%` of the entire `500`-row test set (`>= 18.23%` of the `458` exact rows)** diverges from training ground truth.
   - **Full-test divergence and symmetric-noise Bayes ceiling:** Across all `500` matched rows, strict minimum divergence is `1 - 0.74899 = 25.10%` (`~31.71%` under symmetric 4-way random label flips solved from `1 - (19/24) * eta = 0.74899`). Under `eta = 0.30` uniform 4-way noise, the analytical Bayes MAP@3 ceiling is `(1 - 0.30) + 0.30 * (1/4 * (1/2 + 1/3)) = 0.7625`, while `N=99` Private split sampling noise gives binomial standard error `0.0436`.
3. **Lock model selection strictly to clean nested OOF generalization:**
   - Retain `v34a` (`0.9867` OOF MAP@3, `0.0905` NLL, `100.0%` Top-3 Recall; Kaggle `0.74747` Priv / `0.74231` Pub) as the primary full-GPU model.
   - Retain `v34c` (`0.9733` OOF MAP@3, `0.1583` NLL, `99.0%` Top-3 Recall; Kaggle `0.75589` Priv / `0.73857` Pub) as the free CPU deployment model.
   - Preserve `v27_pure_local_lb_champ` (`0.76094` Priv / `0.75228` Pub / `0.75399` weighted) solely as an external noisy-LB reference without overriding OOF-validated calibration.

## Consequences

- Explains mathematically why clean OOF gains above `0.95` saturate near `0.74`–`0.75` on Kaggle without indicating pipeline bugs or train-test distribution failure.
- Prevents leaderboard overfitting to the small `N=99` Private slice when selecting deployment models.
- Grounds repository claims around true scientific accuracy (`0.9867` nested OOF MAP@3, `100.0%` Top-3 Recall) alongside external noisy-key diagnostics.
