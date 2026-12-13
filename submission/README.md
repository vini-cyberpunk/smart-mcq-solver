# Competition Submissions (`submission/`)

Validated Kaggle-format CSV submissions (`ID,Prediction`, `500` rows aligned to [`../data/raw/sample_submission.csv`](../data/raw/sample_submission.csv) IDs `1..500`). All Kaggle evaluation metrics below match [`../artifacts/experiments/kaggle_lb_ledger.json`](../artifacts/experiments/kaggle_lb_ledger.json), and nested out-of-fold audit results are documented in [`../docs/TECHNICAL_REPORT.md`](../docs/TECHNICAL_REPORT.md).

## Stage 2 Flagship & Reference Ensembles

| Submission File | Pipeline & Weighting | Nested OOF MAP@3 | Kaggle Private (`N=99`) | Kaggle Public (`N=401`) | Weighted Overall | Role / Purpose |
|---|---|---:|---:|---:|---:|---|
| [`v34a_4family_true_answer.csv`](v34a_4family_true_answer.csv) | `CoMatch-DeBERTa-Large` (`0.201`) + `Qwen3-14B` (`0.464`) + `Phi-4-14B` (`0.168`) + `Gemma-4-E4B` (`0.167`) | **`0.9867`** | `0.74747` | `0.74231` | `0.74333` | **Primary Full-GPU Champion** (`0.0905` NLL, `100.0%` Top-3 Recall across all `200` canonical clusters) |
| [`v34b_3family_large_qwen3_phi4.csv`](v34b_3family_large_qwen3_phi4.csv) | `CoMatch-DeBERTa-Large` (`0.251`) + `Qwen3-14B` (`0.552`) + `Phi-4-14B` (`0.197`) | `0.9850` | `0.75252` | `0.74438` | `0.74599` | **3-Family Core Ensemble** (`0.0944` NLL, `99.5%` Top-3 Recall) |
| [`v34c_cpu_deploy_large_gemma4.csv`](v34c_cpu_deploy_large_gemma4.csv) | `CoMatch-DeBERTa-Large` (`0.349`) + `Gemma-4-E4B` (`0.651`) | `0.9733` | **`0.75589`** | `0.73857` | `0.74200` | **Lightweight Free-CPU Deployment Pair** (`0.1583` NLL, `99.0%` Top-3 Recall; fits `<= 16 GB` host budget) |
| [`v27_znorm_45base_40q7b_15q14b.csv`](v27_znorm_45base_40q7b_15q14b.csv) | Z-normalized linear blend: `0.45 CoMatch-Base` + `0.40 Qwen2.5-7B` + `0.15 Qwen2.5-14B` | `—` | **`0.76094`** | **`0.75228`** | **`0.75399`** | **Noisy-LB Historical Reference** (`+0.00500` above `diag_train_oracle_control` `0.74899`) |

## Historical Pipeline Iterations (`v1`–`v11`)

Earlier API-based (`v1`–`v9`), `DeBERTa-v3-small` (`v10`), and hybrid DL+LLM (`v11`) CSV artifacts preserved for lineage verification:

- [`v1_gemini_flash_lite_hybrid_rag.csv`](v1_gemini_flash_lite_hybrid_rag.csv): `0.69360` Priv / `0.74023` Pub (`0.73100`) — `wikipedia_hybrid_v1` + `gemini-3.5-flash-lite`
- [`v2_parent_child_gemini_rag.csv`](v2_parent_child_gemini_rag.csv): `0.73737` Priv / `0.74605` Pub (`0.74433`) — `wikipedia_parent_child_v2`
- [`v3_rag_ensemble_v1_v2.csv`](v3_rag_ensemble_v1_v2.csv): `0.73737` Priv / `0.74646` Pub (`0.74466`) — weighted RRF (`v2:2, v1:1`)
- [`v4_parent_child_v3_gemini_rag.csv`](v4_parent_child_v3_gemini_rag.csv): `0.72053` Priv / `0.75519` Pub (`0.74833`) — `wikipedia_parent_child_v3` (`0` failover)
- [`v5_flash3_escalated_rag.csv`](v5_flash3_escalated_rag.csv): `0.73400` Priv / `0.75561` Pub (`0.75133`) — `v4` + `gemini-3-flash-preview` disagreement escalation
- [`v6_multi_model_rag_ensemble.csv`](v6_multi_model_rag_ensemble.csv): `0.73400` Priv / `0.75561` Pub (`0.75133`) — weighted RRF (`v5:2, v1:1`)
- [`v7_cluster_consensus_rag.csv`](v7_cluster_consensus_rag.csv): `0.73400` Priv / `0.75228` Pub (`0.74867`) — `v5` + pre-fix cluster consensus
- [`v8_cross_arch_consensus_ensemble.csv`](v8_cross_arch_consensus_ensemble.csv): `0.73232` Priv / `0.75270` Pub (`0.74867`) — multi-arch RRF (`v5, v2, v4, v1`)
- [`v9_fixed_cluster_consensus_rag.csv`](v9_fixed_cluster_consensus_rag.csv): `0.73400` Priv / `0.75311` Pub (`0.74933`) — `v5` + polarity-aware Top-1 consensus
- [`v10_dl_deberta_rag.csv`](v10_dl_deberta_rag.csv): Pre-v4 `DeBERTaRAGMultipleChoiceNet` (`nli-deberta-v3-small`) standalone CSV
- [`v11_dl_llm_rag_ensemble.csv`](v11_dl_llm_rag_ensemble.csv): Pre-v4 `v10` + `v5/v2/v4` ensemble CSV
