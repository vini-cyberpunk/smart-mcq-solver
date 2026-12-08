# Experiment Comparison Report

Generated: 2026-12-02T16:39:04.033960+00:00

| Experiment ID | Split | Retrieval | Reranker | Generator | MAP@3 | Top-1 | Top-3 | Invalid % | Mean ms | Time (s) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `closed_book_ce` | `val` | `closed_book` | `none` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.4530 | 0.3077 | 0.6410 | 0.0% | 67.5 | 2.63 |
| `bm25_multichunk_ce` | `val` | `bm25+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6624 | 0.5385 | 0.8205 | 0.0% | 2075.2 | 80.93 |
| `dense_1chunk_prompt_ce` | `val` | `dense+prompt_only(top1)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6197 | 0.4615 | 0.8205 | 0.0% | 1136.8 | 44.34 |
| `dense_multichunk_ce` | `val` | `dense+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6838 | 0.5385 | 0.8718 | 0.0% | 2011.7 | 78.46 |
| `hybrid_norerank_multichunk_ce` | `val` | `hybrid+option_contrast(top4)` | `none` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6496 | 0.5128 | 0.8205 | 0.0% | 1264.5 | 49.32 |
| `hybrid_rerank_singlepass_ce` | `val` | `hybrid+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6709 | 0.5385 | 0.8462 | 0.0% | 3102.5 | 121.00 |
| `hybrid_rerank_agentic_ce` | `val` | `hybrid+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6709 | 0.5385 | 0.8462 | 0.0% | 4546.1 | 177.34 |
| `hybrid_rerank_singlepass_test_dev` | `test_dev` | `hybrid+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6458 | 0.5250 | 0.8250 | 0.0% | 5077.8 | 203.11 |
| `hybrid_rerank_agentic_test_dev` | `test_dev` | `hybrid+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6458 | 0.5250 | 0.8250 | 0.0% | 5083.8 | 203.40 |
| `baseline_majority_val` | `val` | `none` | `none` | `majority_prior` | 0.4316 | 0.2564 | 0.6667 | 0.0% | 0.0 | 0.01 |
| `baseline_tfidf_cosine_val` | `val` | `none` | `none` | `tfidf_cosine` | 0.2650 | 0.1282 | 0.4872 | 0.0% | 0.5 | 0.01 |
| `baseline_tfidf_lr_grouped_cv` | `cv5_grouped_2000` | `none` | `none` | `tfidf_logreg` | 0.3855 | 0.2235 | 0.6110 | 0.0% | 0.1 | 5.16 |
| `hybrid_agentic_thresh2_val` | `val` | `hybrid+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6838 | 0.5641 | 0.8462 | 0.0% | 1871.8 | 73.01 |
| `perturbation_robustness_val_pairs` | `val_perturbed_pairs` | `hybrid+option_contrast(top4)` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.6453 | 0.5128 | 0.8205 | 0.0% | 1820.7 | 142.91 |
| `gemini_35_lite_closed_book_val` | `val` | `closed_book` | `none` | `gemini-3.5-flash-lite` | 0.8974 | 0.8718 | 0.9231 | 0.0% | 3495.8 | 136.36 |
| `gemini_35_lite_hybrid_agentic_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.5-flash-lite` | 0.9573 | 0.9231 | 1.0000 | 0.0% | 4239.0 | 186.76 |
| `gemini_35_lite_hybrid_agentic_test_dev` | `test_dev` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.5-flash-lite` | 1.0000 | 1.0000 | 1.0000 | 0.0% | 3963.3 | 187.51 |
| `gemini_31_lite_closed_book_test_dev` | `test_dev` | `closed_book` | `none` | `gemini-3.1-flash-lite` | 0.9333 | 0.8750 | 1.0000 | 0.0% | 11012.0 | 440.52 |
| `gemini_31_lite_hybrid_agentic_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.1-flash-lite` | 0.9573 | 0.9231 | 1.0000 | 0.0% | 22060.6 | 881.71 |
| `v2_parent_child_gemini35_lite_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.5-flash-lite` | 0.9573 | 0.9231 | 1.0000 | 0.0% | 5309.1 | 230.40 |
| `v3_parent_child_gemini3_flash_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3-flash-preview` | 0.9573 | 0.9231 | 1.0000 | 0.0% | 10531.1 | 435.60 |
| `v3_parent_child_gemini3_flash_test_dev` | `test_dev` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3-flash-preview` | 0.9625 | 0.9250 | 1.0000 | 0.0% | 15499.5 | 643.21 |
| `v4_parent_child_v3_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.5-flash-lite` | 0.9744 | 0.9487 | 1.0000 | 0.0% | 4139.4 | 181.89 |
| `v4_parent_child_v3_test_dev` | `test_dev` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.5-flash-lite` | 0.9875 | 0.9750 | 1.0000 | 0.0% | 4231.8 | 196.91 |
| `v7_dual_verified_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.5-flash-lite` | 0.9615 | 0.9231 | 1.0000 | 0.0% | 7019.2 | 298.23 |
| `v7_order_invariant_val` | `val` | `hybrid+option_contrast` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `gemini-3.1-flash-lite` | 0.9573 | 0.9231 | 1.0000 | 0.0% | 18622.0 | 755.74 |
