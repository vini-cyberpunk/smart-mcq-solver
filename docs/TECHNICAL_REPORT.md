# Technical Report: Pure-Local Hybrid Wikipedia RAG and Multi-Family Ensemble for Scientific Multiple-Choice QA

This report documents the end-to-end engineering, data forensics, retrieval architecture, calibration, error analysis, and leaderboard diagnostics behind `smart-mcq-solver`. All pre-modeling counts originate from [01_data_forensics_and_eda.ipynb](../notebooks/exploration/01_data_forensics_and_eda.ipynb), all out-of-fold (`OOF`) scores, calibration temperatures, nested ensemble weights, and error cases originate live from [02_error_analysis_and_evaluation_audit.ipynb](../notebooks/experiments/02_error_analysis_and_evaluation_audit.ipynb), and all external competition scores originate from [kaggle_lb_ledger.json](../artifacts/experiments/kaggle_lb_ledger.json).

---

## 1. Problem Framing & System Constraints

- **Task formulation:** Five-option (`A`–`E`) closed-set scientific multiple-choice question answering spanning physics, astronomy, mathematics, chemistry, biology, and history of science, evaluated via Mean Average Precision at 3 (`MAP@3`).
- **Engineering shift:** Early prototypes used hosted Gemini APIs, hitting free-tier quota walls (`limit: 0` on experimental models), HTTP 503 latency stalls (capturing only `236/500` rows under `v7_dual_verified.yaml`), and non-deterministic black-box drift. The final `v4` pipeline operates with **zero runtime API dependencies**, combining hybrid local Wikipedia retrieval with pure-local open-weights Transformers and quantized 4-bit instruction-tuned decoders.
- **Validation discipline:** Every design change is accepted or rejected strictly on grouped 5-fold `StratifiedGroupKFold` (`canonical_id`, seed `42`) validation and strictly nested out-of-fold calibration, never on single noisy test splits.

---

## 2. Pre-Modeling Data Forensics & Leakage Prevention

Pre-modeling analysis of `train.csv` (`2,000 x 8`), `test.csv` (`500 x 7`), and `sample_submission.csv` (`500 x 2`, `1..500` aligned 1-to-1) identified six structural constraints (`ADR-004`, [01_data_forensics_and_eda.ipynb](../notebooks/exploration/01_data_forensics_and_eda.ipynb)):

1. **ID Collision Across Splits:** Both `train.csv` and `test.csv` start `question_id` numbering at `1`, causing an exact overlap on `500` integer IDs (`1..500`). Context caches (`RAGContextCache`) and prediction indexes are namespaced by split or SHA-256 content signatures to eliminate cross-split lookups.
2. **Compact Hypothesis Length vs. Option Word-Count Bias:** Prompts span `3`–`42` words (`median 10`), and concatenated `(prompt + option)` hypotheses reach at most `138` words (`p95 75` train, `72` test), fitting inside `max_length=512` alongside retrieved passages. Correct answers show strong verbosity bias by **option word count** (`len(text.split())`): gold options average `28.66` option words against `25.68` for distractors, exceeding the distractor mean on `59.95%` of train rows. On the `1,081` rows without word-count ties (`1,654` without character-count ties), picking the option with highest option word count achieves `44.5%` (`42.62%` by characters) vs a `20.0%` uniform baseline, or `62.0%` vs `42.26%` tie-aware baseline when word-count ties are included.
3. **Unicode Character Hygiene:** Raw fields contain `0` whitespace, newline, HTML, or letter-prefix artifacts, but `U+2011` non-breaking hyphens occur across **`50` train / `5` test occurrences (`10` train / `1` test rows)** and split/corrupt subwords in SentencePiece unless normalized to ASCII `-`. Meanwhile, mathematical and Greek symbols (`U+2212`: 231, `U+00B7`: 185, `U+03BC`: 110, `U+00D7`: 104, `U+03B2`: 88, `U+2609`: 72, `U+00E9`: 68, `U+00B0`: 59, `U+00FC`: 55, `U+03C1`: 50 in train) carry physical identities and must survive lexical tokenization (`tokenize_lexical`).
4. **Synthetic Wrapper Skew & `100%` Naive CV Leakage:** Six template prefixes and four suffixes appear on `1,800/2,000` (`90.0%`) train rows vs `300/500` (`60.0%`) test rows—a `30.0 pp` surface distribution shift. Stripping wrappers collapses `2,000` training rows (`183` exact QA duplicates) into `620` clean deduplicated realizations, `588` unique 5-option sets (`0` label conflicts), `252` unique stripped stems, and **`200` canonical clusters** (`3`–`21` rows per cluster, `median 10`, `0` mixed-label clusters). Under naive row-level `StratifiedKFold(5)`, **`2,000/2,000` (`100.0%`)** validation rows belong to clusters present in training (`173`–`178` shared clusters per fold).
5. **Positional Slot Skew & Cluster Multiplicity:** Raw row labels skew strongly toward middle slots (`A=369 / 18.45%`, `B=490 / 24.50%`, `C=459 / 22.95%`, `D=358 / 17.90%`, `E=324 / 16.20%`; chi-square `50.20, p=3.27e-10`), amplified by a `7.0x` cluster size ratio. Cluster-level gold slots (`n=200`) remain statistically consistent with uniformity (`p=0.4703`). `MCQPreprocessingPipeline` applies train-only deduplication, `cluster_weight_power=0.5` (`4.0x` max/min mass ratio), and cyclic option-slot balancing (`124` rows per slot across `620` realizations, `chi2 p=1.0000`).
6. **High Inter-Cluster Lexical Separation:** Across all `19,900` pairs of canonical clusters, signature Jaccard similarity remains low (`median 0.0909`, `p95 0.1429`, `max 0.3000`, `0` pairs `> 0.30`), leaving a `0.40` separation margin below the `0.70` clustering threshold. Topics span `8` domains (`175/200` / `87.5%` physics, astrophysics, and mathematics; `18` / `9.0%` biology, chemistry, and earth science; `7` / `3.5%` philosophy, history, and general science; `0` unclassified).

![Lengths, Option Word Bias, and Character Hygiene](assets/eda_length_and_bias.png)

![Cluster Duplication Sizes and Canonical Topic Diversity](assets/eda_duplication_and_diversity.png)

---

## 3. Hybrid Wikipedia Parent-Child RAG (`v4`)

To eliminate thin contexts (`< 3` retrieved passages) and off-topic page drift observed in earlier runs, the `v4` retrieval pipeline ([kb_retrieval_v4.yaml](../configs/experiments/kb_retrieval_v4.yaml), [build_rag_cache_v4.py](../scripts/build_rag_cache_v4.py)) upgrades four stages (`ADR-001`, `ADR-002`):

1. **Entity-Preserving Search Query Extraction:** Fixed `extract_wiki_search_queries()` to retain multi-word scientific tail terms (e.g., `"spin valve"`), quoted phrases, and discriminating option entities rather than truncating to the leading 6 tokens.
2. **Title-Aware Hybrid Indexing:** Encoded child passages as `f"{title}: {text}"` using `BAAI/bge-base-en-v1.5` (`normalize: true`, asymmetric query prefix `"Represent this sentence for searching relevant passages: "`) paired with `BM25Okapi` preserving normalized Greek/math tokens, fused via Reciprocal Rank Fusion (`rrf_k=60`, `dense_top_k=50`, `bm25_top_k=50`, `fusion_top_k=30`, `query_mode="option_contrast"`).
3. **Parent-Child Expansion & Dual-Fusion Cross-Encoder Reranking:** Child chunks (`140` words, `28` overlap) expand to `360`-word parents (`use_parent_text: true`) and pass through GPU-accelerated `BAAI/bge-reranker-v2-m3` (`dual_fusion` with `dual_clean_weight=0.55`, `top_n_context=5`, `max_chunks_per_doc=3`, `min_rerank_score=-100.0`).
4. **Live `v4` Cache Audit (`rag_contexts_v4.jsonl`):**

| Split Evaluated | Questions | Cache Hits | Hit Rate | Chunks / Q (`min / p50 / mean`) | `< 3` Chunks | `== 5` Chunks | Mean Total Words / Q (`p50 / max`) |
|---|---:|---:|---:|---|---:|---:|---|
| Canonical Train (reps) | `200` | `200` | `100.0%` | `3 / 5.0 / 4.985` | `0` | `198` | `1,672.1` (`1,712 / 1,778`) |
| Raw Train (all rows) | `2,000` | `2,000` | `100.0%` | `3 / 5.0 / 4.995` | `0` | `1,994` | `1,675.2` (`1,713 / 1,778`) |
| Test (`test.csv`) | `500` | `500` | `100.0%` | `3 / 5.0 / 4.994` | `0` | `498` | `1,675.4` (`1,712 / 1,778`) |

Across `665` unique SHA-256 signatures, every train and test question receives `3`–`5` reranked parent Wikipedia passages (`mean 335.4`–`335.5` words/chunk), reducing retrieval starvation to `0`.

---

## 4. Modeling Progression, Calibration & 4-Family Ensembling

### Model Architectures
- **Supervised NLI Encoders (`CoMatchingOptionContrastNet`, [comatch_mc_net.py](../src/mcq_rag/training/comatch_mc_net.py), [train_comatch_mc_net.py](../scripts/train_comatch_mc_net.py)):** Preserves the backbone `entail - contra` score (`base_nli`), adds a learnable 4-layer scalar mix, zero-parameter premise-to-hypothesis token Cosine MaxSim co-matching (`DCMN-Lite`), and low-rank (`d=64`) permutation-equivariant option contrast with 5x multi-sample dropout, gated via zero-initialized residuals (`comatch_gate`, `contrast_gate`, `gate_lr=3e-3`), trained for 3 epochs across 5 grouped folds with KL self-distillation (`beta_kl=0.25, T=2.0`) and FP16 delta checkpoints ([comatch_base_v4.yaml](../configs/experiments/comatch_base_v4.yaml), [comatch_large_v4.yaml](../configs/experiments/comatch_large_v4.yaml)).
- **Frozen Open-Weights Decoders ([score_decoder_llm.py](../scripts/score_decoder_llm.py)):** Extracts single-token `[A..E]` next-token logits in 4-bit NF4 precision over `v4` passages with 2x Cyclic TTA slot debiasing (`shifts=(0, 2)`) and `enable_thinking=False` across `google/gemma-4-E4B-it`, `unsloth/Qwen3-14B-bnb-4bit`, `microsoft/phi-4`, `Qwen/Qwen2.5-7B-Instruct`, and `Qwen/Qwen2.5-14B-Instruct`.

### Standalone Benchmark & Calibration (`N=200` Canonical OOF, Live)

| Model | Raw NLL | `T_raw` | Cal NLL (Raw) | `T_znorm` | Cal NLL (z-norm) | Top-1 | Top-3 Recall | MAP@3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `comatch_deberta_v3_base_v4` | `0.4789` | `0.642` | `0.4421` | `0.429` | `0.4571` | `0.860` | `0.990` | `0.9200` |
| `comatch_deberta_v3_large_v4` | `0.3418` | `0.595` | `0.2929` | `0.395` | `0.3560` | `0.920` | `0.990` | `0.9525` |
| `qwen25_7b_v4` | `0.3939` | `0.417` | `0.1490` | `0.417` | `0.1490` | `0.950` | `1.000` | `0.9742` |
| `qwen25_7b_qlora_v4` | `0.1596` | `0.835` | `0.1533` | `0.429` | `0.1710` | `0.950` | `0.995` | `0.9717` |
| `qwen25_14b_v4` | `0.3543` | `0.366` | `0.0879` | `0.366` | `0.0879` | `0.965` | `1.000` | `0.9825` |
| `phi4_14b_v4` | `0.2108` | `2.756` | `0.1136` | `0.410` | `0.1132` | `0.970` | `1.000` | `0.9850` |
| `gemma4_e4b_v4` | `0.2428` | `2.170` | `0.1762` | `0.449` | `0.2027` | `0.930` | `0.995` | `0.9592` |
| `qwen3_14b_v4` | `0.3060` | `4.694` | `0.0907` | `0.396` | `0.0961` | `0.970` | `1.000` | `0.9842` |

### Fine-Tuning Ablation: Supervised NLI Encoder vs. 5-Fold Decoder QLoRA

| Variant | Cal NLL (z-norm) | `T_znorm` | Top-1 | Top-3 Recall | MAP@3 | Delta vs Zero-Shot |
|---|---:|---:|---:|---:|---:|---|
| `CoMatch Base` Zero-Shot | `0.9610` | `0.734` | `0.680` | `0.940` | `0.7958` | — |
| `CoMatch Base` 5-Fold Fine-Tuned | `0.4571` | `0.429` | `0.860` | `0.990` | `0.9200` | `+0.1242` MAP@3 (`+18.0 pp` Top-1) |
| `CoMatch Large` Zero-Shot | `0.5595` | `0.422` | `0.850` | `0.985` | `0.9133` | — |
| `CoMatch Large` 5-Fold Fine-Tuned | `0.3560` | `0.395` | `0.920` | `0.990` | `0.9525` | `+0.0392` MAP@3 (`+7.0 pp` Top-1) |
| `Qwen2.5-7B` Zero-Shot | `0.1490` | `0.417` | `0.950` | `1.000` | `0.9742` | — |
| `Qwen2.5-7B` 5-Fold QLoRA | `0.1710` | `0.429` | `0.950` | `0.995` | `0.9717` | `-0.0025` MAP@3 (`0.0 pp` Top-1, `+0.0220` NLL) |

Supervised fine-tuning transfers cleanly onto NLI cross-encoders, whereas QLoRA on `Qwen2.5-7B` slightly degrades calibration and Top-3 Recall. Therefore, `Gemma-4-E4B-it`, `Qwen3-14B`, and `Phi-4-14B` remain frozen under 2x Cyclic TTA (`ADR-006`).

### Pairwise Top-1 Agreement (`N=200`) Across the 4 Selected Families

| Model Family | `DeBERTa-lg` | `Gemma-4-E4B` | `Qwen3-14B` | `Phi-4-14B` |
|---|---:|---:|---:|---:|
| `DeBERTa-lg` | `1.000` | `0.890` | `0.895` | `0.900` |
| `Gemma-4-E4B` | `0.890` | `1.000` | `0.935` | `0.945` |
| `Qwen3-14B` | `0.895` | `0.935` | `1.000` | `0.990` |
| `Phi-4-14B` | `0.900` | `0.945` | `0.990` | `1.000` |

### Strictly Nested 5-Fold Calibration & Simplex Blending ([ensemble_oof.py](../scripts/ensemble_oof.py))

Before temperature scaling, OOF and test logits are row-wise z-normalized (`z_normalize_logits`) so raw decoder/encoder OOF distributions match CoMatch's fold-averaged z-normalized `test_logits_mean.npz` scale. Inside each outer grouped fold (`seed=42`), per-model temperatures (`L-BFGS-B` analytical gradients) and non-negative log-linear mixture weights (`SLSQP`, `sum = 1.000`) are estimated strictly on training folds and evaluated out-of-fold:

| Nested Ensemble Profile | OOF NLL | OOF Top-1 | OOF Top-3 Recall | OOF MAP@3 | Fold-Mean Simplex Weights (Sum = `1.000`) | Fold-Weight Std |
|---|---:|---:|---:|---:|---|---|
| **2-Family Free-CPU Pair** (`DeBERTa-lg + Gemma-4-E4B`) | `0.1583` | `0.960` | `0.990` | `0.9733` | `Gemma-4-E4B: 0.651`, `DeBERTa-lg: 0.349` | `±0.014 / ±0.014` |
| **3-Family Core** (`DeBERTa-lg + Qwen3-14B + Phi-4-14B`) | `0.0944` | `0.975` | `0.995` | `0.9850` | `Qwen3-14B: 0.552`, `DeBERTa-lg: 0.251`, `Phi-4-14B: 0.197` | `±0.158 / ±0.015 / ±0.169` |
| **4-Family GPU Champion** (`All 4 Families`) | **`0.0905`** | **`0.975`** | **`1.000`** | **`0.9867`** | `Qwen3-14B: 0.464`, `DeBERTa-lg: 0.201`, `Phi-4-14B: 0.168`, `Gemma-4-E4B: 0.167` | `±0.147 / ±0.012 / ±0.130 / ±0.031` |

Across all 5 outer folds of the 4-family ensemble (`folds 0..4`), held-out MAP@3 stays consistent (`0.9875`, `0.9701`, `0.9875`, `0.9878`, `1.0000`) and `DeBERTa-lg` retains a steady orthogonal weight (`0.187`–`0.219`, `std = 0.012`) while correlated sibling decoders (`Qwen3-14B` / `Phi-4-14B`, `0.990` agreement) exchange weight smoothly.

![Four-Family Diversity and Strictly Nested OOF](assets/four_family_diversity_and_nested_oof.png)

---

## 5. Forensic Positive-Control Audit & Test-Key Noise Ceiling

Structural comparison between `data/raw/test.csv` (`500` rows) and `data/raw/train.csv` (`200` canonical clusters) shows zero domain shift (`ADR-007`):
- `455/500` (`91.0%`) match `(core_q, A..E)` verbatim after stripping synthetic prefixes/suffixes.
- `3/500` (`0.6%`) introduce prompt-level neutral synonym swaps (`structures` vs `frameworks`) with identical `A..E` options.
- `42/500` (`8.4%`) swap neutral scaffold nouns inside options (`framework` / `mechanism` / `structure` / `system`) with `0` negation polarity flips (`Train: 39 prompt / 817 option hits; Test: 8 prompt / 182 option hits`).
- All `200/200` canonical clusters appear in `test.csv` (`0` unseen clusters, min test-to-canonical Jaccard `0.93`), and matched `458` exact-option test rows retain train's `A–E` answer prior (`chi2=1.32, p=0.8572`).

![Train-vs-Test Structural Forensics](assets/eda_train_test_forensics.png)

### External Kaggle Leaderboard Ledger vs. Clean OOF & Positive-Control Oracle

| Run ID | Type | Live Canonical OOF MAP@3 | Kaggle Private (`N=99`) | Kaggle Public (`N=401`) | Weighted Overall (`N=500`) |
|---|---|---:|---:|---:|---:|
| `comatch_base_v4` | Single Encoder | `0.9200` | `0.74579` | `0.74688` | `0.74666` |
| `comatch_large_v4` | Single Encoder | `0.9525` | `0.72727` | `0.73607` | `0.73433` |
| `qwen25_7b_v4` | Single Decoder | `0.9742` | `0.74747` | `0.74023` | `0.74166` |
| `qwen25_7b_qlora_v4` | Decoder QLoRA | `0.9717` | `0.73400` | `0.74231` | `0.74066` |
| `qwen25_14b_v4` | Single Decoder | `0.9825` | `0.73905` | `0.73690` | `0.73733` |
| `phi4_14b_v4` | Single Decoder | `0.9850` | `0.74915` | `0.73773` | `0.73999` |
| `gemini_3_flash_v3` | Hosted API RAG | `—` | `0.73400` | `0.75561` | `0.75133` |
| `v27_pure_local_lb_champ` | Blend Reference | `—` | `0.76094` | `0.75228` | `0.75399` |
| `v34a_4family_true_answer` | 4-Family Ensemble | **`0.9867`** | `0.74747` | `0.74231` | `0.74333` |
| `v34b_3family_large_qwen3_phi4` | 3-Family Ensemble | `0.9850` | `0.75252` | `0.74438` | `0.74599` |
| `v34c_cpu_deploy_large_gemma4` | 2-Family CPU Pair | `0.9733` | `0.75589` | `0.73857` | `0.74200` |
| `diag_train_oracle_control` | **Positive Control** | **`(train gold)`** | **`0.74747`** | **`0.74937`** | **`0.74899`** |

Submitting exact training canonical ground-truth answers (`diag_train_oracle_control`) across all `500` test rows achieves `0.74899` weighted MAP@3 (`374.50 / 500` points; `125.50` points lost):
- **Strict worst-case bound on the `458` exact-match rows (`455 + 3`):** Even if all `42` option-synonym rows scored `0.0` (`42.00` points lost), at least `125.50 - 42.00 = 83.50` exact-match rows lost full credit — proving **`>= 16.70%` of the full test set (`>= 18.23%` of the `458` exact-match rows)** holds ground-truth keys differing from `train.csv`.
- **Full-test divergence & Bayes noise ceiling:** Across all `500` rows, strict minimum divergence is `1 - 0.74899 = 25.10%` (`~31.71%` under symmetric 4-way random label flips solved from `1 - (19/24) * eta = 0.74899`). Under `eta = 0.30` uniform 4-way noise, the analytical Bayes MAP@3 ceiling is `(1 - 0.30) + 0.30 * (1/4 * (1/2 + 1/3)) = 0.7625`, while finite-sample Private evaluation (`N=99`) introduces binomial standard error `0.0436`. This explains why clean OOF advances compress flatly around `0.74`–`0.75` on Kaggle LB.

![OOF Convergence vs Kaggle Noisy LB Ceiling](assets/oof_vs_lb_noise_ceiling.png)

---

## 6. Error Forensics & Final Model Selection

### Remaining 4-Family Ensemble Misses (`N=200` Canonical OOF)

Live evaluation hits **`195/200` (`97.5%`) Top-1** and **`200/200` (`100.0%`) Top-3 Recall** (`max true rank = 3`), leaving exactly five Top-1 misses:

| Cluster | QID | True | Ensemble Top-3 | True Rank | `DeBERTa-lg` | `Gemma-4-E4B` | `Qwen3-14B` | `Phi-4-14B` | Question Excerpt |
|---|---:|:---:|---:|---:|:---:|:---:|:---:|:---:|---|
| `C035` | `261` | `C` | `A C B` | `2` | **`C`** | `B` | `A` | `A` | What is the significance of regularization in terms of renormalization problems in physics? |
| `C084` | `1079` | `E` | `C E B` | `2` | **`E`** | `C` | `C` | `C` | What is the relevant type of coherence for the Young's double-slit interferometer? |
| `C106` | `391` | `D` | `E D C` | `2` | **`D`** | **`D`** | `E` | `E` | What is the Roche limit? |
| `C144` | `1878` | `A` | `D A C` | `2` | **`A`** | `D` | `D` | `D` | What is the main focus of cryogenic and noble liquid detectors in dark matter experiments? |
| `C158` | `316` | `B` | `C E B` | `3` | `E` | `C` | `C` | `C` | What is the reason for the sun appearing slightly yellowish when viewed from Earth? |

On four of five cases (`C035`, `C084`, `C106`, `C144`), `CoMatch DeBERTa-v3-large` uniquely selects or co-selects the ground-truth answer when larger 14B decoders disagree or miss, keeping all four misses at Rank `2`. On `C158`, row-wise z-normalization bounds `DeBERTa-lg`'s outlier score so decoder second-place probability preserves true label `B` at Rank `3`.

### Four-Layer Anti-Overfitting Architecture
1. **Cross-Validation Splitting:** `assign_grouped_folds(..., n_splits=5, seed=42)` grouped strictly by `canonical_id` eliminates `100%` paraphrase cluster overlap.
2. **Training Realization Hygiene:** Inside-fold wrapper stripping, deduplication, `cluster_weight_power=0.5`, and cyclic option-slot balancing neutralize wrapper shift (`30.0 pp`) and raw `A–E` positional bias.
3. **Model & Scoring Regularization:** CoMatch uses zero-initialized gates plus zero-shot KL self-distillation (`beta_kl=0.25`); decoders stay frozen under 2x Cyclic TTA.
4. **Calibration & Ensembling:** Strictly nested `L-BFGS-B` temperature scaling and `SLSQP` simplex weighting fit only inside outer training folds.

### Final Production Selection Matrix

| Role | Artifact ID | Architecture | Nested OOF NLL | Nested OOF MAP@3 | Top-3 Recall | Kaggle Priv / Pub (`Overall`) |
|---|---|---|---:|---:|---:|---|
| **Primary Full-GPU Champion** | `v34a_4family_true_answer` | `CoMatch-DeBERTa-Large + Gemma-4-E4B + Qwen3-14B + Phi-4-14B` | `0.0905` | `0.9867` | `100.0%` | `0.74747 / 0.74231 (0.74333)` |
| **Free-CPU Deployment Pair** | `v34c_cpu_deploy_large_gemma4` | `CoMatch-DeBERTa-Large + Gemma-4-E4B` | `0.1583` | `0.9733` | `99.0%` | `0.75589 / 0.73857 (0.74200)` |
| **Noisy-LB Historical Reference** | `v27_pure_local_lb_champ` | `0.45 CoMatch-Base + 0.40 Qwen2.5-7B + 0.15 Qwen2.5-14B` | `—` | `—` | `—` | `0.76094 / 0.75228 (0.75399)` |

---

## 7. Reproducibility & Artifact Registry

| Artifact Category | Location / Target | Access | Contents & Role |
|---|---|---|---|
| **Source Code & Pipelines** | [smart-mcq-solver (GitHub)](https://github.com/vini-cyberpunk/smart-mcq-solver) | Public | Modular package (`src/mcq_rag/`), retrieval builders, CoMatch trainer, CLI scorers, nested calibrator, ADRs, unit/integration suite |
| **Executed Notebooks** | [01_data_forensics_and_eda.ipynb](../notebooks/exploration/01_data_forensics_and_eda.ipynb), [02_error_analysis_and_evaluation_audit.ipynb](../notebooks/experiments/02_error_analysis_and_evaluation_audit.ipynb) | Public (GitHub) | Full reproducible pre-modeling EDA and post-modeling nested audit with saved outputs |
| **Trained Encoder Weights** | [vini-cyberpunk/smart-mcq-comatch-deberta-v3](https://huggingface.co/vini-cyberpunk/smart-mcq-comatch-deberta-v3) | Public (HF Hub) | 5-fold FP16 delta checkpoints (`58.9 MB/fold` Base, `104.1 MB/fold` Large) for `CoMatch DeBERTa-v3-base` and `CoMatch DeBERTa-v3-large` |
| **Pre-Retrieved Evidence Cache** | [vini-cyberpunk/smart-mcq-rag-contexts-v4](https://huggingface.co/datasets/vini-cyberpunk/smart-mcq-rag-contexts-v4) | Private (HF Dataset) | Versioned `rag_contexts_v4.jsonl` (`665` SHA-256 signatures, 100% train/test coverage; rebuildable via Wikipedia ingest + [build_rag_cache_v4.py](../scripts/build_rag_cache_v4.py)) |
| **Cached Experiment Logits** | `artifacts/experiments/v4_logits/` (gitignored locally) | Local / Derived | `.npz` OOF & test logits across 8 saved models; summarized in [kaggle_lb_ledger.json](../artifacts/experiments/kaggle_lb_ledger.json) and [submission/README.md](../submission/README.md) |
| **Self-Hosted Docker App** | [spaces/smart-mcq-solver/](../spaces/smart-mcq-solver/README.md) | Local Docker (`port 7860`) | Self-contained CPU Streamlit app combining live MediaWiki BM25+IDF RAG, `vini-cyberpunk/smart-mcq-comatch-deberta-v3` (`comatch_deberta_v3_large_v4/fold_0/best_delta.pt` INT8), and `ggml-org/gemma-4-E4B-it-GGUF` (`gemma-4-E4B-it-Q4_0.gguf`, `4.59 GB`) via `llama-cpp-python` |

---

## 8. Limitations & Production Deployment Architecture

### Known Limitations
- **Small Canonical Sample Size (`N=200`):** Grouping strictly on `canonical_id` avoids duplicate inflation but limits unique validation concepts to `200` items (`~40` per outer fold). Consequently, two high-agreement sibling decoders (`Qwen3-14B` vs `Phi-4-14B`, `0.990` agreement) exchange weight (`std +/- 0.147` and `+/- 0.130`) across outer folds.
- **Hidden Test Key Divergence (`~30%` Ceiling):** As verified via `diag_train_oracle_control`, external competition leaderboard scores saturate near `~0.75` regardless of clean validation accuracy above `0.95`.
- **Single-Token Option Framing:** Zero-shot decoder logit scoring requires `[A..E]` single-token prompt templates (`enable_thinking=False`) and does not cover open-ended free-form question answering without candidate choices.

### Self-Hosted Pure-Local CPU Deployment Architecture (`<= 16 GB RAM`)
To preserve exact `v34c` fidelity without cloud downgrades or paid HF PRO hosting (`sdk: docker` requires HF PRO), live interactive inference runs as a self-contained CPU Docker Streamlit app in [spaces/smart-mcq-solver/](../spaces/smart-mcq-solver/README.md) (`0.9733` nested OOF MAP@3, `99.0%` Top-3 Recall, `0.75589` Private LB, zero paid APIs):

1. **On-Demand Live MediaWiki Retrieval (`rag_engine.py`):** Applies synthetic wrapper stripping, `U+2011` normalization, and non-truncating scientific entity queries against the English Wikipedia API, splits articles into `~200`-word chunks (`40` overlap), and ranks `Top-5 [C1..C5]` evidence chunks via `BM25Okapi` + option-IDF salience (skipping heavy 2 GB cross-encoder rerankers so total host RAM fits under 16 GB).
2. **CoMatch Encoder Track (`model_engine.py`):** Downloads `comatch_deberta_v3_large_v4/fold_0/best_delta.pt` from `vini-cyberpunk/smart-mcq-comatch-deberta-v3` over `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` and applies `torch.ao.quantization.quantize_dynamic` INT8 on `nn.Linear` layers.
3. **Quantized Decoder Track (`4.59 GB` GGUF):** Downloads `gemma-4-E4B-it-Q4_0.gguf` from `ggml-org/gemma-4-E4B-it-GGUF` and runs `llama_cpp.Llama(..., n_ctx=2048, n_threads=2, logits_all=False, verbose=False)` with non-thinking prompt formatting (`<|turn>model\n<|channel>thought\n<channel|>`) and single-token `[A..E]` logit extraction (plus optional `2x` Cyclic TTA `shifts=(0, 2)`).
4. **Calibrated Simplex Blend (`< 1 ms`):** Row z-normalization + nested-fit scalar temperatures (`0.394814` CoMatch / `0.448430` Gemma-4) + (`0.349` CoMatch-Large + `0.651` Gemma-4-E4B) log-linear aggregation emits ranked Top-3 answers, launchable locally via `docker build -t smart-mcq-solver spaces/smart-mcq-solver && docker run --rm -p 7860:7860 smart-mcq-solver`.
