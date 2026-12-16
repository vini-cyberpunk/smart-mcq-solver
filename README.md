# smart-mcq-solver

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![CI](https://github.com/vini-cyberpunk/smart-mcq-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/vini-cyberpunk/smart-mcq-solver/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Hugging Face Weights](https://img.shields.io/badge/HF%20Weights-CoMatch%20DeBERTa--v3-yellow.svg)](https://huggingface.co/vini-cyberpunk/smart-mcq-comatch-deberta-v3)

Pure-local hybrid Wikipedia Parent-Child RAG, custom `CoMatchingOptionContrastNet` NLI cross-encoders, and 4-bit open-weights decoders calibrated via strictly nested 5-fold ensembling for five-option scientific MCQ ranking (`0.9867` nested canonical OOF MAP@3, `100.0%` Top-3 Recall, `0` runtime API calls).

*Dataset note:* The underlying dataset originated from the private *Smart MCQ Solver Challenge* (IITM Kaggle InClass).

[Technical Report](docs/TECHNICAL_REPORT.md) | [EDA Notebook](notebooks/exploration/01_data_forensics_and_eda.ipynb) | [Evaluation Audit](notebooks/experiments/02_error_analysis_and_evaluation_audit.ipynb) | [HF Model Weights](https://huggingface.co/vini-cyberpunk/smart-mcq-comatch-deberta-v3) | [Self-Hosted Docker App](spaces/smart-mcq-solver/README.md)

---

## Headline Benchmark Results

All out-of-fold (`OOF`) scores are evaluated live across all `200` canonical clusters under leak-free 5-fold `StratifiedGroupKFold` (`seed=42`) with per-row z-normalization and strictly nested `L-BFGS-B` + `SLSQP` simplex calibration; competition scores reflect [kaggle_lb_ledger.json](artifacts/experiments/kaggle_lb_ledger.json).

| Artifact / Run | Composition | Nested OOF NLL | OOF Top-1 | OOF Top-3 Recall | OOF MAP@3 | Kaggle Priv / Pub (`Overall`) |
|---|---|---:|---:|---:|---:|---|
| **`v34a_4family_true_answer`** (GPU Champion) | `0.464 Qwen3-14B` + `0.201 DeBERTa-lg` + `0.168 Phi-4-14B` + `0.167 Gemma-4-E4B` | **`0.0905`** | **`0.975`** | **`100.0%`** | **`0.9867`** | `0.74747 / 0.74231 (0.74333)` |
| **`v34c_cpu_deploy_large_gemma4`** (Free-CPU Pair) | `0.651 Gemma-4-E4B` + `0.349 CoMatch DeBERTa-v3-large` | `0.1583` | `0.960` | `99.0%` | `0.9733` | `0.75589 / 0.73857 (0.74200)` |
| `v27_pure_local_lb_champ` (LB Reference) | `0.45 CoMatch-Base` + `0.40 Qwen2.5-7B` + `0.15 Qwen2.5-14B` | `—` | `—` | `—` | `—` | **`0.76094 / 0.75228 (0.75399)`** |
| `diag_train_oracle_control` (Positive Control) | Exact `train.csv` canonical gold labels transferred to matched test rows | `(train gold)` | `—` | `—` | `—` | `0.74747 / 0.74937 (0.74899)` |

Using train ground truth verbatim scores `0.74899` overall on Kaggle, proving `>= 16.70%` of the test set (`>= 18.23%` of the `458` exact option-set match rows) and `25.10%`–`31.71%` overall diverge from `train.csv`, imposing an analytical `0.7625` ceiling at `30%` noise ([ADR-007](docs/decisions/007-forensic-test-ceiling-and-positive-control-audit.md)).

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw 5-Way MCQ"] --> B["U+2011 & Wrapper Normalization"]
    B --> C["Hybrid Wikipedia Parent-Child RAG (BGE + BM25 + RRF + BGE-M3 Rerank)"]
    C --> D["CoMatch DeBERTa-v3-large (5-Fold)"]
    C --> E["Frozen 4-Bit Decoders (Gemma-4-E4B, Qwen3-14B, Phi-4) + 2x Cyclic TTA"]
    D --> F["Row Z-Norm + Nested L-BFGS-B Calibration & SLSQP Simplex Blend"]
    E --> F
    F --> G["Validated Top-3 Predictions (MAP@3)"]
```

![Four-Family Agreement, Nested Weight Stability, and OOF Progression](docs/assets/four_family_diversity_and_nested_oof.png)
*Cross-paradigm agreement (`0.890`–`0.900` DeBERTa vs decoders), stable fold simplex weights, and nested OOF NLL reduction down to `0.0905` (`100.0%` Top-3 Recall).*

![Canonical OOF Convergence vs Noisy Kaggle LB Ceiling](docs/assets/oof_vs_lb_noise_ceiling.png)
*OOF convergence (`0.9200` to `0.9867`) against the `0.74899` positive-control train oracle, analytical `0.7625` 30%-noise Bayes ceiling, and `N=99` Private variance.*

---

## Reproducibility & Artifact Registry

| Component | Target | Visibility |
|---|---|---|
| Source Code, CLIs, ADRs & Executed Notebooks | [GitHub Repository (`vini-cyberpunk/smart-mcq-solver`)](https://github.com/vini-cyberpunk/smart-mcq-solver) | Public |
| CoMatch 5-Fold FP16 Delta Checkpoints (`Base` & `Large`) | [HF Model Repository (`vini-cyberpunk/smart-mcq-comatch-deberta-v3`)](https://huggingface.co/vini-cyberpunk/smart-mcq-comatch-deberta-v3) | Public |
| Pre-Retrieved `v4` Wikipedia Contexts (`665` SHA-256 signatures) | [HF Dataset (`vini-cyberpunk/smart-mcq-rag-contexts-v4`)](https://huggingface.co/datasets/vini-cyberpunk/smart-mcq-rag-contexts-v4) | Private (rebuildable via [build_rag_cache_v4.py](scripts/build_rag_cache_v4.py)) |
| External Competition Leaderboard Ledger | [kaggle_lb_ledger.json](artifacts/experiments/kaggle_lb_ledger.json) & [submission/README.md](submission/README.md) | Public (Git) |
| Self-Hosted Pure-Local CPU Docker App (`v34c` + MediaWiki RAG) | [spaces/smart-mcq-solver/](spaces/smart-mcq-solver/README.md) (`Streamlit` on port `7860`) | Local Docker (Free CPU, `16 GB` RAM) |

---

## Quickstart

```bash
# 1. Install locked environment with dev tools
uv sync --extra dev

# 2. Run full offline QA suite (ruff lint, mypy typecheck, unit + integration tests)
make qa

# 3. Reproduce strictly nested 5-fold calibration & simplex weights from cached v4 logits
make ensemble-oof

# 4. Launch self-hosted pure-local CPU Streamlit Docker app (port 7860, 16 GB RAM, 0 paid APIs)
docker build -t smart-mcq-solver spaces/smart-mcq-solver
docker run --rm -p 7860:7860 smart-mcq-solver

# 5. Run CoMatch 5-fold training or decoder 2x Cyclic TTA scoring on GPU
uv run python scripts/train_comatch_mc_net.py --config configs/experiments/kb_retrieval_v4.yaml --output-dir artifacts/models/comatch_deberta_v3_large_v4 --backbone MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli --backbone-lr 1.2e-5 --head-lr 5e-4 --gate-lr 3e-3 --grad-checkpointing --resume
uv run python scripts/score_decoder_llm.py --model-name google/gemma-4-E4B-it --output artifacts/experiments/v4_logits/gemma4_e4b_v4_logits.npz
```

---

## Repository Structure

```text
smart-mcq-solver/
├── artifacts/
│   ├── cache/                           # Local retrieval caches (gitignored except tracked audits)
│   └── experiments/
│       └── kaggle_lb_ledger.json        # External Kaggle Priv/Pub/Overall MAP@3 ground truth
├── configs/
│   ├── default.yaml                     # Baseline application schema configuration
│   └── experiments/                     # kb_retrieval_v4, comatch_base_v4, comatch_large_v4, legacy YAML presets
├── data/                                # Raw CSVs, processed splits, retrieval qrels, local KB (gitignored)
├── docs/
│   ├── TECHNICAL_REPORT.md              # Full 8-section post-overhaul engineering & evaluation report
│   ├── assets/                          # 5 180-DPI EDA, nested calibration, and ceiling figures
│   └── decisions/                       # ADRs 001-007 (hybrid RRF, chunking, grouping, 4-family, oracle audit)
├── notebooks/
│   ├── exploration/
│   │   └── 01_data_forensics_and_eda.ipynb
│   └── experiments/
│       └── 02_error_analysis_and_evaluation_audit.ipynb
├── scripts/
│   ├── build_rag_cache_v4.py            # Title-aware BGE + BM25 + BGE-M3 parent-child cache builder
│   ├── train_comatch_mc_net.py          # Resumable 5-fold CoMatchingOptionContrastNet trainer
│   ├── score_decoder_llm.py             # 4-bit causal/multimodal LM scorer with 2x Cyclic TTA
│   └── ensemble_oof.py                  # Strictly nested L-BFGS-B + SLSQP simplex ensemble CLI
├── spaces/
│   └── smart-mcq-solver/                # Self-hosted CPU Docker Streamlit app (v34c INT8 + Gemma-4 Q4_0 + MediaWiki RAG)
├── src/mcq_rag/                         # Core RAG package (ingestion, preprocessing, indexing, training, serving)
├── submission/
│   ├── README.md                        # Submission manifest linked to kaggle_lb_ledger.json
│   └── v*.csv                           # Validated Kaggle ID,Prediction CSVs
├── tests/                               # Unit & offline integration test suite (pytest)
├── Makefile                             # qa, ensemble-oof, evaluate, serve targets
└── pyproject.toml                       # Package metadata, Ruff, Mypy, and Pytest settings
```
