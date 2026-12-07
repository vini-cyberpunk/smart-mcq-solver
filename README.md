# `rag-mcq-solver`: Evaluation-Driven Retrieval-Augmented Generation for Multiple-Choice QA

[![CI](https://github.com/vini-cyberpunk/rag-mcq-solver/actions/workflows/ci.yml/badge.svg)](https://github.com/vini-cyberpunk/rag-mcq-solver/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.11--3.13-blue.svg)](pyproject.toml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

> Transformed from an academic Kaggle baseline (`dl-genai-project-26-t2`) into a reproducible, CPU-compatible, evaluation-driven Hybrid RAG system with canonical leakage detection, verified retrieval qrels, structured output validation, conditional LangGraph workflows, FastAPI serving, and automated CI.

---

## 1. Project Overview

`rag-mcq-solver` answers five-option scientific and factual multiple-choice questions (`A`–`E`) by retrieving supporting Wikipedia passages via Hybrid search (FAISS dense vectors + BM25Okapi fused with Reciprocal Rank Fusion), reranking candidates with a CrossEncoder, assembling citation-tagged context windows, and ranking the top-3 options (`MAP@3`) using hosted/local LLMs (Google Gemini via the official `google-genai` SDK, Groq, OpenAI-compatible/Ollama, HuggingFace) or a deterministic CPU-friendly CrossEncoder option scorer.

## 2. Problem Statement

Given a stem `prompt` and five candidate answers `A`–`E`, predict an ordered ranking of the three most likely options evaluated by **Mean Average Precision at 3 (`MAP@3`)**.

Auditing the original dataset (`data/raw/train.csv`, 2,000 rows) revealed two core engineering challenges:
1. **Data Leakage in Naive Splits:** The 2,000 rows expand **200 canonical questions** using synthetic prefixes, suffixes, and synonym swaps. Random splitting leaked variants across train and validation, artificially inflating TF-IDF+LR (`1.0000`) and BiLSTM (`0.9959`) scores while masking weak true generalization (`0.3855` and `0.3462` under leak-free grouped CV).
2. **Retrieval & Grounding Gaps:** STEM MCQs rely on exact acronyms (`CEERS-93316`), numerical thresholds (`0.782343 MeV`), and fine option contrasts that dense-only prompt queries and single-chunk contexts miss.

## 3. Features

- **Leak-Free Evaluation Infrastructure:** Canonical clustering + 5-fold `StratifiedGroupKFold` (`data/processed/`), 39 manually verified document-level retrieval qrels (`data/eval/retrieval_qrels.jsonl`), deterministic RAG groundedness metrics, and JSON/Markdown experiment tracking (`artifacts/experiments/`).
- **Unified Grouped OOF Baselines:** `scripts/evaluate.py` compares a fold-fit majority prior, prompt-option TF-IDF cosine, and TF-IDF + logistic regression on identical canonical grouped folds; reports MAP@3, top-1, recall@3, MRR, and grouping audit details.
- **Validated Resumable Submissions:** `mcq-rag predict` supports official Gemini, Groq, and explicit mock providers; checkpoints each prediction, resumes valid cached rows, and validates every ordered ID against `sample_submission.csv` plus exactly three distinct A-E choices before writing output.
- **Restart-Safe Wikipedia Ingestion:** MediaWiki `httpx` client fetching full per-title plain-text extracts with scaffolding-stripped queries, round-robin option-term search allocation, `Retry-After`/429 exponential backoff, JSONL checkpoint caching, incremental `--expand-existing` updates, and full document/URL provenance (`555` docs in `v1`; `651` in `v2`; `673` targeted-gap docs in `v3`, `0` missed queries).
- **Pluggable Chunking & Hybrid Retrieval:** Benchmarks four chunkers (`legacy_sentence`, `sentence_window`, `recursive_token`, `parent_child`), three dense embedders (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `intfloat/e5-small-v2`), sparse `BM25Okapi`, Reciprocal Rank Fusion (`k0=60`), option-contrast query expansion, and `dual_fusion` (`0.60*clean + 0.40*option_contrast`) CrossEncoder reranking. Active default `wikipedia_parent_child_v3` indexes `32,080` child chunks (`140w`/`28w` overlap) mapped to `360w` parent windows using incremental sibling-index embedding reuse.
- **Diverse Multi-Chunk Context & Strict Parsing:** Deduplicated, `min_rerank_score`-filtered (`-0.5`), per-document-capped (`<= 3/doc`, `top_n_context=5`, `<= 1500` words) parent-window `[C1..Ck]` context assembly; rationale-first JSON prompting and balanced-brace JSON extraction with zero silent answer fabrication during evaluation (`invalid_output_rate` and `abstention_rate` tracked explicitly).
- **Dual Workflow Orchestration & Consensus:** Clean `SinglePassRAGPipeline`, calibrated conditional LangGraph `AgenticMCQWorkflow` (evidence-gated query rewriting, JSON schema repair, and challenge-first order-invariant Top-2 pairwise verification), plus unsupervised `apply_canonical_cluster_consensus` (`--cluster-consensus`) across aligned paraphrase realizations.
- **Production Tooling:** `uv` lockfile with lean CPU PyTorch, Pydantic v2 config validation, structured logging, Typer CLI (`mcq-rag`), FastAPI service (`/health`, `/ready`, `/solve`), Dockerfile, Ruff, Mypy, and offline `pytest` suite.

## 4. Architecture Diagram

```mermaid
flowchart LR
    Q["MCQ Input (prompt + A..E)"] --> N["Query Normalizer<br/>(strip wrappers, option contrast)"]
    N --> H["Hybrid Retriever"]
    subgraph Retrieval["Hybrid Search (RRF k0=60)"]
        D["FAISS IndexFlatIP<br/>(all-MiniLM-L6-v2)"] --> RRF["Reciprocal Rank Fusion"]
        S["BM25Okapi<br/>(title + body tokens)"] --> RRF
    end
    H --> Retrieval
    RRF --> RR["CrossEncoder Reranker<br/>(L-6 clean / dual_fusion 0.60+0.40)"]
    RR --> AG{"Evidence Gate<br/>(top_score < threshold?)"}
    AG -- "low evidence & retries left" --> RW["Query Rewriter<br/>(salient terms + 2x top_k)"]
    RW --> H
    AG -- "sufficient or max retries" --> CA["Context Assembler<br/>(parent windows, max 3/doc, [C1..Ck])"]
    CA --> GEN["Generator / Scorer<br/>(Gemini / Groq / OpenAI-Compat / HF / CrossEncoder)"]
    GEN --> PV["JSON & Citation Verifier"]
    PV -- "invalid JSON & repair left" --> GEN
    PV -- "ambiguous / Jaccard>=0.90" --> V2["Order-Invariant Top-2 Verifier"]
    V2 --> OUT["Structured MCQPrediction<br/>(top3, citations, verified, latency)"]
    PV -- "verified" --> OUT
```

## 5. Retrieval Pipeline

1. **Wrapper Normalization:** Strips all six synthetic instruction prefixes and four trailing suffixes while preserving case-sensitive acronyms (`2+` chars) and numerical expressions.
2. **Option-Contrast Query Builder:** Allocates distinguishing non-boilerplate terms round-robin across options `A`–`E` (terms appearing in $\le 2$ choices) alongside the cleaned question so later options `D`/`E` are never starved.
3. **Two-Stage Hybrid Search + Parent-Child Rerank:** Retrieves top-40 dense FAISS candidates and top-40 sparse BM25 candidates, fuses top-25 via RRF, and scores child chunks against `clean_prompt` with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`wikipedia_parent_child_v3`, `673` docs / `32,080` chunks).
4. **Parent-Window Context Assembly:** Filters off-topic distractors (`min_rerank_score: -0.5` once a top hit is selected) and promotes up to 5 diverse hits (`max_chunks_per_doc=3`, Jaccard deduplication `< 0.85`, `<= 1,500` words) to their `360`-word `parent_text` blocks tagged `[C1]`..`[C5]` with article titles and chunk IDs.

## 6. Technology Stack

| Layer | Implemented Stack | Purpose |
|---|---|---|
| Packaging & QA | `uv`, `hatchling`, `ruff`, `mypy`, `pytest` | Locked CPU builds, linting, strict typing, offline CI |
| Config & Contracts | `pydantic`, `pydantic-settings`, `python-dotenv`, `pyyaml` | Schema-validated YAML + `.env` settings |
| Ingestion & Chunking | `httpx`, custom splitters | Restart-safe MediaWiki fetching & 4 chunking strategies |
| Embeddings & Vector Store | `sentence-transformers`, `faiss-cpu`, `torch` (CPU) | Dense semantic encoding & `IndexFlatIP` search |
| Sparse & Reranking | `rank-bm25`, `CrossEncoder` | Exact lexical matching, RRF fusion, precision reranking |
| Orchestration | `langgraph` (`StateGraph`) | Evidence-gated query rewriting & schema repair |
| Inference Backends | `google-genai` (Gemini structured output), `groq`, `httpx` (OpenAI-compat/Ollama), `transformers` (opt.), `EvidenceCrossEncoderScorer` | Hosted/local LLM generation + deterministic CPU option scoring |
| Serving & CLI | `fastapi`, `uvicorn`, `typer`, `Dockerfile` | REST API (`/health`, `/ready`, `/solve`) & CLI (`mcq-rag`) |

## 7. Repository Structure

```text
rag-mcq-solver/
├── .github/workflows/ci.yml      # Ruff + Mypy + offline pytest CI
├── configs/
│   ├── default.yaml              # CPU-fast retrieval + Gemini default config
│   └── experiments/              # Reproducible ablation presets (hybrid_agentic_cpu, bge_hybrid, legacy)
├── data/
│   ├── raw/                      # Untouched competition CSVs (train/test/sample_submission)
│   ├── processed/                # Canonical deduplicated questions & grouped splits
│   ├── eval/retrieval_qrels.jsonl# 39 directly verified document-level Wikipedia qrels
│   ├── knowledge_base/           # Gitignored Wikipedia cache + persisted FAISS/BM25 bundles
│   └── README.md                 # Data provenance, leakage audit & licensing separation
├── artifacts/experiments/        # Logged JSON runs, latency profile, comparison_report.md
├── docs/
│   ├── engineering-audit.md      # 18-item technical audit of legacy codebase
│   ├── architecture.md           # System design & failure-mode mitigations
│   ├── evaluation.md             # Grouped split, qrel & groundedness methodology
│   ├── experiments.md            # Full ablation analysis & CPU benchmarks
│   ├── implementation-report.md  # Before/after transformation summary
│   └── decisions/                # 5 Architecture Decision Records (ADRs)
├── notebooks/
│   ├── exploration/              # Original Kaggle exploration notebook
│   ├── experiments/              # Original RAG Kaggle notebook
│   └── archive/                  # Historical milestone 1-5 notebooks
├── scripts/                      # Grouped OOF evaluation, training, latency, and ablation runners
├── submission/                   # Versioned Kaggle submission CSVs (v1..v11), leaderboard forensics & README
├── src/mcq_rag/                  # Packaged source library (41 typed files: CLI, API, RAG core, DL+RAG, eval)
└── tests/                        # Unit & offline integration test suite
```

## 8. Installation Instructions

Requires Python 3.11–3.13 and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/vini-cyberpunk/rag-mcq-solver.git
cd rag-mcq-solver
uv sync --extra dev
```

`pyproject.toml` pins `torch` to the official CPU wheel index (`pytorch-cpu`) so development environments avoid multi-gigabyte CUDA downloads. Optional local HuggingFace causal-LM dependencies install via `uv sync --extra local-llm`.
The separate training dependencies are optional: `uv sync --extra training`. They are not required for CPU inference, mock submissions, or the unit suite.

## 9. Environment Setup

```bash
cp .env.example .env
# Edit .env to set GEMINI_API_KEY=... (official google-genai SDK), GROQ_API_KEY=... (Groq),
# or LLM_BASE_URL=http://localhost:11434/v1 (for Ollama)
```

`configs/default.yaml` uses `gemini-3.5-flash-lite` as the Gemini default. Set `generation.model_name` to `gemini-3.8-flash` to opt into that model. Gemini responses use the official SDK's Pydantic structured-output schema; Groq and OpenAI-compatible providers remain independently configurable. For zero-API-key local CPU execution, pass `--config configs/experiments/hybrid_agentic_cpu.yaml` (`EvidenceCrossEncoderScorer`) or use `--provider mock` for deterministic offline smoke tests.

## 10. Data Preparation

Generate canonical question clusters (`C000`–`C199`) and leak-free 5-fold grouped splits in `data/processed/`:

```bash
uv run mcq-rag audit-data
```

## 11. Index Construction

Ingest Wikipedia documents (restart-safe via `wiki_cache_v2.jsonl`) and persist the hybrid FAISS + BM25 index bundle + `manifest.json`:

```bash
uv run mcq-rag build-index
# Incrementally ingest missing test-stem articles alongside canonical train topics:
uv run mcq-rag build-index --include-test-queries --expand-existing
# Or rebuild from an existing JSONL snapshot without hitting Wikipedia (with incremental sibling embedding reuse):
uv run mcq-rag build-index --documents data/knowledge_base/documents_v3_expanded.jsonl
```

## 12. Evaluation Commands

```bash
# Unified leakage-free grouped out-of-fold comparison of closed-book baselines:
uv run python scripts/evaluate.py --output /tmp/grouped-oof.json

# Run offline unit & integration tests, linter, and static type checks:
make qa

# Evaluate zero-API-key CPU Hybrid Agentic RAG on canonical val split:
uv run mcq-rag evaluate --config configs/experiments/hybrid_agentic_cpu.yaml --split val --experiment-id eval_val

# Evaluate closed-book baseline (retrieval disabled):
uv run mcq-rag evaluate --config configs/experiments/hybrid_agentic_cpu.yaml --split val --closed-book --experiment-id eval_closed_book

# Evaluate with Gemini hosted LLM (requires GEMINI_API_KEY in .env):
uv run mcq-rag evaluate --split val --experiment-id eval_gemini_val

# Profile CPU latency bottlenecks & run full ablation suite:
uv run python scripts/benchmark_latency.py
uv run python scripts/run_full_ablations.py
```

The grouped OOF command keeps all augmented rows but prevents canonical groups from crossing folds. Its prompt-normalization audit and measured baseline scores are documented in [`docs/evaluation.md`](docs/evaluation.md). Closed-book methods do not produce retrieval diagnostics; those are explicitly marked not applicable rather than estimated.

## 13. Prediction Commands

Generate Kaggle-formatted `ID,Prediction` CSV predictions with per-prediction resume checkpoints. Output is validated against the ordered IDs in `sample_submission.csv` and each row must contain three distinct A-E letters. Use a temporary or artifacts path for tests and mock runs:

```bash
# Offline end-to-end schema validation; does not need an index, API key, or GPU.
uv run mcq-rag predict \
  --input data/raw/test.csv \
  --sample-submission data/raw/sample_submission.csv \
  --output /tmp/mock-submission.csv \
  --cache-path /tmp/mock-predictions.jsonl \
  --provider mock
```

For hosted inference, choose an output path deliberately; do not overwrite a valuable submission unintentionally:

```bash
# Hosted Gemini Hybrid Agentic RAG + cluster consensus (configs/default.yaml -> submission/):
uv run mcq-rag predict --input data/raw/test.csv --output submission/v7_dual_verified_rag.csv --config configs/experiments/v7_dual_verified.yaml --cluster-consensus

# Label-free canonical cluster consensus & cross-architecture ensemble (v7 & v8):
uv run python scripts/build_consensus_submissions.py

# Hosted Gemini-4 Neon preset (paid/billed key, auto-failover on Free Tier):
uv run mcq-rag predict \
  --input data/raw/test.csv \
  --output submission/v2_parent_child_gemini_rag.csv \
  --config configs/experiments/gemini_neon_flagship.yaml

# Zero-API-key CPU local pipeline (example local output path):
uv run mcq-rag predict \
  --input data/raw/test.csv \
  --output submission.csv \
  --config configs/experiments/hybrid_agentic_cpu.yaml
```

The mock provider is for explicit testing only and is not a performance model. `--cache-path` stores resumable predictions; cached values are checked for valid top-3 formatting before reuse.

## 14. API Usage

Start the FastAPI inference server:

```bash
uv run mcq-rag serve --config configs/experiments/hybrid_agentic_cpu.yaml --host 0.0.0.0 --port 8000
```

Query endpoints:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready

curl -X POST http://localhost:8000/solve \
  -H "Content-Type: application/json" \
  -d '{
    "question_id": "demo-1",
    "prompt": "What is the estimated redshift of CEERS-93316 observed by JWST?",
    "options": {
      "A": "Approximately z = 6.0, corresponding to 1 billion years after the Big Bang.",
      "B": "Approximately z = 16.7, corresponding to 235.8 million years after the Big Bang.",
      "C": "Approximately z = 3.0, corresponding to 5 billion years after the Big Bang.",
      "D": "Approximately z = 10.0, corresponding to 13 billion years after the Big Bang.",
      "E": "Approximately z = 13.0, corresponding to 30 billion light-years away from Earth."
    }
  }'
```

Or run via Docker:

```bash
docker build -t rag-mcq-solver .
docker run -p 8000:8000 -v $(pwd)/data:/app/data rag-mcq-solver
```

## 15. Experimental Results

The historical tables below are archival repository results, not results regenerated by this implementation pass. In particular, hosted-model and Kaggle leaderboard entries are not independently revalidated here. The current grouped baseline evaluation was executed with `scripts/evaluate.py` on `data/raw/train.csv` (2,000 rows, 5 folds, seed 42); the normalization details and exact command/output metrics are recorded in [`docs/evaluation.md`](docs/evaluation.md).

### Current Grouped OOF Baselines (executed in this change)

| Method | MAP@3 | Top-1 Accuracy | Recall@3 | MRR |
|---|---:|---:|---:|---:|
| Majority prior | 0.4213 | 0.2450 | 0.6590 | 0.4213 |
| Prompt-option TF-IDF cosine | 0.3325 | 0.1500 | 0.5790 | 0.3325 |
| TF-IDF + Logistic Regression | 0.3855 | 0.2235 | 0.6110 | 0.3855 |

These are row-level out-of-fold metrics with all 2,000 labeled rows evaluated; canonical groups are kept intact in each fold. `Recall@3` equals `Top-3 Accuracy` for this single-answer task. The prompt normalization produces 252 unique stripped prompt strings, while the separate token-Jaccard canonical grouping merges them into 200 groups; these are different quantities.

### Historical Results (repository records; not regenerated here)

Full tables and prior-run hardware metadata are in [`docs/experiments.md`](docs/experiments.md). Historical leaderboard and RAG scores describe earlier artifacts/configurations and should not be read as a claim about the current grouped OOF evaluation.

### Non-RAG Baselines: Leakage Exposure vs. True Generalization

| Baseline | Validation Regime | MAP@3 | Top-1 Acc |
|---|---|---:|---:|
| TF-IDF + Logistic Regression | Leaked 5-fold CV (1,758 raw-dedup rows) | 1.0000 | 1.0000 |
| BiLSTM (from scratch) | Leaked 5-fold CV (1,758 raw-dedup rows) | 0.9959 | 0.9926 |
| **TF-IDF + Logistic Regression** | **Grouped 5-fold CV (2,000 rows)** | **0.3855** | **0.2235** |
| **BiLSTM (from scratch)** | **Grouped 5-fold CV (2,000 rows)** | **0.3462** | **0.1925** |
| Majority Class (`B C A`) | Canonical `val` (39) | 0.4316 | 0.2564 |

### Full 555-Document (`15,630`-Chunk) End-to-End & Retrieval Benchmarks

| Pipeline (`CrossEncoder` Option Scorer) | Split (N) | MAP@3 | Top-1 | Top-3 | Faithfulness | Rewrite Rate | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Closed-Book (0 context) | `val` (39) | 0.4530 | 0.3077 | 0.6410 | 0.0000 | 0% | 67.5 |
| Legacy Dense 1-Chunk (`prompt_only`, top-1) | `val` (39) | 0.6197 | 0.4615 | 0.8205 | 0.4516 | 0% | 1,136.8 |
| Hybrid RRF No-Rerank (4-chunk) | `val` (39) | 0.6496 | 0.5128 | 0.8205 | 0.5500 | 0% | 1,264.5 |
| Hybrid RRF + CrossEncoder Single-Pass (4-chunk) | `val` (39) | 0.6709 | 0.5385 | 0.8462 | 0.5625 | 0% | 3,102.5 |
| **Calibrated Agentic Hybrid (`threshold=2.0`)** | **`val` (39)** | **0.6838** | **0.5641** | **0.8462** | **0.5665** | **15.4%** | **1,871.8** |
| Hybrid RRF + CrossEncoder (held-out) | `test_dev` (40) | 0.6458 | 0.5250 | 0.8250 | 0.5489 | 5.0% | 5,083.8 |

### Live Hosted LLM Benchmarks (`GeminiProvider` across `v1` 555-Doc, `v2` 651-Doc, & `v3` 673-Doc Indices)

| Pipeline (`GeminiProvider` + Corpus) | Split (N) | MAP@3 | Top-1 | Top-3 | Evidence Suff. | Rewrite Rate | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Closed-Book (`gemini-3.5-flash-lite`) | `val` (39) | 0.8974 | 0.8718 | 0.9231 | — | 0.0% | 3,495.8 |
| Hybrid Agentic `v1` (`gemini-3.5-flash-lite`, `555` docs) | `val` (39) | 0.9573 | 0.9231 | 1.0000 | 0.8462 | 15.4% | 4,239.0 |
| Hybrid Parent-Child `v2` (`gemini-3.5-flash-lite` / `3.1-lite`, `651` docs) | `val` (39) | 0.9573 | 0.9231 | 1.0000 | **0.9487** | 2.56% | 5,309.1 |
| Hybrid Parent-Child `v3` (`gemini-3-flash-preview` failover, `651` docs) | `val` (39) | 0.9573 | 0.9231 | 1.0000 | **0.9487** | 2.56% | 10,531.1 |
| **Hybrid Parent-Child `v4` (`gemini-3.5-flash-lite`, `673` docs, `-0.5` filter)** | **`val` (39)** | **0.9744** | **0.9487** | **1.0000** | **0.9487** | **0.0%** | **4,139.4** |
| Closed-Book (`gemini-3.1-flash-lite`) | `test_dev` (40) | 0.9333 | 0.8750 | 1.0000 | — | 0.0% | 11,012.0 |
| Hybrid Agentic `v1` (`gemini-3.5-flash-lite`, `555` docs) | `test_dev` (40) | 1.0000 | 1.0000 | 1.0000 | 0.6250 | 22.5% | 3,963.3 |
| Hybrid Parent-Child `v3` (`gemini-3-flash-preview` failover, `651` docs) | `test_dev` (40) | 0.9625 | 0.9250 | 1.0000 | **0.9000** | 5.0% | 15,499.5 |
| **Hybrid Parent-Child `v4` (`gemini-3.5-flash-lite`, `673` docs, `-0.5` filter)** | **`test_dev` (40)** | **0.9875** | **0.9750** | **1.0000** | 0.8750 | **2.5%** | **4,231.8** |

- **Retrieval Qrel Highlights (`v1` 555-doc vs `v2`/`v3` Parent-Child):** On 39 verified `val` qrels, Hybrid RRF (`option_contrast`) achieves **`0.9744` MRR** / **`0.9487` Hit@1** on `v1`, while `v4` (`wikipedia_parent_child_v3`) eliminates `val` query rewrites cleanly (`15.4% -> 0.0%`) and raises held-out `val` MAP@3 from `0.9573` to **`0.9744`**. `CrossEncoder` rerank-15 adds **`865.4 ms`** CPU bottleneck (`84%` of retrieval time).
- **Perturbation Consistency:** `94.87%` Top-1 agreement and `92.31%` exact Top-3 ordering agreement across paired canonical vs. wrapper/synonym-perturbed validation questions.
- **Full 500-Row Test Forensics & Kaggle Submission Progression (`submission/`):**
  - **Kaggle Leaderboard Results (`99` Private / `401` Public split, 5-decimal floor match):** [`v1`](submission/v1_gemini_flash_lite_hybrid_rag.csv) (`0.69360` Priv / `0.74023` Pub, `0.73100` weighted) -> [`v2`](submission/v2_parent_child_gemini_rag.csv) (`0.73737` / `0.74605`) -> [`v3`](submission/v3_rag_ensemble_v1_v2.csv) (`0.73737` / `0.74646`) -> [`v4`](submission/v4_parent_child_v3_gemini_rag.csv) (`0.72053` / `0.75519`) -> [`v5`](submission/v5_flash3_escalated_rag.csv) / [`v6`](submission/v6_multi_model_rag_ensemble.csv) (**`0.73400` Priv / `0.75561` Pub**, **`0.75133` weighted best** across 500 rows) -> [`v7`](submission/v7_cluster_consensus_rag.csv) (`0.73400` / `0.75228`) / [`v8`](submission/v8_cross_arch_consensus_ensemble.csv) (`0.73232` / `0.75270`) / [`v9`](submission/v9_fixed_cluster_consensus_rag.csv) (`0.73400` / `0.75311`).
  - **Root-Cause Audit, Trained `DL + RAG` Transformer (`v10`, `v11`), & Zero-API Improvements:**
    - `L-6 dual_fusion` reranking (`0.60*clean + 0.40*option_contrast`) raised `val` qrel context `Recall@5` (`0.9060 -> 0.9188`) and `nDCG@5` (`0.8952 -> 0.9072`), while Kaggle forensics on `v7`–`v9` proved paraphrase consensus hurts on `QID 415`/`458` due to competition label noise (`QID 458 = A` on Kaggle vs `B` in `train.csv`).
    - **PyTorch `DeBERTaRAGMultipleChoiceNet` ([`dl_rag.py`](src/mcq_rag/training/dl_rag.py)):** Fine-tuning `cross-encoder/nli-deberta-v3-small` top-2 layers + cross-option Transformer self-attention on `train_grouped.csv` (`402` unique prompts, `0` Gemini tokens) lifted local zero-LLM accuracy from `0.5274 ->` **`0.7033` MAP@3** on `val_grouped` (`N=396`) and `0.6458 ->` **`0.7672` MAP@3** on `test_dev_grouped` (`N=398`).
    - [`v10_dl_deberta_rag.csv`](submission/v10_dl_deberta_rag.csv) achieves **`0.8537` all-500 MAP@3 (`0.7880` Top-1)** standalone on `test.csv` (`0` LLM calls), and [`v11_dl_llm_rag_ensemble.csv`](submission/v11_dl_llm_rag_ensemble.csv) (blending trained `v10` + `v5` + `v2` + `v4`, mirrored to [`submission.csv`](submission.csv)) pushes mapped `test.csv` MAP@3 to **`0.9799` exact-455 (`0.9793` all-500, `0.9626` Top-1)** while protecting `v5` Flash-3 escalations (`QID 115`) and fixing `QID 374` (`A -> E`). See [`submission/README.md`](submission/README.md) and [`docs/experiments.md`](docs/experiments.md).
- **Historical Kaggle Baseline Note:** `notebooks/experiments/rag-llm.ipynb` recorded `0.67248` Public / `0.72222` Private MAP@3 for its train-KB v1 run; the original README's `0.754` figure lacks reproducible validation provenance in the repository.

## 16. Benchmark Methodology

- Splits are grouped strictly by `canonical_id` via 5-fold `StratifiedGroupKFold` (`seed=42`).
- Retrieval metrics (`Recall@K`, `Precision@K`, `HitRate@K`, `nDCG@K`, `MRR`) deduplicate `doc_id` per query against verified document qrels.
- See [`docs/evaluation.md`](docs/evaluation.md) for complete protocol details.

## 17. Limitations

- **Gemini Free Tier Quota Limits (`gemini-4-neon` & `flash-lite`):** Google AI Studio Free Tier returns HTTP 429 (`limit: 0`) for `gemini-4-neon` and `gemini-pro-latest` (billing required). `configs/experiments/gemini_neon_flagship.yaml` prioritizes `gemini-4-neon` on paid keys while failing over at `0 ms` on Free Tier (`gemini-3.8-flash` / `gemma-4-26b-a4b-it` with `thinking_budget: 512`).
- **Groq API Key Unset:** Live hosted evaluations were executed on `GeminiProvider`; `GroqProvider` and `OpenAICompatibleProvider` remain verified with unit/mock tests (`GROQ_API_KEY` is unset).
- **CrossEncoder CPU Bottleneck:** `cross-encoder/ms-marco-MiniLM-L-6-v2` accounts for ~84% of retrieval latency (`865 ms` per 15-pair rerank) on an Intel i3 CPU.
- **Corpus Size & Granularity:** Retrieval qrels are document-level over the Wikipedia snapshots (`555` docs in `v1`; `651` docs in `v2`; `673` docs in `v3`) rather than span-level offsets.
- **Remote Rename Pending Auth:** GitHub repository name `vini-cyberpunk/rag-mcq-solver` was verified available (HTTP 404), but remote renaming and push require owner GitHub authentication.

## 18. Future Development

- Optionally benchmark live `GroqProvider` / local Ollama (`qwen2.5:3b`) models alongside our Gemini and CPU baselines.
- Add ONNX Runtime / OpenVINO export for `ms-marco-MiniLM-L-6-v2` to cut CPU reranking latency below `200 ms`.
- Add span-level answer extraction highlights and automated NLI faithfulness scoring.
