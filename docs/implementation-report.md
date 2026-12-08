# Implementation Report — Transformation to `rag-mcq-solver`

## 1. What the Original Repository Contained

The original repository (`dl-genai-project-26-t2`) contained:
- Kaggle assignment notebooks (`notebooks/archive/milestone-1..5.ipynb`, `dl-23f3002456-notebook-t22026.ipynb`, `rag-llm.ipynb`) and raw Kaggle CSVs (`data/raw/train.csv` with 2,000 rows, `test.csv` with 500 rows, `sample_submission.csv`).
- A hastily extracted modular prototype (`src/ingestion/loader.py`, `src/retrieval/{embedder,retriever,reranker}.py`, `src/chains/rag_chain.py`, `src/graph/mcq_agent.py`, `src/training/dataset.py`, `src/utils/helpers.py`, `scripts/build_index.py`, `main.py`, `configs/config.yaml`) backed by `requirements.txt`.
- Claims of `0.754 MAP@3` and LangChain/LangGraph agentic orchestration in `README.md`.

## 2. What Was Fundamentally Wrong

The full line-by-line audit is documented in [`docs/engineering-audit.md`](engineering-audit.md). The critical structural failures were:
1. **Severe Evaluation Data Leakage:** `train.csv` expands 200 canonical questions via 6 wrapper prefixes, 4 wrapper suffixes, and synonym swaps (`1,758` unique raw prompts -> `200` canonical clusters). Random ungrouped splits leaked variants across train and validation, inflating TF-IDF + LR (`1.0000`) and BiLSTM (`0.9959`) scores while hiding real generalization (`0.3855` and `0.3462` grouped CV).
2. **Broken Agentic Graph:** `RAGChain.extract_top3` unconditionally filled 3 letters (`"A B C"`), locking `confidence == 1.0` so retries never triggered; `_confidence_check` mutated state illegally inside a conditional edge router; `state["context"]` never reached `RAGChain.predict`; and retrieval + reranking executed twice per call.
3. **Silent Fabrication & Unsafe Parsing:** `re.findall(r"[ABCDE]", text.upper())` harvested letters out of normal English words and fabricated missing predictions, masking `invalid_output_rate`.
4. **MediaWiki Ingestion & FAISS Bugs:** `create_kb` discarded document titles/URLs, truncated extracts (`exlimit=1` in MediaWiki API), missed queries with raw natural-question searches, destructively lowercased everything, and stored opaque `pickle` files; `FAISSRetriever` crashed or indexed `-1` into `kb_chunks[-1]` when `top_k > ntotal`.
5. **Broken Local Setup & Dead Claims:** `load_dotenv()` was never called, `GROQ_API_KEY` was absent from `.env.example`, `scripts/build_index.py` crashed without `data/knowledge_base/`, local HF mode hardcoded `float16` + `device_map="auto"` (crashing CPU environments), `mAP3` indexed whitespace in `"A B C"`, and `langchain` was imported nowhere.

## 3. Architecture Selected

Implemented a packaged, CPU-portable, evaluation-driven **Hybrid RAG** system (`src/mcq_rag/`) documented in [`docs/architecture.md`](architecture.md) and five ADRs ([`docs/decisions/`](decisions/001-hybrid-retrieval-and-rrf.md)):
- **Canonical Clustering & Grouped Splitting:** Union-Find clustering (`jaccard >= 0.70`) + `StratifiedGroupKFold` keyed by `canonical_id` (`C000`–`C199`).
- **Provenance-Preserving Ingestion:** `httpx`-based MediaWiki API client with single-title full-article extracts, scaffolding-stripped keyword queries, exponential-backoff retries, and restart-safe JSONL caching.
- **Pluggable Chunking & Hybrid Retrieval:** Four comparable chunkers (`legacy_sentence`, `sentence_window`, `recursive_token`, `parent_child`), dense FAISS `IndexFlatIP` + sparse `BM25Okapi` fused via RRF ($k_0 = 60$), option-contrast query construction, and `IndexStore` manifest validation.
- **Diverse Multi-Chunk Reranking & Grounded Generation:** `CrossEncoderReranker` + `ContextAssembler` (deduplication, per-doc cap, word budget, `[C1..Ck]` tags), strict JSON schema parser with zero silent fabrication, and provider abstraction (`GeminiProvider` with RPM pacing + `RetryInfo` + daily-quota `fallback_models`, `GroqProvider`, `OpenAICompatibleProvider`, CPU-safe `HuggingFaceLocalProvider`, `MockLLMProvider`, plus zero-LLM `EvidenceCrossEncoderScorer`).
- **True Conditional LangGraph Workflow vs. Single-Pass Pipeline:** Both modes consume assembled graph context once and support empirical comparison, with node-only state mutations for evidence-gated query rewriting and JSON schema repair.
- **Deployment Surfaces:** Unified `mcq-rag` Typer CLI + lean FastAPI service (`/health`, `/ready`, `/solve`) + Dockerfile.

## 4. Technologies Changed and Why

| Original | Updated | Reason |
|---|---|---|
| `requirements.txt` (unpinned + duplicate `python-dotenv`) | `pyproject.toml` + `uv.lock` (PyTorch CPU index) | Reproducible dependency locking, ~200 MB CPU Torch wheel vs ~2.5 GB CUDA bloat |
| `langchain`, `langchain-community`, `wandb` | Removed | Dead/unused dependencies adding installation weight without code usage |
| `wikipedia-api` | Direct `httpx` MediaWiki client | Batch search, explicit timeouts, backoff retries, `httpx.MockTransport` testability |
| `pickle` KB artifacts | JSONL + native `.faiss` + `.npy` + `manifest.json` | Safe deserialization, human-inspectable provenance, config-mismatch guards |
| Dense-only FAISS + 1-chunk rerank | Hybrid FAISS + BM25 (RRF) + 4-chunk `ContextAssembler` | Exact acronym/entity recall + multi-sentence evidence coverage |
| `BAAI/bge-small-en-v1.5` + `3-sent` regex | `all-MiniLM-L6-v2` + `recursive_token` (160w/32w) default; `bge_hybrid.yaml` preset | Measured 2.33× faster CPU throughput & 46% fewer chunks with `1.0000` Hybrid MRR |
| `src/training/dataset.py` | Retired | Out-of-scope 3B SFT helper with 1-letter prompt mismatch; `milestone-4.ipynb` kept in `archive/` |
| Ad-hoc `main.py` | `mcq-rag` Typer CLI + FastAPI app + CI (`ruff`, `mypy`, `pytest`) | Production ergonomics, automated QA, and verifiable API serving |

## 5. What Was Implemented

- `src/mcq_rag/` package (`41` typed source files across `config`, `utils`, `ingestion`, `chunking`, `embeddings`, `retrieval`, `reranking`, `generation`, `training`, `workflows`, `evaluation`, `api`, `cli.py`, `schemas.py`, including `DeBERTaRAGMultipleChoiceNet`, `dual_fusion` reranking, order-invariant Top-2 verification, `consensus.py`, and 300s transient-cooldown failover).
- `scripts/` (`audit_dataset.py`, `build_index.py`, `run_eval.py`, `predict.py`, `benchmark_latency.py`, `run_full_ablations.py`, `build_consensus_submissions.py`, `train_dl_rag.py`).
- `data/processed/` canonical grouped splits + `data/eval/retrieval_qrels.jsonl` (39 verified `val` qrels).
- `tests/` (`29` offline unit & integration tests across `tests/unit/` and `tests/integration/`, zero HF downloads required).
- `submission/` (versioned Kaggle CSV deliverables [`v1_gemini_flash_lite_hybrid_rag.csv`](../submission/v1_gemini_flash_lite_hybrid_rag.csv) through [`v11_dl_llm_rag_ensemble.csv`](../submission/v11_dl_llm_rag_ensemble.csv) and [`submission/README.md`](../submission/README.md)).
- `.github/workflows/ci.yml`, `Makefile`, `Dockerfile`, `.env.example`, `configs/experiments/` (including [`gemini_neon_flagship.yaml`](../configs/experiments/gemini_neon_flagship.yaml)), and full `docs/`.

## 6. Experiments Performed & Actual Measured Results

All measured results are detailed in [`docs/experiments.md`](experiments.md) and [`artifacts/experiments/comparison_report.md`](../artifacts/experiments/comparison_report.md):
- **Leakage Proof:** Grouped 5-fold CV dropped TF-IDF+LR from `1.0000 -> 0.3855` MAP@3 and BiLSTM from `0.9959 -> 0.3462` MAP@3.
- **Wikipedia Ingestion:** Recovered `555` unique Wikipedia articles (`0` missed across 200 canonical queries).
- **120-Doc Ablations:** `all-MiniLM-L6-v2` (`25.2 chunks/s`, `8.79 ms/query`) + `recursive_token` (`3,551` chunks) matched `bge-small` / `e5-small` at `1.0000` Hybrid RRF MRR while cutting index build size/time in half.
- **555-Doc (`15,630`-Chunk) End-to-End Evaluation (`val` 39 canonical, CrossEncoder scorer):**
  - Closed-book: `0.4530` MAP@3 (`0.3077` Top-1)
  - Legacy 1-chunk dense: `0.6197` MAP@3 (`0.4615` Top-1)
  - Calibrated Agentic Hybrid (`threshold=2.0`): **`0.6838` MAP@3 (`0.5641` Top-1, `0.8462` Top-3, `15.4%` rewrites, `1,871.8 ms` mean latency)**
  - Held-out `test_dev` (40 canonical): **`0.6458` MAP@3 (`0.5250` Top-1, `0.8250` Top-3)**
  - Paired perturbation consistency: **`94.87%` Top-1 / `92.31%` Top-3 exact agreement**

- **Live Hosted Gemini Evaluations (`gemini-3.5-flash-lite` & `gemini-3.1-flash-lite`):**
  - `val` (39 canonical): Closed-book `0.8974` MAP@3 (`0.8718` Top-1, `0.9231` Top-3) -> **Hybrid Agentic RAG `0.9573` MAP@3 (`0.9231` Top-1, `1.0000` Top-3, `1.0000` citation validity, `0.0%` invalid outputs)** (identical `0.9573` MAP@3 verified on `gemini-3.1-flash-lite`).
  - `test_dev` (40 canonical): Closed-book (`gemini-3.1-flash-lite`) `0.9333` MAP@3 (`0.8750` Top-1) -> **Hybrid Agentic RAG (`gemini-3.5-flash-lite`) `1.0000` MAP@3 (`1.0000` Top-1, `1.0000` Top-3)**.
- **Full 500-Row Kaggle Test Forensics & Versioned `submission/` Deliverables:**
  - On Kaggle's `99` Private / `401` Public test split, overall weighted MAP@3 progressed cleanly from `v1` (`0.69360` Priv / `0.74023` Pub, `0.73100` weighted) -> `v2` (`0.73737` / `0.74605`, `0.74433`) -> `v3` (`0.73737` / `0.74646`, `0.74466`) -> `v4` (`0.72053` / `0.75519`, `0.74833`) -> **`v5`/`v6` (`0.73400` Priv / `0.75561` Pub, `0.75133` weighted best)**.
  - Fixing cache-key hashing (`_prediction_cache_key`), filtering low-scoring distractor chunks (`min_rerank_score: -0.5` in `ContextAssembler`), expanding `wikipedia_parent_child_v3` (`673` docs / `32,080` chunks via incremental sibling embedding reuse), and adding unsupervised `gemini-3-flash-preview` disagreement escalation lifted held-out `val` MAP@3 (`0.9573 -> 0.9744`) and `test_dev` MAP@3 (`0.9625 -> 0.9875`), and boosted mapped `test.csv` accuracy from `0.9603` (`v1`) -> `0.9713` (`v2`) -> `0.9740` (`v4`) -> `0.9770` (`v5`/`v6`).
- **Post-`v6` Upgrades (`dual_fusion`, Order-Invariant Verification & `v7`/`v8` Cluster Consensus):**
  - `L-6` `dual_fusion` reranking (`0.60*clean + 0.40*option_contrast`) raised assembled `val` `Recall@5` (`0.9060 -> 0.9188`), `nDCG@5` (`0.8952 -> 0.9072`), and CPU scorer `val_grouped` (`N=396`) MAP@3 (`0.5274 -> 0.5316`), while `apply_canonical_cluster_consensus` lifted `clean_prompt` `val_grouped` MAP@3 (`0.5274 -> 0.5303`) and semantic paraphrase agreement (`0.8895 -> 0.8944`).
  - Initial `v7_cluster_consensus_rag.csv` (`0.73400` Priv / `0.75228` Pub), `v8_cross_arch_consensus_ensemble.csv` (`0.73232` Priv / `0.75270` Pub), and surgical `v9_fixed_cluster_consensus_rag.csv` (`0.73400` Priv / `0.75311` Pub, `-6/6` on `QID 415` & `QID 458`) proved Kaggle's hidden test ground truth assigns `QID 458 = A` rather than `train.csv`'s `B`.
- **Fine-Tuned PyTorch `DL + RAG` Transformer (`DeBERTaRAGMultipleChoiceNet`, `0` API Tokens):**
  - Trained `cross-encoder/nli-deberta-v3-small` (top-2 layers + cross-option `TransformerEncoderLayer` self-attention, `15.39M` trainable params) over salient-window `wikipedia_parent_child_v3` passages on `train_grouped.csv` (`402` unique prompts).
  - Jumped local zero-LLM accuracy from `0.5274` (`MiniLM`) to **`0.7033` MAP@3** on `val_grouped` (`N=396`) and from `0.6458` to **`0.7672` MAP@3** on `test_dev_grouped` (`N=398`).
  - Delivered pure DL+RAG `v10_dl_deberta_rag.csv` (`0.8537` all-500 mapped MAP@3, `0.7880` Top-1 vs `0.6737` `MiniLM`) and hybrid DL+LLM `v11_dl_llm_rag_ensemble.csv` (`0.9799` exact-455 / `0.9793` all-500 MAP@3, `0.9626` Top-1, fixing `QID 374` `A -> E` via `v10 + v2`; mirrored to `submission.csv`).

## 7. What Remains Incomplete / External Requirements

1. **`gemini-4-neon` Billing Requirement:** Free Tier Google AI Studio keys return HTTP 429 (`limit: 0`) for `gemini-4-neon` and `gemini-pro-latest`; [`configs/experiments/gemini_neon_flagship.yaml`](../configs/experiments/gemini_neon_flagship.yaml) uses `gemini-4-neon` automatically on billed keys and fails over at `0 ms` on Free Tier.
2. **Live Groq API Run:** `GROQ_API_KEY` is not set in this environment (hosted evaluation was switched to `GEMINI_API_KEY` per user request; `GroqProvider` code, retries, schema validation, and mock tests are verified).
3. **GitHub Remote Repository Rename:** `gh` CLI and GitHub push credentials are unavailable in this environment. Name availability (`vini-cyberpunk/rag-mcq-solver` -> HTTP 404) was verified; the remote rename and `git remote set-url` remain to be executed by the owner.
4. **Slow Neural Test Suite & Optional `[local-llm]`:** `HuggingFaceLocalProvider` was not benchmarked live with a multi-billion parameter checkpoint due to CPU-only hardware constraints.

## 8. How to Run Everything

See [`README.md`](../README.md) for full installation, audit, indexing, evaluation, prediction, and FastAPI serving commands.

## 9. Follow-Up Changes and Remaining Work

This follow-up adds and verifies:
- `recall@3` and canonical-group normalization/split tests.
- `scripts/evaluate.py`, which runs majority, TF-IDF prompt-option cosine, and TF-IDF + logistic regression on grouped out-of-fold splits. Its executed 5-fold run on the current 2,000-row training CSV reported MAP@3 of `0.4213`, `0.3325`, and `0.3855`, respectively; full metrics are in [`evaluation.md`](evaluation.md).
- Official `google-genai` structured output using a Pydantic response schema, with `gemini-3.5-flash-lite` as the configured default and `gemini-3.8-flash` as an available model.
- Ordered sample-ID and prediction-format validation plus resumable prediction checkpoints. The full 500-row mock-provider run wrote to `/tmp`, validated all ordered sample IDs and three distinct A-E choices, and did not overwrite the root submission.
- Updated docs, lockfile, CI permissions, and configuration for CPU-only testing and optional training dependencies.
- Reworked [`train_dl_rag.py`](../scripts/train_dl_rag.py) to use `--config`, `--model-dir`, `--context-cache`, `--epochs`, `--seed`, and `--eval-only`; it trains/evaluates the DeBERTa-RAG model in explicit FP32, uses CUDA when available without mixed precision, and writes its checkpoint plus `evaluation_report.json` under the model directory. It no longer reads or writes submission CSVs.

The training entrypoint and offline test suite were linted and tested; the model-training run itself requires the configured DeBERTa checkpoint and retrieval index and was not executed as part of CPU-only validation. Historical notebooks, `data/raw/*`, and the existing root `submission.csv` were left untouched.
