# System Architecture — `rag-mcq-solver`

> **Title:** Evaluation-Driven Retrieval-Augmented Generation for Multiple-Choice Question Answering

## 1. Design Principles

1. **Leak-Free Grounded Evaluation First:** Every modeling and retrieval choice is validated on canonically deduplicated, grouped splits and verified retrieval qrels (`data/eval/`).
2. **CPU-Portable & Offline-Testable:** Designed to build indices, evaluate retrieval, run unit/integration tests, and serve requests cleanly on a modest CPU-only Linux laptop (Intel i3, 14 GB RAM) while supporting hosted LLM inference (Gemini / Groq / OpenAI-compatible) or local servers (Ollama).
3. **Provenance & Observability:** Documents, chunks, citations, token counts, invalid outputs, abstentions, and latencies are tracked end-to-end with typed Pydantic schemas.
4. **Justified Complexity:** Compare single-pass Hybrid RAG against conditional LangGraph agentic workflows empirically rather than adding agents reflexively.

---

## 2. High-Level Architecture

```mermaid
flowchart LR
    Q["Raw MCQ Input<br/>(prompt + options A-E)"] --> N["Query Normalizer<br/>(strip wrappers, extract contrast terms)"]
    N --> H["Hybrid Retriever"]
    subgraph Retrieval["Two-Stage Hybrid Retrieval"]
        D["FAISS Dense Index<br/>(BGE / E5 / MiniLM)"] --> RRF["Reciprocal Rank Fusion<br/>(k0=60)"]
        S["BM25Okapi Sparse Index<br/>(exact acronyms & terms)"] --> RRF
    end
    H --> Retrieval
    RRF --> RR["CrossEncoder Reranker<br/>(L-6 clean / dual_fusion 0.60+0.40)"]
    RR --> AG{"Evidence Gate<br/>(Agentic Mode)"}
    AG -- "low score & retries left" --> RW["Query Rewriter<br/>(keywords + option contrast)"]
    RW --> H
    AG -- "sufficient or max retries" --> CA["Context Assembler<br/>(dedup, -0.5 floor, [C1..Ck] tags)"]
    CA --> GEN["Grounded Generator / Scorer<br/>(Gemini / Groq / OpenAI-Compat / HF / CrossEncoder)"]
    GEN --> PV["Schema & Citation Verifier"]
    PV -- "invalid JSON & repair left" --> GEN
    PV -- "ambiguous / Jaccard>=0.90" --> V2["Order-Invariant Top-2 Verifier"]
    V2 --> OUT["Structured Result<br/>(top3, citations, verified, latency)"]
    PV -- "verified" --> OUT
```

---

## 3. Module Architecture (`src/mcq_rag/`)

| Package | Responsibility | Key Components |
|---|---|---|
| `schemas.py` | Core data contracts | `MCQQuestion`, `Document`, `Chunk`, `RetrievedChunk`, `IndexManifest`, `MCQPrediction` |
| `config/` | Typed config & `.env` loading | `AppConfig`, `EnvSettings`, `load_config` (YAML + env merging) |
| `utils/` | Text, seeding, logging | `strip_prompt_wrappers`, `canonical_signature_tokens`, `configure_logging`, `set_global_seed` |
| `ingestion/` | Dataset splitting & Wikipedia ingestion | `assign_canonical_clusters`, `assign_grouped_folds`, `write_processed_splits`, `WikipediaIngestor` |
| `chunking/` | Pluggable document splitters | `LegacySentenceChunker`, `SentenceWindowChunker`, `RecursiveTokenChunker`, `ParentChildChunker` |
| `embeddings/` | Dense embedding backends | `SentenceTransformerEmbedder`, `HashingEmbedder` (offline test backend) |
| `retrieval/` | Vector, lexical, and fusion search | `FAISSRetriever`, `BM25Retriever`, `HybridRetriever`, `IndexStore` (manifest, atomic load, incremental sibling chunk embedding reuse) |
| `reranking/` | Precision reranking & context building | `CrossEncoderReranker` (`clean_prompt` or `dual_fusion` 0.60/0.40), `NoOpReranker`, `ContextAssembler` (`min_rerank_score` filter + `use_parent_text` promotion) |
| `generation/` | Prompting, parsing, LLM & scoring backends | `GoogleGenAIProvider` (official `google-genai` SDK + Pydantic response schema), `GroqProvider`, `OpenAICompatibleProvider`, optional `HuggingFaceLocalProvider`, explicit `MockLLMProvider`, and `EvidenceCrossEncoderScorer`; rationale-first JSON + `parse_mcq_output` |
| `workflows/` | Pipeline orchestration & consensus | `SinglePassRAGPipeline`, `AgenticMCQWorkflow` (LangGraph `StateGraph` with `_verify_node`), `apply_canonical_cluster_consensus` (`consensus.py`) |
| `training/` | Deep learning + RAG training & scoring | `DeBERTaRAGMultipleChoiceNet` (`cross-encoder/nli-deberta-v3-small` + cross-option Transformer self-attention), `salient_evidence_window`, `RAGContextCache`, `train_deberta_rag` |
| `evaluation/` | Metrics, baselines, RAG eval, tracking | `compute_mcq_metrics` (including `recall@3`), grouped OOF baselines, `compute_retrieval_metrics`, `evaluate_rag_groundedness`, `ExperimentTracker` |
| `api/` | Lean HTTP inference service | FastAPI `/health`, `/ready`, `/solve` endpoints |
| `cli.py` | Developer & user CLI | `mcq-rag` (`audit-data`, `build-index`, `evaluate`, `predict`, `serve`); prediction checkpoints resume and final rows are validated against the ordered sample IDs |

---

## 4. Artifact & Persistence Layout

Instead of unvalidated `pickle` blobs, persisted indices in `data/knowledge_base/<index_name>/` store:
- `documents.jsonl` — Cleaned Wikipedia articles with `doc_id`, `title`, `url`, `origin_queries`, `fetched_at`.
- `chunks.jsonl` — Chunk records with `chunk_id`, `doc_id`, `title`, `url`, `text`, optional `parent_text`.
- `faiss.index` — Native FAISS `IndexFlatIP` binary index.
- `embeddings.npy` — Contiguous `float32` L2-normalized embedding matrix (`(N, D)`).
- `bm25_corpus.json` — Serialized tokenized sparse corpus metadata rebuilt cleanly into `BM25Okapi`.
- `manifest.json` — SHA-256 corpus checksum, `embedding_model`, `embedding_dim`, `chunker_strategy`, `chunker_params`, `num_documents`, `num_chunks`, and build timestamp. Loading validates manifest consistency before serving queries.

Prediction checkpoints are append-only JSONL records under `artifacts/cache/` by default (or a user-selected `--cache-path`). Completed rows can be reused after interruption; invalid cached top-3 values are not accepted. The output writer checks that the generated ordered IDs exactly match `sample_submission.csv` and that every prediction contains three distinct letters from A-E before it writes a submission.

The official Gemini backend is selected by `build_llm_provider` for `provider: gemini` and lazily imports `google-genai` when constructing a real client. Its structured response is validated against a Pydantic schema with exactly three distinct choices. `--provider mock` is an explicit offline testing mode and does not require an index or API credentials.

---

## 5. Failure Modes & Mitigations

| Failure Mode | Mitigation |
|---|---|
| Stale cache after config change | `IndexStore` validates `manifest.json` against active embedding/chunker settings and reuses sibling chunk vectors strictly by `(chunk_id, sha1(text))`; `_prediction_cache_key` hashes chunking, reranking, thinking, and prompt schema fields |
| Wikipedia rate limit / crash mid-build | Per-query JSONL cache (`wiki_cache.jsonl`) + exponential backoff; restart resumes seamlessly |
| `top_k > ntotal` or empty FAISS index | `FAISSRetriever` clamps `k = min(top_k, ntotal)`, filters `-1` indices, returns `[]` on empty index |
| LLM outputs prose or malformed JSON | Rationale-first JSON prompt ordering + balanced-brace/fenced `parse_mcq_output` extraction; records `invalid_output_rate` and triggers repair without silent fabrication in eval |
| LLM 429 / 503 / daily quota cap | `GeminiProvider` enforces a 61s sliding-window RPM guard, parses Google `RetryInfo` / `Retry-After`, applies dynamic `thinking_budget` (`MINIMAL`/`512`) inside the retry loop, fails over at `0 ms` on daily quota exhaustion (`_exhausted_models`), and applies a 300s transient cooldown + wave recovery across `fallback_models` |
| Paraphrase outlier / rank-1 vs 2 swaps | Order-invariant challenge-first falsification (`_verify_node` triggered on `score < verify_score_threshold`, low sufficiency, or `Jaccard(opt1, opt2) >= 0.90`) + unsupervised `apply_canonical_cluster_consensus` across option-aligned cluster realizations |
| Duplicate paraphrase data leakage | Canonical clustering + `GroupKFold` / grouped split enforcement |
