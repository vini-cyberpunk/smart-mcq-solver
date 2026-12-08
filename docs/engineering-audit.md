# Engineering Audit Report

**Repository:** `dl-genai-project-26-t2` (target rename: `rag-mcq-solver`)  
**Audited Commit (`main`):** `683bff0`  
**Audit Scope:** All Python modules (`main.py`, `scripts/build_index.py`, `src/`), configuration (`configs/config.yaml`, `requirements.txt`, `.env.example`, `.gitignore`), notebooks (`notebooks/`), datasets (`data/raw/*.csv`), git history, and documentation (`README.md`, `LICENSE`).

---

## Executive Summary

The repository contains a working academic baseline for Kaggle's *Smart MCQ Solver Challenge* (2,000 training rows, 500 test rows) combining Wikipedia retrieval, `BAAI/bge-small-en-v1.5` embeddings, FAISS `IndexFlatIP`, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, and answer generation via Qwen2.5-3B-Instruct or Groq API inside a LangGraph `StateGraph`.

However, an independent code and data audit uncovered **critical correctness, evaluation, architectural, and operational defects**:

1. **Broken agentic orchestration:** LangGraph's computed context is never passed to generation, retrieval + reranking execute twice per question, and the output parser backfills 3 letters unconditionally so `confidence == 1.0` always—making the retry branch unreachable.
2. **Severe validation data leakage:** `data/raw/train.csv` contains **2,000 rows derived from 200 canonical questions** (plus synthetic prefix/suffix wrappers and synonym perturbations). The existing notebook deduplicated only on raw exact `prompt` strings (`2,000 -> 1,758` rows) and used ungrouped `train_test_split`, leaking near-identical copies of all canonical validation questions into training and producing illusory `1.0` F1 / `1.0` MAP@3 scores for TF-IDF + Logistic Regression and BiLSTM.
3. **Evaluation and parsing flaws:** `mAP3` in `src/utils/helpers.py` indexes into space-separated prediction strings (`pred[1]` reads `' '`), while `extract_top3` parses `[ABCDE]` characters out of arbitrary English words and silently manufactures fallback answers.
4. **Unreproducible score claims and broken fresh-clone execution:** `README.md` claims `0.754` MAP@3 without an artifact or validation script, claims LangChain orchestration despite zero `langchain` imports in `src/`, lacks `load_dotenv()` and directory creation, and breaks on CPU-only hardware when local LLM mode is enabled.

---

## Severity Definitions

- **Critical:** Breaks correctness, invalidates reported metrics, or crashes execution out-of-the-box.
- **High:** Causes major retrieval/generation quality loss, silent error masking, or severe latency/cost waste.
- **Medium:** Degrades maintainability, reproducibility, portability, or data provenance.
- **Low:** Documentation, hygiene, or minor ergonomics issue.

---

## Detailed Findings

### A. Agentic Graph, Orchestration & Generation Pipeline

#### 1. LangGraph confidence calculation makes retry branch unreachable (and retry loop is broken)
- **File & Function:** `src/graph/mcq_agent.py` (`MCQAgent._generate_node`, `_confidence_check`); `src/chains/rag_chain.py` (`RAGChain.predict`, `RAGChain.extract_top3`)
- **Severity:** Critical
- **Technical Explanation:** `RAGChain.predict()` always ends with `return self.extract_top3(generated)`. `extract_top3()` extracts `[ABCDE]` characters and unconditionally fills remaining slots from `["A", "B", "C", "D", "E"]` until `len(top3) == 3`. Consequently, `MCQAgent._generate_node()` computes `len(set(prediction.split())) / 3.0`, which is identically `1.0` for every possible input—even empty strings, timeouts, or model refusals. `_confidence_check()` (`state["confidence"] < 1.0 and state["retry_count"] < 2`) therefore never evaluates to `"retry"`. Furthermore, `_confidence_check()` attempts to mutate `state["retry_count"] += 1` inside a LangGraph conditional-edge router function; router functions in LangGraph only inspect state and return an edge key, so state mutations there do not persist. Even if `"retry"` executed, it loops back to `retrieve` with the unmodified deterministic query and `temperature=0`, yielding identical outputs.
- **Consequences:** The advertised "agentic retry loop" is completely dead code; invalid LLM responses are silently hidden behind `"A B C"` rather than triggering corrective query reformulation or abstention tracking.
- **Recommended Solution:** Replace arbitrary letter-count confidence with real retrieval-evidence assessment and schema-validated generation; make state updates only in nodes (never in conditional edge routers); ensure retries mutate query/retrieval parameters or remove the agent graph if single-pass retrieval suffices.

#### 2. Retrieval and reranking execute twice per agent invocation
- **File & Function:** `src/graph/mcq_agent.py` (`_retrieve_node`, `_rerank_node`, `_generate_node`); `src/chains/rag_chain.py` (`RAGChain.predict`, `RAGChain.get_best_context`)
- **Severity:** High
- **Technical Explanation:** `_retrieve_node` calls `self.retriever.retrieve(query, top_k=top_k)` and `_rerank_node` calls `self.reranker.get_best_context(...)`. Then `_generate_node` calls `self.rag_chain.predict(state["example"])`, passing only `example` without `state["context"]`. Inside `RAGChain.predict()`, line 80 invokes `self.get_best_context(example["prompt"])` (hardcoding `top_k=5`, ignoring `config["retrieval"]["top_k"]`), executing both FAISS embedding/search and CrossEncoder reranking a second time.
- **Consequences:** 2x query encoding latency, 2x FAISS search, 2x CrossEncoder forward passes per MCQ, and config drift when `top_k` is modified in `configs/config.yaml`.
- **Recommended Solution:** Decouple retrieval/reranking from generation so generation consumes pre-assembled context passed explicitly (and uses `config["retrieval"]["top_k"]` everywhere).

#### 3. Graph-computed `state["context"]` never reaches generation
- **File & Function:** `src/graph/mcq_agent.py` (`MCQAgent._rerank_node`, `MCQAgent._generate_node`)
- **Severity:** Critical
- **Technical Explanation:** `_rerank_node` writes `state["context"] = context`, but `_generate_node` calls `self.rag_chain.predict(state["example"])` without reading `state["context"]`. Any retrieval filtering, query rewriting, or multi-chunk aggregation performed inside the graph has zero effect on the prompt sent to the LLM.
- **Consequences:** Graph retrieval state is purely decorative; debugging or modifying graph nodes leaves generation unchanged.
- **Recommended Solution:** Refactor generation to accept structured `MCQQuestion` + `list[RetrievedChunk]` context explicitly, with unit tests asserting prompt provenance.

#### 4. Single-chunk context bottleneck discards top-k reranked evidence
- **File & Function:** `src/retrieval/reranker.py` (`Reranker.get_best_context`, lines 18–20); `src/chains/rag_chain.py` (`RAGChain.get_best_context`, lines 75–77); `src/training/dataset.py` (line 32)
- **Severity:** High
- **Technical Explanation:** Although FAISS retrieves `top_k=5` candidates and `CrossEncoder` scores all 5, `get_best_context()` returns only `ranked_chunks[0]` (at most 3 sentences). Moreover, retrieval queries only `example["prompt"]`, ignoring the domain terminology inside options `A`–`E`.
- **Consequences:** Questions requiring multi-sentence synthesis, cross-paragraph evidence, or disambiguation across options lose supporting facts present in ranks 2–5.
- **Recommended Solution:** Assemble top-$N$ reranked chunks within a token budget (with source titles, deduplication, and relevance threshold filtering), and support option-aware query formulation.

#### 5. Unsafe regex answer parsing, silent hallucinated backfill, and `max_new_tokens=10` truncation
- **File & Function:** `src/chains/rag_chain.py` (`RAGChain.extract_top3`, `RAGChain.predict`); `src/utils/helpers.py` (`extract_top3`); `configs/config.yaml` (`llm.max_new_tokens`)
- **Severity:** Critical
- **Technical Explanation:** `re.findall(r"[ABCDE]", text.upper())` matches letters inside arbitrary English words (e.g., `"Based on the context..."` extracts `B`, `A`, `E`, `D`, `C`). If fewer than 3 letters are found (or output is empty), it silently appends `["A", "B", "C", "D", "E"]`. Furthermore, `configs/config.yaml` sets `max_new_tokens: 10` alongside `groq_model: "openai/gpt-oss-20b"`. Reasoning or verbose chat models can spend the 10-token budget on reasoning/formatting preamble or return `message.content = None`, raising `AttributeError` on `.strip()` or producing empty strings that silently turn into `"A B C"`. Also `extract_top3` is duplicated verbatim in `src/chains/rag_chain.py` and `src/utils/helpers.py`.
- **Consequences:** Corrupted predictions, zero visibility into `invalid_output_rate`, inability to abstain when evidence is missing, and potential runtime crash on `None` response content.
- **Recommended Solution:** Enforce structured JSON output (via provider JSON mode / Pydantic schema validation with strict option-token parsing fallback), track parse failures and abstentions explicitly instead of silently inventing `"A B C"`, remove duplicate parser code, and raise token budget appropriately for structured output.

#### 6. Hardcoded local LLM settings crash or fail on CPU-only environments
- **File & Function:** `src/chains/rag_chain.py` (`RAGChain.__init__`, lines 23–28); `requirements.txt`
- **Severity:** High
- **Technical Explanation:** When `use_api: false`, `RAGChain` hardcodes `torch_dtype=torch.float16` and `device_map="auto"`—ignoring `config["llm"]["torch_dtype"]`. `device_map="auto"` requires `accelerate` (missing from `requirements.txt`), and `float16` causal LM inference on CPU is unsupported or numerically broken on standard x86 CPUs. In addition, `torch` and `transformers` are imported unconditionally at module top level even when `use_api: true`.
- **Consequences:** Heavy memory/startup overhead in API mode and crashes on CPU-only laptops (e.g., Intel i3 without CUDA).
- **Recommended Solution:** Introduce a clean `LLMClient` abstraction with lazy backend loading (Groq API, OpenAI-compatible/Ollama local server, optional HuggingFace local backend with CPU-safe `float32`/`bfloat16` handling, and deterministic mock backend for offline testing).

---

### B. Retrieval, Indexing & Ingestion Pipeline

#### 7. FAISS retriever crashes or returns wrong chunks on `-1` indices, invalid `top_k`, dimension mismatch, and repeated loading
- **File & Function:** `src/retrieval/retriever.py` (`FAISSRetriever.__init__`, `build_index`, `load_index`, `retrieve`)
- **Severity:** Critical
- **Technical Explanation:**
  1. When `top_k > self.index.ntotal` (or `ntotal == 0`), FAISS returns `-1` sentinel indices. `[self.kb_chunks[i] for i in indices[0]]` either indexes `self.kb_chunks[-1]` (silently returning the last corpus chunk as a bogus match) or raises `IndexError` on empty corpora.
  2. `top_k <= 0` or empty query strings are unvalidated.
  3. `embedding_dim=384` is hardcoded by default and never validated against `embeddings.shape[1]`.
  4. `embeddings` is not guaranteed contiguous `np.float32` (FAISS rejects `float64` or non-contiguous views).
  5. `build_index()` and `load_index()` are identical and neither calls `self.index.reset()`, so calling `load_index` twice appends duplicate vectors while overwriting `self.kb_chunks`, desynchronizing indices from chunks.
- **Consequences:** Silent wrong-chunk retrieval, crashes on small test corpora, and index corruption on reload.
- **Recommended Solution:** Clamp `effective_k = min(top_k, self.index.ntotal)`, filter `idx >= 0`, validate shape/dtype (`np.ascontiguousarray(embeddings, dtype=np.float32)`), reset or create fresh index instances, and persist/load native `.faiss` index alongside chunk metadata and manifest checksums.

#### 8. Ingestion loses all source metadata, ignores config limits, uses unsafe `pickle`, and swallows exceptions
- **File & Function:** `src/ingestion/loader.py` (`create_kb`, `chunk_kb`, `load_knowledge_base`, `load_kb_chunks`)
- **Severity:** High
- **Technical Explanation:**
  1. `create_kb()` builds `kb[page.title] = wiki_text_clean(page.text)` and then discards all page titles and metadata by returning `list(kb.values())`. Downstream chunks have no `doc_id`, `title`, `url`, `source`, or `chunk_id`.
  2. Line 99 hardcodes `list(results.pages.values())[:3]`, ignoring `wiki_config["results_limit"]`.
  3. Line 104 uses a bare `except Exception:` block without logging, retry/backoff, or rate-limit handling, silently converting transient network/API errors into missed queries.
  4. `wiki_text_clean()` and `clean_text()` destructively lowercase all text, erasing acronyms and proper nouns (`MOND`, `IL-10`, `CEERS-93316`, `CO` vs `Co`).
  5. Artifacts are serialized via `pickle`, which is unsafe for untrusted files and opaque to inspection.
- **Consequences:** Grounded citations are impossible, transient Wikipedia failures silently drop corpus coverage, and lowercase normalization harms entity disambiguation.
- **Recommended Solution:** Define typed `Document` and `Chunk` schemas preserving `doc_id`, `title`, `url`, `source`, `chunk_index`, and `char_span`; persist artifacts as JSONL + Parquet/Safetensors/NumPy + FAISS; implement exponential-backoff retries, per-query caching, and incremental checkpointing.

#### 9. Naive fixed 3-sentence chunking with regex bugs and zero overlap
- **File & Function:** `src/ingestion/loader.py` (`chunk_kb`, lines 62–70)
- **Severity:** High
- **Technical Explanation:** `re.split(r"(?<=[.!?])\s+", article.strip())` splits on abbreviations (`e.g.`, `i.e.`, `dr.`, `u.s.`, `fig.`) and initials. Grouping 3 sentences with 0 overlap creates extreme length variance (short 10-token stubs to >800-token chunks that silently exceed `BAAI/bge-small-en-v1.5` and `ms-marco-MiniLM-L-6-v2` 512-token windows) and breaks cross-sentence coreferences across boundaries.
- **Consequences:** Truncated embeddings, broken pronoun context at chunk edges, and unmeasured retrieval recall degradation.
- **Recommended Solution:** Implement configurable, comparable chunkers (sentence-window with overlap, token-aware recursive chunking, and parent-child retrieval) and benchmark them empirically.

#### 10. Index-building script fails on clean repo, lacks validation/checkpointing, and cannot run directly
- **File & Function:** `scripts/build_index.py` (lines 15–46)
- **Severity:** Critical
- **Technical Explanation:**
  1. `with open(config["data"]["knowledge_base_path"], "wb")` raises `FileNotFoundError` because `data/knowledge_base/` does not exist and `os.makedirs` is never called.
  2. `python scripts/build_index.py` fails with `ModuleNotFoundError: No module named 'src'` unless `PYTHONPATH=.` is manually passed, because there is no `pyproject.toml` or installed package.
  3. Line 21 loads and preprocesses `test` into an unused dead variable.
  4. There is no resume checkpointing during slow Wikipedia API ingestion and no manifest verifying whether cached embeddings match the current `embedding_model` or chunking settings.
- **Consequences:** Immediate crash on fresh setup; stale index mismatch when config parameters change.
- **Recommended Solution:** Package project cleanly via `pyproject.toml` (`uv`), auto-create parent directories, implement restart-safe ingestion cache + index build manifest (`corpus_hash`, `embedding_model`, `chunker_config`), and build/save the actual FAISS + BM25 indices.

#### 11. Retrieval ignores MCQ options (`A`–`E`), omits BGE query prefix, and lacks sparse/hybrid matching
- **File & Function:** `src/retrieval/embedder.py` (`Embedder.encode_query`); `src/retrieval/retriever.py`
- **Severity:** Medium
- **Technical Explanation:** Dense retrieval encodes only `example["prompt"]` without `BAAI/bge-small-en-v1.5`'s recommended asymmetric retrieval prefix or terms from options `A`–`E` (often the options contain the exact entity names or technical definitions needed to match passages). Pure dense retrieval also underperforms on rare identifiers (`CEERS-93316`, `IL-10`, ratios like `1:10,000`), where lexical BM25 excels.
- **Consequences:** Suboptimal retrieval recall on acronym/identifier-heavy STEM questions.
- **Recommended Solution:** Benchmark dense vs BM25 vs Hybrid RRF (dense + BM25), option-aware query construction, and BGE query prefix via retrieval metrics on a labeled validation set.

---

### C. Data Integrity, Evaluation & Experiment Provenance

#### 12. Severe duplicate/paraphrase data leakage invalidates TF-IDF (`1.0` MAP@3) and BiLSTM (`1.0` Val Acc) results
- **File & Function:** `notebooks/dl-23f3002456-notebook-t22026.ipynb` (cells 35–72); `src/utils/helpers.py` (`clean_prompt`)
- **Severity:** Critical
- **Technical Explanation:** Empirical analysis of `data/raw/train.csv` (2,000 rows) and `data/raw/test.csv` (500 rows) shows:
  - `train.csv` contains 1,758 unique raw `prompt` strings, **415** unique normalized prompts under existing `clean_prompt()`, and **only 200 canonical underlying questions** (cluster sizes 3–21, median 10; 0 mixed answer labels inside any cluster; maximum inter-cluster Jaccard similarity `0.3000`).
  - Synthetic augmentation applies 6 prefix wrappers (note: `"Which of the following is correct?"`, occurring 293 times in `train.csv`, is missing from `clean_prompt()`), 4 suffix wrappers, and synonym substitutions across prompts and options (e.g., `essential/important/significant`, `difference/variation/distinction/contrast`, `mechanism/structure/framework`).
  - Every `test.csv` row maps to one of those 200 clusters with minimum Jaccard `0.8400` (`200/200` clusters covered).
  - The notebook ran `train.drop_duplicates(subset="prompt", keep="first")` (`2,000 -> 1,758` rows) **before** `clean_prompt()`, leaving 279 normalized prompt groups (1,622 rows) duplicated across augmented variants, and then used ungrouped random `train_test_split`. Consequently, the validation set contained near-exact copies of training questions with identical option texts and identical answer letters. Furthermore, concatenating `prompt + A + B + C + D + E` as a 5-class text classifier learned question-identity-to-letter memorization rather than MCQ option comparison.
- **Consequences:** Reported validation scores (`1.0` F1 / `1.0` MAP@3 for TF-IDF+LR, `1.0` Val Acc for BiLSTM) are completely invalid estimates of generalization to unseen questions.
- **Recommended Solution:** Implement canonical question clustering + **GroupKFold / grouped train-val-test splits** keyed by canonical question ID so zero variants of a question cross split boundaries; track leaked vs grouped metrics explicitly.

#### 13. `mAP3` evaluation bug on string predictions and zero-division edge case
- **File & Function:** `src/utils/helpers.py` (`mAP3`, lines 51–60)
- **Severity:** Critical
- **Technical Explanation:** `RAGChain.predict()` and `MCQAgent.run()` return space-separated strings (e.g., `"B A C"`), whereas `mAP3(y_true, y_pred)` indexes `pred[0]`, `pred[1]`, `pred[2]` directly without splitting strings. Passing `["B A C"]` causes `pred[1]` to compare against `" "` (whitespace), silently mis-scoring every rank-2 prediction as wrong and rank-3 against the 2nd letter. Also, `len(y_true) == 0` causes `ZeroDivisionError`, and duplicate letters inside `pred` are not rejected.
- **Consequences:** Silent miscalculation if `mAP3` is called directly on pipeline outputs.
- **Recommended Solution:** Build a unified, strictly typed evaluation suite supporting parsed ranked option tuples, validating uniqueness, computing MAP@3, Top-1, Top-3, MRR, invalid-output rate, abstention rate, and retrieval metrics (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`, `HitRate@K`).

#### 14. Unreproducible `0.754` MAP@3 claim and test-set KB contamination in notebook
- **File & Function:** `README.md` (lines 3, 74); `notebooks/rag-llm.ipynb` (cells 32–42); `notebooks/dl-23f3002456-notebook-t22026.ipynb` (cell 72)
- **Severity:** High
- **Technical Explanation:** `notebooks/rag-llm.ipynb` cell 32 explicitly records `Agentic RAG v1 (train KB only)` as **Public MAP@3 = `0.67248`**, **Private MAP@3 = `0.72222`**. Cells 33–42 later expanded the KB using `test_ds` prompts (`514` test articles -> `688` combined articles, `62,918` chunks) and generated a new `submission.csv` (`eaaf726`), without printing any evaluation score. Meanwhile, `0.754` appears in `README.md` (written earlier on `2026-08-20 09:55`) and as a commented-out line `# run.summary["public_lb"] = 0.754` in `dl-23f3002456-notebook-t22026.ipynb` (`2026-07-26`). There is no experiment config, local validation split score, or saved run artifact reproducing `0.754`.
- **Consequences:** Headline benchmark claim cannot be independently audited, verified, or compared fairly against architectural changes.
- **Recommended Solution:** Archive historical Kaggle LB numbers with explicit provenance disclaimers; establish local experiment tracking (`artifacts/experiments/`) recording dataset version, canonical split ID, config hash, retrieval metrics, answer metrics, latency, token usage, and hardware specs.

#### 15. Fine-tuning dataset builder has objective mismatch and unisolated retrieval
- **File & Function:** `src/training/dataset.py` (`build_rag_sft_examples`, lines 4–71)
- **Severity:** Medium
- **Technical Explanation:** `build_rag_sft_examples()` duplicates prompt formatting rather than sharing prompt templates, instructs the SFT target to `"Return ONLY the correct option letter."` while inference requests `"Return the THREE most likely options..."`, and retrieves from a shared KB without split/leakage boundaries.
- **Consequences:** Training-inference prompt mismatch and potential retrieval leakage if used for fine-tuning.
- **Recommended Solution:** Keep prompt construction centralized and clearly mark/align any SFT utilities with the active MCQ ranking schema (or drop unused training scaffolding if out of scope).

---

### D. Configuration, Dependencies, Documentation & Software Engineering

#### 16. Broken `.env` / environment handling and dependency hygiene issues
- **File & Function:** `.env.example`, `requirements.txt`, `main.py`, `src/chains/rag_chain.py`
- **Severity:** High
- **Technical Explanation:**
  1. `python-dotenv` is listed twice in `requirements.txt` (lines 15 and 27), yet `load_dotenv()` is never called anywhere in the codebase.
  2. `.env.example` specifies `HUGGINGFACE_TOKEN` (HF Hub expects `HF_TOKEN`) and `WANDB_API_KEY`, omitting `GROQ_API_KEY` even though `configs/config.yaml` defaults to `use_api: true`.
  3. `requirements.txt` claims `langchain` and `langchain-community` (neither is imported anywhere in `src/`), omits `accelerate` (needed by `device_map="auto"`), and mixes unpinned ML libraries with pinned HTTP transitive deps.
- **Consequences:** `GROQ_API_KEY` placed in `.env` fails silently (`Groq(api_key=None)`), bloated installs, and missing runtime dependency in local HF mode.
- **Recommended Solution:** Migrate to `pyproject.toml` + `uv.lock` with optional dependency groups (`[local-llm]`, `[dev]`), remove unused dependencies (`langchain`, `wandb` unless actively used), call `load_dotenv()` cleanly via Pydantic `BaseSettings`, and validate API credentials upfront with actionable errors.

#### 17. Documentation vs active configuration contradictions
- **File & Function:** `README.md`, `configs/config.yaml`
- **Severity:** Medium
- **Technical Explanation:** `README.md` describes local `Qwen2.5-3B-Instruct`, `LangChain — RAG chain orchestration`, placeholder clone URL `yourusername/dl-genai-project-26-t2`, and `data/processed/` (which does not exist), whereas `configs/config.yaml` activates `use_api: true` with `openai/gpt-oss-20b` on Groq and uses zero LangChain primitives.
- **Consequences:** Confuses reviewers, recruiters, and contributors trying to run or understand the project.
- **Recommended Solution:** Align `README.md`, `docs/`, and configs strictly with verified code, and clearly separate historical baseline notes from the current reproducible pipeline.

#### 18. Stale/buggy notebooks and lack of engineering hygiene (tests, typing, linting, CI)
- **File & Function:** `notebooks/archive/milestone-*.ipynb`, `notebooks/dl-23f3002456-notebook-t22026.ipynb`, `notebooks/rag-llm.ipynb`, project root
- **Severity:** Medium
- **Technical Explanation:**
  - `milestone-3.ipynb` cell 16 has `NameError` (`row['prompt']` instead of `row_42['prompt']`) and cell 28 checks answer text against a KB constructed exclusively from correct answers.
  - `milestone-5.ipynb` computes ensemble probabilities over **untrained, randomly initialized** `AutoModelForSequenceClassification` classifier heads on `deberta-v3-small` and `roberta-base`.
  - `rag-llm.ipynb` cell 29 halted mid-run (`KeyboardInterrupt` at 200/500) before cell 33 rebuilt everything.
  - The repository has zero automated tests, zero type annotations enforcement (`mypy`), zero linter (`ruff`), zero CI workflow, and no `data/README.md` clarifying dataset provenance vs code GPLv3 `LICENSE`.
- **Consequences:** Unverified regressions on every edit and poor engineering reproducibility.
- **Recommended Solution:** Organize notebooks cleanly into `notebooks/archive/`, `notebooks/exploration/`, and `notebooks/experiments/`; add `pytest` unit + offline integration suite, `ruff`, `mypy`, GitHub Actions CI, and `data/README.md`.

---

## Audit Summary Matrix

| # | Area | Severity | Root Cause | Fix Target |
|---|---|---|---|---|
| 1 | Agent retry loop | Critical | Unconditional 3-letter backfill + router state mutation | Explicit evidence/schema check + non-mutating router |
| 2 | Double retrieval/rerank | High | `RAGChain.predict` ignores graph `state["context"]` | Single-pass pipeline or stateful context handoff |
| 3 | Dead graph context | Critical | `_generate_node` doesn't pass `state["context"]` | Typed context flow from retrieval to generation |
| 4 | Single-chunk bottleneck | High | `get_best_context` returns `ranked_chunks[0]` | Multi-chunk token-budgeted context assembly |
| 5 | Unsafe parsing & token cap | Critical | `[ABCDE]` scans English words + `max_new_tokens=10` | Structured JSON schema + explicit invalid/abstain rates |
| 6 | Local LLM CPU breakage | High | Hardcoded `float16` + `device_map="auto"` | Backend abstraction with CPU-safe & offline modes |
| 7 | FAISS index bugs | Critical | `-1` index reads `kb_chunks[-1]` + no reset on reload | Safe clamping, dtype validation, persisted `.faiss` index |
| 8 | Ingestion metadata loss | High | `list(kb.values())` drops titles; bare `except`; lowercasing | `Document`/`Chunk` schemas, JSONL, backoff, case preservation |
| 9 | Naive chunking | High | Fixed 3-sentence regex split, 0 overlap | Overlap + recursive/token + parent-child benchmarking |
| 10 | Index builder crashes | Critical | Missing `mkdir`, no `pyproject.toml`, no checkpoints | Packaged CLI, auto-mkdir, incremental cache, manifest |
| 11 | Retrieval blind spots | Medium | Ignores options `A`–`E`, no BGE prefix, dense-only | Hybrid (BM25 + Dense + RRF) & option-aware queries |
| 12 | Data split leakage | Critical | Ungrouped split across 200 duplicated clusters | Canonical clustering + grouped CV/splits |
| 13 | `mAP3` string bug | Critical | Indexes `"B A C"[1] == " "` instead of splitting | Unified metrics module + strict unit tests |
| 14 | `0.754` provenance gap | High | No local validation or matching experiment config | Reproducible experiment tracker + comparison reports |
| 15 | SFT builder mismatch | Medium | 1-letter prompt vs 3-letter inference + unsplit KB | Aligned prompt templates / documented training separation |
| 16 | Env & dependency rot | High | Duplicate `python-dotenv`, no `load_dotenv()`, missing `GROQ_API_KEY` | `pyproject.toml` + `uv.lock` + Pydantic `Settings` |
| 17 | Docs/config mismatch | Medium | README describes Qwen/LangChain; config runs Groq | Rewritten README + ADRs + `docs/` |
| 18 | Missing QA/CI/data docs | Medium | Zero tests, lint, type checks, or data provenance | `pytest`, `ruff`, `mypy`, CI, `data/README.md` |
