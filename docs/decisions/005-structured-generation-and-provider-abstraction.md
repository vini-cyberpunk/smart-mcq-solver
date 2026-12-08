# ADR-005: Structured Output Validation, Provider Abstraction, and CPU Execution Backends

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The legacy `RAGChain` hardcoded `torch_dtype=torch.float16` + `device_map="auto"` (breaking CPU-only machines), coupled retrieval directly inside `predict()`, silently failed when `GROQ_API_KEY` was in `.env` (no `load_dotenv()`), capped generation at `max_new_tokens=10` (risking truncation/empty responses on reasoning models like `openai/gpt-oss-20b`), and used `re.findall(r"[ABCDE]", text.upper())` with silent `"A B C"` fallback.

## Decision

1. **Provider Abstraction (`LLMProvider` Protocol):**
   - `GroqProvider`: Retry with exponential backoff on rate limits/timeouts, explicit `GROQ_API_KEY` validation, latency & token usage tracking.
   - `OpenAICompatibleProvider`: Supports Ollama (`localhost:11434/v1`), vLLM, OpenRouter, or OpenAI endpoints via `httpx`.
   - `HuggingFaceLocalProvider`: Lazy imports (`torch`, `transformers`), CPU-safe `float32` fallback when CUDA is unavailable.
   - `MockLLMProvider`: Deterministic offline backend for CI and integration testing.
2. **Zero-LLM Grounded Option Scorer (`EvidenceCrossEncoderScorer`):**
   Scores `(context + prompt, option_text)` pairs for `A`–`E` using a CrossEncoder or BiEncoder, enabling fast, deterministic, zero-API-cost end-to-end RAG evaluation on CPU hardware alongside LLM generators.
3. **Strict Structured Output Parsing & Groundedness Verification:**
   - Request JSON output (`ranked_options`, `evidence_sufficient`, `cited_chunk_ids`, `rationale`).
   - Validate distinct option letters in `{A..E}` and check that `cited_chunk_ids` exist in the supplied context.
   - **Never silently manufacture `"A B C"` during evaluation.** Report exact `invalid_output_rate` and `abstention_rate`. Reserve Kaggle 3-letter backfill strictly for an explicit submission-export flag.

## Consequences

- Every test suite and CI check runs offline on an Intel i3 CPU in seconds.
- Production serving (FastAPI) and evaluation share identical validated schemas and telemetry.
