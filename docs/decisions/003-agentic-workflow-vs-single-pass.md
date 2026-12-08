# ADR-003: Single-Pass RAG Pipeline vs. Conditional LangGraph Workflow

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The legacy `MCQAgent` wrapped a LangGraph `StateGraph` around `RAGChain`, yet its retry loop was unreachable (`confidence == 1.0` always), its state router mutated `retry_count` illegally, its `context` never reached generation, and it ran retrieval + reranking twice. Retaining an agent graph purely for appearances adds complexity without value unless conditional execution solves real failure modes.

## Decision

Support **both** a clean deterministic **Single-Pass Pipeline (`SinglePassRAGPipeline`)** and an explicit **Conditional Agentic Workflow (`AgenticMCQWorkflow`, implemented with LangGraph `StateGraph`)**, and benchmark both head-to-head:

1. **Single-Pass Pipeline (`single_pass`):**
   `normalize_query -> hybrid_retrieve -> rerank -> assemble_context -> generate -> parse_and_verify`
   Minimal latency, predictable token cost, zero redundant calls.
2. **Conditional Agentic Workflow (`agentic`):**
   Stateful LangGraph `StateGraph` where every conditional branch performs real corrective work:
   - `normalize` -> `retrieve` -> `rerank` -> `assess_evidence`
   - **Conditional Edge 1 (Evidence Gate):** If top CrossEncoder score < $\tau_{\text{evidence}}$ or lexical overlap is weak, and `rewrite_attempts < max_rewrites`, route to `rewrite_query` (strips syntactic scaffolding, extracts salient entities + option contrast keywords, optionally widens `top_k`), then re-retrieve.
   - `generate` -> `verify`
   - **Conditional Edge 2 (Output Repair Gate):** If JSON schema validation or citation check fails and `repair_attempts < max_repairs`, route to `repair_output` (or regenerate with strict repair instruction), else finalize with explicit `is_valid` / `abstained` flags.
   - All loop counters (`rewrite_attempts`, `repair_attempts`) are mutated exclusively inside graph nodes, never inside conditional edge router predicates.

## Consequences

- Eliminates double retrieval/reranking and dead state variables.
- Allows empirical latency-vs-accuracy comparison between single-pass and conditional agentic execution rather than assuming agents are always superior.
