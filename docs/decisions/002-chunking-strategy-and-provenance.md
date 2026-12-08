# ADR-002: Chunking Strategy, Metadata Provenance, and Parent-Child Expansion

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The legacy `chunk_kb` implementation flattened Wikipedia articles into anonymous 3-sentence strings with regex splitting (`(?<=[.!?])\s+`), zero overlap, and no metadata (`doc_id`, `title`, `url`, `chunk_id`). That broke on abbreviations (`e.g.`, `dr.`), truncated chunks exceeding 512 encoder tokens, lost cross-sentence pronoun coreferences, and made source attribution impossible.

## Decision

1. **First-class `Document` and `Chunk` schemas:** Every chunk carries `chunk_id`, `doc_id`, `title`, `url`, `source`, `chunk_index`, `text`, optional `parent_id` / `parent_text`, and character/token counts. Artifacts persist as human-inspectable JSONL + JSON manifests rather than opaque `pickle` files.
2. **Implement and benchmark four explicit chunkers:**
   - `legacy_sentence`: 3-sentence 0-overlap baseline for controlled parity experiments.
   - `sentence_window`: Abbreviation-aware sentence segmentation with configurable window size, sentence overlap, and max-word cap (respecting encoder token ceilings).
   - `recursive_token`: Hierarchical paragraph/sentence/word recursive chunker with token-proxy length and overlap budgets.
   - `parent_child`: Indexes concise child chunks for sharp retrieval matching while storing a wider parent window (`parent_text`) for generation context.
3. **Defer embedding-based semantic chunking:** Semantic chunking requires embedding every sentence in the entire Wikipedia corpus (~200k+ sentences), imposing heavy CPU indexing overhead and threshold sensitivity without consistent empirical gains over well-tuned overlapping recursive/window chunking.

## Consequences

- Enables quantitative chunking ablations (`Recall@K`, `MRR`, `nDCG@K`, index size, and CPU build latency).
- Enables verified chunk-level citations (`[C1]`, `[C2]`) in generation and evaluation.
