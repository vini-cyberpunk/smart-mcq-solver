# ADR-001: Hybrid Retrieval (Dense FAISS + Sparse BM25) with Reciprocal Rank Fusion

- **Status:** Accepted
- **Date:** 2026-12-01

## Context

The original implementation relied exclusively on dense retrieval (`BAAI/bge-small-en-v1.5` over `faiss.IndexFlatIP`) querying only the lowercased question prompt. STEM multiple-choice questions in the dataset frequently hinge on exact entity identifiers (`CEERS-93316`), biological markers (`IL-10`, `Tr1`), ratios (`1:10,000`), and fine lexical distinctions across distractor options (e.g., `Redshifting` vs `Reddening` vs `Blueshifting`).

Dense bi-encoders compress passages into fixed 384-dimensional vectors, which can blur rare proper nouns, alphanumeric tokens, and subtle keyword matches. Furthermore, querying solely with the question prompt misses disambiguating terms present in the five options (`A`–`E`).

## Decision

1. **Adopt Hybrid Retrieval (`Dense + BM25`):** Combine `FAISS IndexFlatIP` dense retrieval with `BM25Okapi` sparse lexical retrieval.
2. **Fuse rankings via Reciprocal Rank Fusion (RRF):** Score candidate chunk $d$ as:
   $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{w_r}{k_0 + \text{rank}_r(d)}$$
   with default $k_0 = 60$, avoiding brittle score-scale normalization between inner-product cosine scores and unbounded BM25 logits.
3. **Preserve casing in lexical & document storage:** Stop destructively lowercasing corpus text at ingestion time so proper nouns and acronyms survive intact; apply case-folding only inside the BM25 tokenizer.
4. **Support option-aware query expansion:** Provide configurable query modes (`prompt_only` vs `option_contrast`, which appends non-boilerplate distinguishing terms from options `A`–`E`) and asymmetric BGE query instruction prefixing (`Represent this sentence for searching relevant passages: `).

## Alternatives Considered

- **Dense-only with larger embedding model (`bge-large-en-v1.5`):** Rejected as default due to 3x–10x slower CPU indexing/query latency on an Intel i3 without resolving exact rare-token misses.
- **Learned sparse retrieval (SPLADE):** Rejected due to higher CPU inference cost and additional model weight overhead compared to sub-2ms `BM25Okapi`.

## Consequences

- Requires maintaining both a `.faiss` index and a serialized BM25 corpus index (~low memory footprint for 50k–70k chunks).
- Enables direct ablation between Dense-only, BM25-only, and Hybrid RRF pipelines in `run_eval.py`.
