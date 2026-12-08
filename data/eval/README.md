# Verified Retrieval Relevance Annotations (`retrieval_qrels.jsonl`)

`retrieval_qrels.jsonl` contains verified document-level relevance annotations for all **39 canonical validation questions** (`split == "val"` in `data/processed/canonical_questions.jsonl`) against the 555-document Wikipedia corpus (`data/knowledge_base/documents_200_canonical.jsonl`).

## Verification Protocol

1. For each canonical validation question and its ground-truth option text, candidate Wikipedia documents were surfaced from the ingested corpus using BM25 + query-origin candidates.
2. Every candidate article's title and text excerpt was directly inspected against the question prompt and ground-truth answer to verify that the document contains the actual factual evidence supporting the correct option (e.g., `wiki_51503872` *Free neutron decay* stating `0.782343 MeV`, `wiki_28736` *Speed of light* covering Lunar Laser Ranging / Rømer's Io measurement, `wiki_60575040` *Decay technique* covering crystalline naphthalene carbocation neutralization).
3. Document IDs (`wiki_<pageid>`) match stable MediaWiki page IDs stored by `WikipediaIngestor`.

## Scope & Limitations

- Annotations are at **document granularity** (`relevant_doc_ids`) rather than chunk offsets, allowing fair comparison across different chunking strategies (`legacy_sentence`, `sentence_window`, `recursive_token`, `parent_child`) without biasing toward any single splitter.
- `compute_retrieval_metrics()` deduplicates retrieved `doc_id` lists preserving first-seen rank order so multiple chunks from the same article cannot inflate `Recall@K`, `Precision@K`, or `nDCG@K`.
