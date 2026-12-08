# Evaluation Methodology

## 1. Prompt Normalization and Canonical Grouping

The grouped evaluator uses two distinct operations; their counts should not be conflated:

1. **Prompt normalization:** repeatedly remove known synthetic prefix/suffix wrappers, collapse whitespace, and lowercase. On the current 2,000-row `data/raw/train.csv`, this produces 1,758 unique raw prompt strings and 252 unique stripped prompt strings.
2. **Canonical grouping:** construct alphanumeric-token sets from each normalized prompt plus its five options; connect rows with Jaccard similarity `>= 0.70` and use transitive union-find. The resulting audit reports 200 groups (cluster sizes 3–21; median 10) and zero mixed-label groups. Thus 252 exact normalized prompt strings and 200 prompt-plus-options similarity groups represent different things.

The reusable grouped split uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, with canonical groups as the unit. No canonical group crosses folds. The independent canonical train/val/test_dev files in `data/processed/` are a separate split protocol; grouped OOF evaluation scores all labeled rows exactly once across five validation folds. Unlabeled `data/raw/test.csv` is never used for metric calculation or model fitting.

## 2. Current Grouped OOF Baseline Run

Command executed:

```bash
uv run python scripts/evaluate.py --train data/raw/train.csv --output /tmp/dl-genai-grouped-oof.json
```

The run used all 2,000 labeled rows, five stratified canonical-group folds, and seed 42. Each vectorizer was fit only on its training fold; the majority prior was computed only from training-fold answers. Results printed by the command:

| Method | MAP@3 | Top-1 Accuracy | Recall@3 | MRR |
|---|---:|---:|---:|---:|
| Majority prior | 0.4213 | 0.2450 | 0.6590 | 0.4213 |
| Prompt-option TF-IDF cosine | 0.3325 | 0.1500 | 0.5790 | 0.3325 |
| TF-IDF + Logistic Regression | 0.3855 | 0.2235 | 0.6110 | 0.3855 |

For this task's single relevant answer, `Recall@3` equals `Top-3 Accuracy`; `MRR` equals MAP@3 because each question has only one relevant option. The evaluator reports retrieval diagnostics as not applicable for these closed-book methods. It does not claim RAG retrieval quality or Kaggle leaderboard performance.

The JSON report includes normalization and grouping metadata, the dataset audit, the fold count and seed, each baseline's metrics, and elapsed time. It is reproducible with `--train`, `--folds`, and `--seed`.

## 3. Historical Benchmark Provenance (`0.754` vs. Validated Runs)

- **Historical Kaggle Notebook Claims:**
  - `notebooks/exploration/dl-23f3002456-notebook-t22026.ipynb` reported `1.0` F1 / `1.0` MAP@3 for TF-IDF + Logistic Regression and `1.0000` Val Accuracy for BiLSTM. Controlled re-evaluation confirms those scores stemmed from ungrouped row splitting across duplicate question clusters.
  - `notebooks/experiments/rag-llm.ipynb` explicitly records `Agentic RAG v1 (train KB only)` scoring **0.67248 Public MAP@3** / **0.72222 Private MAP@3** on Kaggle. The `0.754` figure in the original `README.md` lacks an accompanying local validation run, config, or logged output cell in the repository and is preserved solely as an unverified historical leaderboard note.

## 4. Retrieval Evaluation Protocol

Retrieval is evaluated against `data/eval/retrieval_qrels.jsonl` (39 canonical validation questions with document-level Wikipedia ground truth verified by direct inspection of corpus passages):

- **Metrics:** `Recall@K`, `Precision@K`, `HitRate@K`, `nDCG@K` ($K \in \{1, 3, 5, 10, 15\}$), and `MRR`.
- **Deduplication Rule:** Ranked chunk outputs are deduplicated by `doc_id` preserving first-seen rank order so multiple chunks from the same article cannot artificially inflate `Precision@K` or `nDCG@K`.

## 5. Answer Ranking & Reliability Metrics

- **Primary Competition Metric (`MAP@3`):** For single-target five-option MCQ over unique top-3 predictions $(p_1, p_2, p_3)$:
  $$\text{MAP@3} = \frac{1}{N}\sum_{i=1}^{N} \sum_{r=1}^{3} \frac{\mathbb{I}[p_{i,r} = y_i]}{r}$$
- **Additional Metrics:** `Top-1 Accuracy`, `Top-3 Accuracy`, `Invalid Output Rate`, `Abstention Rate`, `Mean Citation Validity`, `Query Rewrite Rate`, `Mean/P50/P95 Latency (ms)`, `Token Consumption`, and `Estimated API Cost (USD)`.
- **No Silent Backfill Policy:** During evaluation, unparseable outputs receive `0.0` and increment `invalid_output_rate`. Deterministic 3-letter backfill (`format_top3(..., backfill_for_submission=True)`) is restricted strictly to final competition CSV export.

## 6. RAG Groundedness Evaluation & RAGAS Tradeoffs

`src/mcq_rag/evaluation/rag_eval.py` computes deterministic reference-free metrics:
- `faithfulness_lexical_support` — content-token support of the top-1 option + rationale inside assembled chunks.
- `context_relevance_coverage` — salient question term coverage in retrieved context.
- `answer_relevance_overlap` — overlap between question terms and top-ranked choice + rationale.
- `citation_groundedness` — fraction of `[Ck]` citations present in the supplied context.

**Why deterministic evaluators instead of RAGAS?** Standard RAGAS pipelines depend on external LLM judges, which add API cost, non-determinism, and judge bias, and cannot run offline on CPU hardware. Deterministic groundedness checks run reproducibly offline in milliseconds, though they capture surface lexical support rather than deep NLI paraphrase entailment.
