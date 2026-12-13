---
title: Smart MCQ Solver (Pure-Local RAG + 2-Family Ensemble)
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: gpl-3.0
---

# Smart MCQ Solver (Self-Hosted CPU Docker App: Live RAG + 2-Family Ensemble)

Self-hosted pure-local scientific multiple-choice solver running **100% on CPU (`16 GB` RAM host budget, zero paid APIs)** inside a hardened non-root Docker container on port `7860` (`sdk: docker` compatible if hosted on HF Spaces PRO, or run free locally via Docker):

1. **Live Hybrid Wikipedia RAG:** Public MediaWiki search and full-article extract retrieval with non-truncating scientific entity queries, `U+2011` normalization, Greek/math symbol preservation, `~200`-word overlapping chunking (`40` overlap), and `BM25Okapi` + IDF salience ranking (`Top-5 [C1..C5]` citations).
2. **CoMatch `DeBERTa-v3-large` (Dynamic INT8):** Loads `comatch_deberta_v3_large_v4/fold_0/best_delta.pt` from [`vini-cyberpunk/smart-mcq-comatch-deberta-v3`](https://huggingface.co/vini-cyberpunk/smart-mcq-comatch-deberta-v3) over `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` and quantizes `nn.Linear` layers with `torch.ao.quantization.quantize_dynamic`.
3. **Frozen `Gemma-4-E4B-it` (`GGUF Q4_0`, `4.59 GB`):** Loads `gemma-4-E4B-it-Q4_0.gguf` from [`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) via `llama-cpp-python` (`n_ctx=2048`, `n_threads=2`, `logits_all=False`, `verbose=False`) using single-token `[A..E]` logit extraction with thinking-channel suppression.
4. **Calibrated `v34c` Ensemble:** Combines per-row z-normalized logits (`T_deberta=0.394814`, `T_gemma4=0.448430`, simplex weights `0.349` + `0.651` = `1.000` from [smart-mcq-solver](https://github.com/vini-cyberpunk/smart-mcq-solver)) to produce Top-3 MAP@3 predictions (`0.9733` nested OOF MAP@3, `99.0%` Top-3 Recall).

## Run Locally with Docker

```bash
docker build -t smart-mcq-solver .
docker run --rm -p 7860:7860 -v "${HOME}/.cache/huggingface:/home/user/.cache/huggingface" smart-mcq-solver
```

Then open `http://localhost:7860` in your browser.
