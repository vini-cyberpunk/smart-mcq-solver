# ADR-006: Pure-Local 4-Family Open-Weights Ensemble and Strictly Nested 5-Fold Calibration

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

Earlier iterations relied on hosted Gemini API inference (`gemini-3-flash-preview`, `gemini-3.5-flash-lite`), which encountered quota exhaustion (`limit: 0` on free-tier keys), HTTP 503 latency stalls (capturing only `236/500` cached predictions under `v7_dual_verified.yaml`), and reproducibility risk tied to closed external endpoints. Upgrading to the `v4` hybrid Wikipedia Parent-Child RAG cache (`artifacts/cache/rag_contexts_v4.jsonl`, `665` unique SHA-256 signatures, `100.0%` hit rate across `200/200` canonical train, `2,000/2,000` raw train, and `500/500` test rows with `0` questions having `< 3` chunks) created a stable local evidence layer across all model families.

When scaling local modeling across encoders and open-weights decoders, two empirical findings shaped model design:
1. Supervised 5-fold fine-tuning worked cleanly on compact NLI cross-encoders (`CoMatch DeBERTa-v3-large`: `0.9133 -> 0.9525` MAP@3, `0.850 -> 0.920` Top-1 / `+7.0 pp`; `CoMatch DeBERTa-v3-base`: `0.7958 -> 0.9200` MAP@3, `0.680 -> 0.860` Top-1 / `+18.0 pp`), whereas 5-fold QLoRA on `Qwen2.5-7B` degraded ranking and calibration (`0.9742 -> 0.9717` MAP@3, `0.950 -> 0.950` Top-1, z-normalized calibrated NLL `0.1490 -> 0.1710`).
2. Pairwise Top-1 agreement showed orthogonal errors between the fine-tuned NLI cross-encoder and instruction-tuned decoders (`0.890`–`0.900`), compared with high correlation between large sibling decoders (`0.990` between `Qwen3-14B` and `Phi-4-14B`). Meanwhile, raw decoder logits spanned wide scale ranges (`T_raw` from `0.595` to `4.694`), while CoMatch saved fold-averaged test logits (`test_logits_mean.npz`) in per-row z-normalized scale.

## Decision

1. **Standardize on four pure-local open-weights model families (`0` paid API dependencies):**
   - **NLI Cross-Encoder (`deberta_lg`):** 5-fold `CoMatchingOptionContrastNet` (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, scalar-mix + token co-matching + zero-init gates + self-distillation KL, `gate_lr=3e-3`).
   - **Compact Multimodal/Text Decoder (`gemma4_e4b`):** Frozen 4-bit zero-shot `google/gemma-4-E4B-it` with 2x Cyclic TTA (`0, 2`) and single-token `[A..E]` logit extraction.
   - **Reasoning Decoder (`qwen3_14b`):** Frozen 4-bit zero-shot `unsloth/Qwen3-14B-bnb-4bit` (`enable_thinking=False`) with 2x Cyclic TTA.
   - **Dense STEM Decoder (`phi4_14b`):** Frozen 4-bit zero-shot `microsoft/phi-4` with 2x Cyclic TTA.
2. **Keep large decoders frozen in zero-shot Cyclic TTA mode:** Reject QLoRA fine-tuning on decoders because it adds training variance without improving Top-1 accuracy or NLL over calibrated single-token zero-shot scoring.
3. **Apply per-row z-normalization followed by strictly nested 5-fold `L-BFGS-B` + `SLSQP` ensembling:** Inside each outer grouped fold (`assign_grouped_folds(..., n_splits=5, seed=42)`), row-normalize OOF and test logits (`z_normalize_logits`), fit per-model scalar temperatures via `L-BFGS-B` with exact analytical gradients on the training folds only, optimize non-negative simplex weights (`sum(w) = 1.0`) via `SLSQP` on calibrated log-probabilities, and evaluate strictly out-of-fold (`scripts/ensemble_oof.py`).
4. **Lock two deployment tiers:**
   - **Full-GPU Champion (`v34a`, 4-family):** Fold-mean simplex weights `Qwen3-14B = 0.464`, `DeBERTa-lg = 0.201`, `Phi-4-14B = 0.168`, `Gemma-4-E4B = 0.167` (sum = `1.000`), achieving `0.9867` OOF MAP@3, `0.0905` NLL, and `100.0%` (`200/200`) Top-3 Recall.
   - **Lightweight CPU Pair (`v34c`, 2-family):** `Gemma-4-E4B = 0.651` + `DeBERTa-lg = 0.349` (sum = `1.000`), achieving `0.9733` OOF MAP@3, `0.1583` NLL, and `99.0%` (`198/200`) Top-3 Recall.

## Consequences

- Eliminates external API quotas, failover drift, and non-reproducible caching from the training and inference stack.
- Zero-shot decoding plus `CoMatchingOptionContrastNet` achieves `100.0%` Top-3 Recall across all `200` canonical clusters while keeping nested calibration weights tight (`DeBERTa-lg` std `+/- 0.012`).
- Requires maintaining two runtime profiles: 4-bit multi-model GPU inference (`v34a`) vs 16 GB RAM CPU INT8/GGUF inference (`v34c`).
