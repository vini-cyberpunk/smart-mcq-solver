"""Regularized dual-family Cross-Encoder + statistical minimal-pair meta-ranker for 5-way MCQ."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from scipy.optimize import minimize
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from mcq_rag.ingestion.dataset import (
    assign_canonical_clusters,
    assign_grouped_folds,
    select_canonical_representatives,
)
from mcq_rag.preprocessing import MCQPreprocessingPipeline, PreprocessingConfig
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion, OptionLetter
from mcq_rag.training.cv_pipeline import (
    compute_oof_metrics,
    write_validated_submission,
    z_normalize_logits,
)
from mcq_rag.training.dl_rag import (
    RAGContextCache,
    _resolve_nli_indices,
    question_signature,
)
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import strip_prompt_wrappers, tokenize_lexical

logger = get_logger(__name__)

_POLARITY_TOKENS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "non",
        "neither",
        "without",
        "zero",
        "non-zero",
        "only",
        "increase",
        "increases",
        "increased",
        "decrease",
        "decreases",
        "decreased",
        "higher",
        "lower",
        "less",
        "more",
    }
)


class HybridTrainingConfig(BaseModel):
    """Configuration for regularized dual-family hybrid 5-fold MCQ training."""

    nli_backbone: str = "cross-encoder/nli-deberta-v3-base"
    rel_backbone: str | None = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    n_splits: int = Field(default=5, ge=2)
    seed: int = 42
    epochs: int = Field(default=2, ge=1)
    keep_last_n_layers: int = Field(default=4, ge=0)
    top_k_chunks: int = Field(default=3, ge=1)
    max_length: int = Field(default=512, ge=64)
    max_window_words: int = Field(default=240, ge=32)
    lr: float = Field(default=2e-5, gt=0.0)
    grad_accum_steps: int = Field(default=8, ge=1)
    label_smoothing: float = Field(default=0.05, ge=0.0, lt=0.5)
    l2_sp_weight: float = Field(default=1e-4, ge=0.0)
    ema_decay: float = Field(default=0.95, ge=0.0, lt=1.0)
    cluster_weight_power: float = Field(default=0.5, ge=0.0, le=2.0)
    balance_option_slots: bool = True
    deduplicate_clean_realizations: bool = True
    meta_reg_c: float = Field(default=0.25, gt=0.0)
    grad_checkpointing: bool = False


@dataclass
class RawContextIndex:
    """Binds raw pre-cleaning/pre-permutation cache hits by immutable question_id."""

    chunks_by_qid: dict[str, list[dict[str, Any]]]
    raw_sig_by_qid: dict[str, str]

    @classmethod
    def from_questions(
        cls,
        questions: Sequence[MCQQuestion],
        context_cache: RAGContextCache,
    ) -> RawContextIndex:
        """Capture cache hits BEFORE any text cleaning or option-slot permutation."""
        chunks_by_qid: dict[str, list[dict[str, Any]]] = {}
        raw_sig_by_qid: dict[str, str] = {}
        for q in questions:
            if q.question_id in chunks_by_qid:
                raise ValueError(
                    f"Duplicate question_id {q.question_id!r} inside single RawContextIndex split."
                )
            raw_sig_by_qid[q.question_id] = question_signature(q)
            chunks_by_qid[q.question_id] = context_cache.get(q) or []
        return cls(chunks_by_qid=chunks_by_qid, raw_sig_by_qid=raw_sig_by_qid)


def _compute_option_idf_weights(
    question: MCQQuestion,
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Compute intra-question option IDF weights for unigrams and bigrams."""
    opt_tokens = [tokenize_lexical(question.options[opt]) for opt in OPTION_LETTERS]
    df_uni: Counter[str] = Counter()
    df_bi: Counter[tuple[str, str]] = Counter()
    for toks in opt_tokens:
        for t in set(toks):
            df_uni[t] += 1
        for bg in set(zip(toks, toks[1:], strict=False)):
            df_bi[bg] += 1

    num_opts = float(len(OPTION_LETTERS))
    uni_w = {t: math.log((num_opts + 1.0) / (cnt + 0.5)) for t, cnt in df_uni.items()}
    bi_w = {bg: math.log((num_opts + 1.0) / (cnt + 0.5)) for bg, cnt in df_bi.items()}
    return uni_w, bi_w


def idf_salient_window(
    text: str,
    token_weights: Mapping[str, float],
    bigram_weights: Mapping[tuple[str, str], float],
    *,
    max_words: int = 240,
) -> str:
    """Extract evidence window maximizing IDF-weighted unigram + bigram coverage."""
    words = text.split()
    if len(words) <= max_words:
        return text

    best_idx = 0
    best_score = -1.0
    step = max(12, max_words // 6)
    for start in range(0, max(1, len(words) - max_words + 1), step):
        win_toks = tokenize_lexical(" ".join(words[start : start + max_words]))
        win_uni = set(win_toks)
        win_bi = set(zip(win_toks, win_toks[1:], strict=False))
        uni_score = sum(token_weights.get(t, 0.0) for t in win_uni)
        bi_score = sum(bigram_weights.get(bg, 0.0) for bg in win_bi)
        score = uni_score + 1.5 * bi_score
        if score > best_score:
            best_score = score
            best_idx = start
    return " ".join(words[best_idx : best_idx + max_words])


def select_idf_evidence_pairs(
    question: MCQQuestion,
    chunks: list[dict[str, Any]],
    *,
    top_k_chunks: int = 3,
    max_window_words: int = 240,
    is_nli: bool = True,
) -> tuple[list[tuple[str, str]], list[list[float]]]:
    """Build clean `(premise, hyp)` (or `(hyp, premise)` for relevance) pairs + rerank matrix."""
    clean_q = (question.clean_prompt or strip_prompt_wrappers(question.prompt)).strip()
    q_toks = set(tokenize_lexical(clean_q))
    uni_w, bi_w = _compute_option_idf_weights(question)

    def _hyp(opt: OptionLetter) -> str:
        return f"{clean_q} {question.options[opt].strip()}"

    if not chunks:
        empty_pairs = [
            ("", _hyp(opt)) if is_nli else (_hyp(opt), "")
            for opt in OPTION_LETTERS
            for _ in range(top_k_chunks)
        ]
        zero_rr = [[0.0] * top_k_chunks for _ in OPTION_LETTERS]
        return empty_pairs, zero_rr

    pairs: list[tuple[str, str]] = []
    rerank_matrix: list[list[float]] = []

    for opt in OPTION_LETTERS:
        hyp = _hyp(opt)
        opt_toks = tokenize_lexical(question.options[opt])
        opt_uni = set(opt_toks)
        opt_bi = set(zip(opt_toks, opt_toks[1:], strict=False))

        local_uni_w: dict[str, float] = {t: 0.4 for t in q_toks}
        for t in opt_uni:
            local_uni_w[t] = max(local_uni_w.get(t, 0.0), uni_w.get(t, 1.0))
        local_bi_w: dict[tuple[str, str], float] = {
            bg: bi_w.get(bg, 1.0) for bg in opt_bi
        }
        denom = max(1e-6, sum(local_uni_w.values()) + 1.5 * sum(local_bi_w.values()))

        scored_chunks: list[tuple[float, int, dict[str, Any]]] = []
        for idx, ch in enumerate(chunks):
            txt = str(ch.get("text") or "")
            ctoks = tokenize_lexical(f"{ch.get('title', '')} {txt}")
            c_uni = set(ctoks)
            c_bi = set(zip(ctoks, ctoks[1:], strict=False))
            overlap = sum(local_uni_w.get(t, 0.0) for t in c_uni) + 1.5 * sum(
                local_bi_w.get(bg, 0.0) for bg in c_bi
            )
            lex = overlap / denom
            base_rr = (
                float(ch["rerank_score"]) * 0.05 if ch.get("rerank_score") is not None else 0.0
            )
            priority = 100.0 if idx == 0 else (lex + base_rr)
            scored_chunks.append((priority, idx, ch))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        chosen = [item[2] for item in scored_chunks[:top_k_chunks]]
        while len(chosen) < top_k_chunks:
            chosen.append(chosen[0])

        opt_rr: list[float] = []
        for ch in chosen:
            win = idf_salient_window(
                str(ch.get("text") or ""),
                local_uni_w,
                local_bi_w,
                max_words=max_window_words,
            )
            premise = f"{ch.get('title', '')}: {win}".strip(": ")
            pairs.append((premise, hyp) if is_nli else (hyp, premise))
            opt_rr.append(
                float(ch["rerank_score"]) if ch.get("rerank_score") is not None else 0.0
            )
        rerank_matrix.append(opt_rr)

    return pairs, rerank_matrix


def _longest_contiguous_token_run(option_toks: Sequence[str], chunk_toks: Sequence[str]) -> float:
    if not option_toks or not chunk_toks:
        return 0.0
    m, n = len(option_toks), len(chunk_toks)
    prev = [0] * (n + 1)
    best = 0
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        tok_i = option_toks[i - 1]
        for j in range(1, n + 1):
            if tok_i == chunk_toks[j - 1]:
                val = prev[j - 1] + 1
                cur[j] = val
                if val > best:
                    best = val
        prev = cur
    return float(best) / float(m)


def extract_statistical_evidence_features(
    question: MCQQuestion,
    chunks: list[dict[str, Any]],
    *,
    top_k_chunks: int = 3,
) -> np.ndarray:
    """Extract 5 permutation-invariant minimal-pair evidence alignment features `[5, 5]`."""
    if not chunks:
        return np.zeros((len(OPTION_LETTERS), 5), dtype=np.float32)

    top_chunks = chunks[:top_k_chunks]
    rr_vals = [float(ch.get("rerank_score") or 0.0) for ch in top_chunks]
    rr_max = max(rr_vals)
    raw_weights = [math.exp(0.3 * (r - rr_max)) for r in rr_vals]
    w_sum = sum(raw_weights) or 1.0
    chunk_weights = [w / w_sum for w in raw_weights]

    chunk_toks_list = [
        tokenize_lexical(f"{ch.get('title', '')} {ch.get('text', '')}") for ch in top_chunks
    ]
    chunk_uni_sets = [set(ct) for ct in chunk_toks_list]
    chunk_bi_sets = [set(zip(ct, ct[1:], strict=False)) for ct in chunk_toks_list]

    ev_uni_w: dict[str, float] = {}
    ev_bi_w: dict[tuple[str, str], float] = {}
    for c_uni, c_bi, w in zip(chunk_uni_sets, chunk_bi_sets, chunk_weights, strict=True):
        for t in c_uni:
            ev_uni_w[t] = max(ev_uni_w.get(t, 0.0), w)
        for bg in c_bi:
            ev_bi_w[bg] = max(ev_bi_w.get(bg, 0.0), w)

    uni_idf, bi_idf = _compute_option_idf_weights(question)
    opt_toks_list = [tokenize_lexical(question.options[opt]) for opt in OPTION_LETTERS]
    df_uni: Counter[str] = Counter()
    for toks in opt_toks_list:
        for t in set(toks):
            df_uni[t] += 1

    feats = np.zeros((len(OPTION_LETTERS), 5), dtype=np.float32)
    c1_uni = chunk_uni_sets[0]
    ev_all_uni = set().union(*chunk_uni_sets)

    for idx, toks in enumerate(opt_toks_list):
        uni_set = set(toks)
        bi_set = set(zip(toks, toks[1:], strict=False))

        u_num = sum(uni_idf.get(t, 0.0) * ev_uni_w.get(t, 0.0) for t in uni_set)
        u_den = sum(uni_idf.get(t, 0.0) for t in uni_set) or 1.0
        idf_uni_recall = u_num / u_den

        b_num = sum(bi_idf.get(bg, 0.0) * ev_bi_w.get(bg, 0.0) for bg in bi_set)
        b_den = sum(bi_idf.get(bg, 0.0) for bg in bi_set) or 1.0
        idf_bi_recall = b_num / b_den

        max_span = max(_longest_contiguous_token_run(toks, ct) for ct in chunk_toks_list)

        rare_toks = {t for t in uni_set if df_uni[t] <= 2}
        c1_rare = (len(rare_toks & c1_uni) / len(rare_toks)) if rare_toks else 0.0

        pol_toks = uni_set & _POLARITY_TOKENS
        pol_align = (len(pol_toks & ev_all_uni) / len(pol_toks)) if pol_toks else 0.0

        feats[idx, 0] = float(idf_uni_recall)
        feats[idx, 1] = float(idf_bi_recall)
        feats[idx, 2] = float(max_span)
        feats[idx, 3] = float(c1_rare)
        feats[idx, 4] = float(pol_align)

    return feats


class RegularizedEvidenceMCNet(nn.Module):
    """Unified NLI/Relevance Cross-Encoder with retrieval-gated pooling and residual self-attn."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        hidden_size: int | None = None,
        interaction_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        cfg = getattr(backbone, "config", None)
        num_labels = int(getattr(cfg, "num_labels", 3))
        self.is_nli = num_labels >= 2
        if self.is_nli:
            self.contra_idx, self.entail_idx = _resolve_nli_indices(backbone)
        else:
            self.contra_idx, self.entail_idx = 0, 0

        in_dim = hidden_size or int(getattr(cfg, "hidden_size", 768))
        self.proj = nn.Sequential(
            nn.Linear(in_dim, interaction_dim),
            nn.GELU(),
            nn.LayerNorm(interaction_dim),
        )
        self.option_attention = nn.TransformerEncoderLayer(
            d_model=interaction_dim,
            nhead=num_heads,
            dim_feedforward=interaction_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.delta_head = nn.Linear(interaction_dim, 1)
        self.score_scale = nn.Parameter(torch.tensor(1.0))
        self.rr_gate = nn.Parameter(torch.tensor(0.1))
        self.res_gate = nn.Parameter(torch.tensor(0.0))

    def freeze_backbone_except_last_n(self, keep_last_n: int = 4) -> tuple[int, int]:
        """Freeze embeddings and lower encoder layers; unfreeze last N blocks + head."""
        total_layers = int(getattr(getattr(self.backbone, "config", None), "num_hidden_layers", 12))
        cutoff = max(0, total_layers - keep_last_n)
        keep_prefixes = tuple(f"encoder.layer.{i}." for i in range(cutoff, total_layers))
        for name, param in self.backbone.named_parameters():
            trainable = (
                any(pref in name for pref in keep_prefixes)
                or "rel_embeddings" in name
                or "classifier" in name
                or "pooler" in name
            )
            param.requires_grad = trainable
        trainable_cnt = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_cnt = sum(p.numel() for p in self.parameters())
        return trainable_cnt, total_cnt

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        rerank_scores: torch.Tensor | None = None,
        num_options: int = 5,
        chunks_per_option: int = 3,
    ) -> torch.Tensor:
        """Score `[5*K, L]` inputs into `[5]` option logits."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        logits_flat = outputs.logits
        cls_flat = outputs.hidden_states[-1][:, 0, :]

        logits = logits_flat.view(num_options, chunks_per_option, -1)
        cls_emb = cls_flat.view(num_options, chunks_per_option, -1)

        if self.is_nli and logits.shape[-1] >= 2:
            chunk_scores = logits[..., self.entail_idx] - logits[..., self.contra_idx]
        else:
            chunk_scores = logits.squeeze(-1)

        if rerank_scores is not None and chunks_per_option > 1:
            rr = rerank_scores.view(num_options, chunks_per_option)
            rr_mean = rr.mean(dim=-1, keepdim=True)
            rr_std = rr.std(dim=-1, unbiased=False, keepdim=True).clamp_min(1e-4)
            norm_rr = (rr - rr_mean) / rr_std
            gated_scores = chunk_scores + self.rr_gate * norm_rr
        else:
            gated_scores = chunk_scores

        pooled = torch.logsumexp(gated_scores, dim=-1)
        chunk_weights = torch.softmax(gated_scores.detach(), dim=-1).unsqueeze(-1)
        opt_cls = torch.sum(chunk_weights * cls_emb, dim=1)

        inter_in = self.proj(opt_cls).unsqueeze(0)
        inter_out = self.option_attention(inter_in).squeeze(0)
        delta = self.delta_head(inter_out).squeeze(-1)

        combined: torch.Tensor = self.score_scale * pooled + self.res_gate * delta
        return combined


def extract_hybrid_delta_state(net: RegularizedEvidenceMCNet) -> dict[str, torch.Tensor]:
    """Extract trainable weights cast to FP16 on CPU (<100 MB)."""
    return {
        name: param.detach().cpu().half().clone()
        for name, param in net.named_parameters()
        if param.requires_grad
    }


def load_hybrid_delta_checkpoint(
    delta_ckpt_path: Path,
    device: torch.device | None = None,
) -> tuple[RegularizedEvidenceMCNet, Any, dict[str, Any]]:
    """Load pretrained HF backbone in FP32 and overlay FP32-cast FP16 delta checkpoint."""
    if not delta_ckpt_path.is_file():
        raise FileNotFoundError(f"Delta checkpoint not found: {delta_ckpt_path}")
    ckpt = torch.load(delta_ckpt_path, map_location="cpu", weights_only=False)
    backbone_name = str(ckpt["backbone_name"])
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    net = RegularizedEvidenceMCNet(backbone).float()

    delta_fp32 = {k: v.float() for k, v in ckpt["delta_state_dict"].items()}
    expected_head = {
        name for name, _ in net.named_parameters() if not name.startswith("backbone.")
    }
    missing_head = expected_head - set(delta_fp32)
    if missing_head:
        raise RuntimeError(
            f"Delta checkpoint {delta_ckpt_path} is missing head parameters: {sorted(missing_head)}"
        )
    _, unexpected = net.load_state_dict(delta_fp32, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in delta checkpoint {delta_ckpt_path}: {unexpected}")

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device=target_device, dtype=torch.float32)
    net.eval()
    return net, tokenizer, ckpt


@torch.no_grad()
def predict_hybrid_logits(
    net: RegularizedEvidenceMCNet,
    tokenizer: Any,
    questions: Sequence[MCQQuestion],
    raw_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    device: torch.device,
    *,
    top_k_chunks: int = 3,
    max_length: int = 512,
    max_window_words: int = 240,
) -> np.ndarray:
    """Compute `[N, 5]` logits using `raw_chunks_by_qid` and signature deduplication."""
    net.eval()
    sig_cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
    outputs: list[np.ndarray] = []

    for q in questions:
        chunks = raw_chunks_by_qid.get(q.question_id, [])
        chunk_key = tuple(str(ch.get("chunk_id", "")) for ch in chunks[:top_k_chunks])
        cache_key = (question_signature(q), chunk_key)
        if cache_key not in sig_cache:
            pairs, rr_mat = select_idf_evidence_pairs(
                q,
                chunks,
                top_k_chunks=top_k_chunks,
                max_window_words=max_window_words,
                is_nli=net.is_nli,
            )
            enc = tokenizer(
                pairs,
                padding=True,
                truncation="only_first" if net.is_nli else "only_second",
                max_length=max_length,
                return_tensors="pt",
            )
            rr_tensor = torch.tensor(rr_mat, dtype=torch.float32, device=device)
            logits = net(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
                rerank_scores=rr_tensor,
                num_options=len(OPTION_LETTERS),
                chunks_per_option=top_k_chunks,
            )
            sig_cache[cache_key] = logits.detach().float().cpu().numpy().astype(np.float32)
        outputs.append(sig_cache[cache_key])

    if not outputs:
        return np.zeros((0, len(OPTION_LETTERS)), dtype=np.float32)
    return np.stack(outputs, axis=0)


def _ensure_zeroshot_logits(
    backbone_name: str,
    train_eval_qs: Sequence[MCQQuestion],
    test_eval_qs: Sequence[MCQQuestion],
    train_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    test_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    family_dir: Path,
    device: torch.device,
    *,
    top_k_chunks: int,
    max_length: int,
    max_window_words: int,
    resume: bool,
) -> tuple[np.ndarray, np.ndarray]:
    zs_tr_path = family_dir / "zeroshot_train.npz"
    zs_te_path = family_dir / "zeroshot_test.npz"
    expected_tr_ids = [q.question_id for q in train_eval_qs]
    expected_te_ids = [q.question_id for q in test_eval_qs]
    if resume and zs_tr_path.is_file() and zs_te_path.is_file():
        tr_npz = np.load(zs_tr_path, allow_pickle=False)
        te_npz = np.load(zs_te_path, allow_pickle=False)
        if (
            [str(x) for x in tr_npz["ids"]] == expected_tr_ids
            and [str(x) for x in te_npz["ids"]] == expected_te_ids
        ):
            return (
                np.asarray(tr_npz["logits"], dtype=np.float32),
                np.asarray(te_npz["logits"], dtype=np.float32),
            )

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    net = RegularizedEvidenceMCNet(backbone).to(device=device, dtype=torch.float32)
    net.eval()

    tr_logits = predict_hybrid_logits(
        net,
        tokenizer,
        train_eval_qs,
        train_chunks_by_qid,
        device,
        top_k_chunks=top_k_chunks,
        max_length=max_length,
        max_window_words=max_window_words,
    )
    te_logits = predict_hybrid_logits(
        net,
        tokenizer,
        test_eval_qs,
        test_chunks_by_qid,
        device,
        top_k_chunks=top_k_chunks,
        max_length=max_length,
        max_window_words=max_window_words,
    )
    family_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        zs_tr_path,
        ids=np.array(expected_tr_ids),
        logits=tr_logits,
    )
    np.savez(
        zs_te_path,
        ids=np.array(expected_te_ids),
        logits=te_logits,
    )
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tr_logits, te_logits


def _train_family_fold(
    family_tag: str,
    backbone_name: str,
    fold: int,
    fold_train_raw: list[MCQQuestion],
    fold_val_clean: list[MCQQuestion],
    test_clean: list[MCQQuestion],
    train_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    test_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    canonical_rep_qids: set[str],
    pipeline: MCQPreprocessingPipeline,
    fold_dir: Path,
    cfg: HybridTrainingConfig,
    device: torch.device,
) -> dict[str, Any]:
    fold_seed = cfg.seed + fold
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)

    # Preprocess ONLY fold_train_raw so zero val/test statistics ever leak
    train_batch = pipeline.fit_transform_train(fold_train_raw)
    train_qs = train_batch.questions
    train_weights = train_batch.sample_weights
    val_canonical = [q for q in fold_val_clean if q.question_id in canonical_rep_qids]
    if not val_canonical:
        val_canonical = select_canonical_representatives(fold_val_clean)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    if cfg.grad_checkpointing and hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()
    net = RegularizedEvidenceMCNet(backbone).to(device=device, dtype=torch.float32)
    trainable_cnt, total_cnt = net.freeze_backbone_except_last_n(
        keep_last_n=cfg.keep_last_n_layers
    )

    # Snapshot initial pretrained trainable backbone weights for L2-SP anti-memorization anchor
    l2_anchor: dict[str, torch.Tensor] = {
        name: param.detach().clone()
        for name, param in net.backbone.named_parameters()
        if param.requires_grad
    }
    ema_shadow: dict[str, torch.Tensor] = {
        name: param.detach().clone()
        for name, param in net.named_parameters()
        if param.requires_grad
    }

    print(
        f"[{family_tag}][Fold {fold}] Initialized {backbone_name}: {trainable_cnt}/{total_cnt} "
        f"trainable | train_clean={len(train_qs)} (from {len(fold_train_raw)} raw) | "
        f"val={len(fold_val_clean)} (canonical={len(val_canonical)})",
        flush=True,
    )

    def _eval_with_ema(
        model: RegularizedEvidenceMCNet,
        shadow: dict[str, torch.Tensor],
        *,
        use_ema: bool,
    ) -> dict[str, float]:
        backup: dict[str, torch.Tensor] = {}
        if use_ema and cfg.ema_decay > 0.0:
            for name, param in model.named_parameters():
                if name in shadow:
                    backup[name] = param.detach().clone()
                    param.data.copy_(shadow[name])
        val_logits = predict_hybrid_logits(
            model,
            tokenizer,
            val_canonical,
            train_chunks_by_qid,
            device,
            top_k_chunks=cfg.top_k_chunks,
            max_length=cfg.max_length,
            max_window_words=cfg.max_window_words,
        )
        if backup:
            for name, param in model.named_parameters():
                if name in backup:
                    param.data.copy_(backup[name])
        by_qid = {q.question_id: val_logits[i] for i, q in enumerate(val_canonical)}
        return compute_oof_metrics(
            val_canonical, by_qid, canonical_rep_qids=canonical_rep_qids
        )["canonical"]

    def _snapshot_delta_state(
        model: RegularizedEvidenceMCNet,
        shadow: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if cfg.ema_decay > 0.0:
            return {k: v.detach().cpu().half().clone() for k, v in shadow.items()}
        return extract_hybrid_delta_state(model)

    zero_shot_val = _eval_with_ema(net, ema_shadow, use_ema=False)
    best_val_map3 = float(zero_shot_val["map3"])
    best_delta = _snapshot_delta_state(net, ema_shadow)
    print(f"[{family_tag}][Fold {fold}] Epoch 0 | val_canonical={zero_shot_val}", flush=True)

    backbone_params = [p for p in net.backbone.parameters() if p.requires_grad]
    head_params = [
        p
        for n, p in net.named_parameters()
        if p.requires_grad and not n.startswith("backbone.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.lr},
            {"params": head_params, "lr": max(cfg.lr, 3e-4)},
        ],
        weight_decay=0.01,
    )
    total_updates = max(1, math.ceil(len(train_qs) / cfg.grad_accum_steps) * cfg.epochs)
    warmup_steps = int(round(0.1 * total_updates))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    fold_dir.mkdir(parents=True, exist_ok=True)
    delta_path = fold_dir / "best_delta.pt"

    def _save_delta(state: dict[str, torch.Tensor], best_map3: float) -> None:
        torch.save(
            {
                "backbone_name": backbone_name,
                "family_tag": family_tag,
                "fold": fold,
                "keep_last_n_layers": cfg.keep_last_n_layers,
                "top_k_chunks": cfg.top_k_chunks,
                "max_length": cfg.max_length,
                "max_window_words": cfg.max_window_words,
                "best_val_canonical_map3": best_map3,
                "delta_state_dict": state,
            },
            delta_path,
        )

    _save_delta(best_delta, best_val_map3)

    history: list[dict[str, Any]] = [{"epoch": 0, "val_canonical": zero_shot_val}]
    t0 = time.perf_counter()
    opt_step = 0

    for epoch in range(1, cfg.epochs + 1):
        net.train()
        order = rng.permutation(len(train_qs)).tolist()
        running_loss = 0.0
        accum_micro = 0
        optimizer.zero_grad()

        for step_idx, q_idx in enumerate(order, start=1):
            q = train_qs[q_idx]
            assert q.answer is not None
            sample_w = float(train_weights[q_idx])
            chunks = train_chunks_by_qid.get(q.question_id, [])
            pairs, rr_mat = select_idf_evidence_pairs(
                q,
                chunks,
                top_k_chunks=cfg.top_k_chunks,
                max_window_words=cfg.max_window_words,
                is_nli=net.is_nli,
            )
            enc = tokenizer(
                pairs,
                padding=True,
                truncation="only_first" if net.is_nli else "only_second",
                max_length=cfg.max_length,
                return_tensors="pt",
            )
            rr_tensor = torch.tensor(rr_mat, dtype=torch.float32, device=device)
            logits = net(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
                rerank_scores=rr_tensor,
                num_options=len(OPTION_LETTERS),
                chunks_per_option=cfg.top_k_chunks,
            )
            target_idx = OPTION_LETTERS.index(q.answer)
            target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)
            ce_loss = sample_w * F.cross_entropy(
                logits.unsqueeze(0),
                target_tensor,
                label_smoothing=cfg.label_smoothing,
            )
            loss = ce_loss / cfg.grad_accum_steps
            loss.backward()
            running_loss += float(ce_loss.item())
            accum_micro += 1

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(order):
                if cfg.l2_sp_weight > 0.0 and l2_anchor:
                    scale = float(accum_micro) / float(cfg.grad_accum_steps)
                    anchor_pen = torch.tensor(0.0, device=device)
                    for b_name, b_param in net.backbone.named_parameters():
                        if b_name in l2_anchor:
                            anchor_pen = anchor_pen + (b_param - l2_anchor[b_name]).pow(2).sum()
                    (cfg.l2_sp_weight * scale * anchor_pen).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accum_micro = 0
                opt_step += 1
                if cfg.ema_decay > 0.0:
                    eff_decay = min(cfg.ema_decay, (1.0 + opt_step) / (10.0 + opt_step))
                    with torch.no_grad():
                        for name, param in net.named_parameters():
                            if name in ema_shadow:
                                ema_shadow[name].mul_(eff_decay).add_(
                                    param.detach(), alpha=1.0 - eff_decay
                                )

        val_metrics = _eval_with_ema(net, ema_shadow, use_ema=cfg.ema_decay > 0.0)
        avg_loss = round(running_loss / max(1, len(order)), 4)
        elapsed = round(time.perf_counter() - t0, 1)
        print(
            f"[{family_tag}][Fold {fold}] Epoch {epoch}/{cfg.epochs} | "
            f"weighted_ce={avg_loss:.4f} | val_canonical={val_metrics} | elapsed={elapsed:.1f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "weighted_ce": avg_loss, "val_canonical": val_metrics})

        if float(val_metrics["map3"]) >= best_val_map3:
            best_val_map3 = float(val_metrics["map3"])
            best_delta = _snapshot_delta_state(net, ema_shadow)
            _save_delta(best_delta, best_val_map3)

    del net, optimizer, scheduler, l2_anchor, ema_shadow
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_net, best_tok, _ = load_hybrid_delta_checkpoint(delta_path, device=device)
    oof_logits = predict_hybrid_logits(
        best_net,
        best_tok,
        fold_val_clean,
        train_chunks_by_qid,
        device,
        top_k_chunks=cfg.top_k_chunks,
        max_length=cfg.max_length,
        max_window_words=cfg.max_window_words,
    )
    test_logits = predict_hybrid_logits(
        best_net,
        best_tok,
        test_clean,
        test_chunks_by_qid,
        device,
        top_k_chunks=cfg.top_k_chunks,
        max_length=cfg.max_length,
        max_window_words=cfg.max_window_words,
    )

    np.savez(
        fold_dir / "oof_logits.npz",
        ids=np.array([q.question_id for q in fold_val_clean]),
        logits=oof_logits,
        canonical_ids=np.array([q.canonical_id or "" for q in fold_val_clean]),
        answers=np.array([q.answer or "" for q in fold_val_clean]),
    )
    np.savez(
        fold_dir / "test_logits.npz",
        ids=np.array([q.question_id for q in test_clean]),
        logits=test_logits,
    )

    oof_metrics = compute_oof_metrics(
        fold_val_clean,
        {q.question_id: oof_logits[i] for i, q in enumerate(fold_val_clean)},
        canonical_rep_qids=canonical_rep_qids,
    )
    print(f"[{family_tag}][Fold {fold}] Complete | OOF={oof_metrics}", flush=True)

    del best_net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "fold": fold,
        "resumed": False,
        "delta_checkpoint": str(delta_path),
        "trainable_params": trainable_cnt,
        "total_params": total_cnt,
        "best_val_canonical_map3": best_val_map3,
        "oof_metrics": oof_metrics,
        "train_preprocessing_audit": train_batch.audit_report,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }


def _collect_family_outputs(
    family_dir: Path,
    train_clean_qs: Sequence[MCQQuestion],
    test_clean_qs: Sequence[MCQQuestion],
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    oof_by_qid: dict[str, np.ndarray] = {}
    fold_test_normed: list[np.ndarray] = []
    completed: list[int] = []
    test_ids_ref = [q.question_id for q in test_clean_qs]

    for f in range(n_splits):
        fold_dir = family_dir / f"fold_{f}"
        oof_p = fold_dir / "oof_logits.npz"
        test_p = fold_dir / "test_logits.npz"
        if not (oof_p.is_file() and test_p.is_file()):
            continue
        completed.append(f)
        oof_npz = np.load(oof_p, allow_pickle=False)
        for i, qid in enumerate(oof_npz["ids"]):
            oof_by_qid[str(qid)] = np.asarray(oof_npz["logits"][i], dtype=np.float32)

        test_npz = np.load(test_p, allow_pickle=False)
        t_map = {
            str(qid): np.asarray(test_npz["logits"][i], dtype=np.float32)
            for i, qid in enumerate(test_npz["ids"])
        }
        aligned = np.stack([t_map[qid] for qid in test_ids_ref], axis=0)
        fold_test_normed.append(z_normalize_logits(aligned))

    if not completed:
        raise RuntimeError(f"No completed folds found under {family_dir}")

    ordered_oof = np.stack(
        [
            oof_by_qid.get(q.question_id, np.zeros(len(OPTION_LETTERS), dtype=np.float32))
            for q in train_clean_qs
        ],
        axis=0,
    )
    mean_test = np.mean(fold_test_normed, axis=0).astype(np.float32)
    np.savez(
        family_dir / "oof_logits.npz",
        ids=np.array([q.question_id for q in train_clean_qs]),
        logits=ordered_oof,
    )
    np.savez(
        family_dir / "test_logits_mean.npz",
        ids=np.array(test_ids_ref),
        logits=mean_test,
    )
    return ordered_oof, mean_test, completed


def _normalize_feature_tensor(raw_scores: np.ndarray) -> np.ndarray:
    """Per-question z-normalize `[N, 5]` score matrix across the 5 options."""
    return z_normalize_logits(raw_scores)


def _fit_convex_listwise_ranker(
    features: np.ndarray,
    targets: np.ndarray,
    sample_weights: np.ndarray,
    *,
    reg_c: float = 0.25,
) -> np.ndarray:
    """Fit a permutation-invariant L2-regularized listwise linear ranker via L-BFGS-B."""
    n_items, _, n_feats = features.shape
    if n_items == 0:
        fallback: np.ndarray = np.ones(n_feats, dtype=np.float64) / float(max(1, n_feats))
        return fallback

    l2_coef = 1.0 / (2.0 * max(1e-6, reg_c) * float(n_items))

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.einsum("ijf,f->ij", features, w)  # [N, 5]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits - logits_max)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        gold_probs = np.clip(probs[np.arange(n_items), targets], 1e-12, 1.0)
        ce = -float(np.sum(sample_weights * np.log(gold_probs))) / float(n_items)
        reg = float(l2_coef * np.sum(w * w))

        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n_items), targets] = 1.0
        diff = (probs - one_hot) * sample_weights[:, None]  # [N, 5]
        grad_ce = np.einsum("ij,ijf->f", diff, features) / float(n_items)
        grad = grad_ce + 2.0 * l2_coef * w
        return ce + reg, grad

    init_w = np.zeros(n_feats, dtype=np.float64)
    init_w[0] = 1.0
    bounds = [(0.0, None)] * n_feats
    res = minimize(_loss_and_grad, init_w, jac=True, method="L-BFGS-B", bounds=bounds)
    return np.asarray(res.x, dtype=np.float64)


def fit_oof_meta_ranker(
    train_questions: Sequence[MCQQuestion],
    cid_to_fold: Mapping[str, int],
    feature_blocks_train: Sequence[tuple[str, np.ndarray]],
    feature_blocks_test: Sequence[tuple[str, np.ndarray]],
    *,
    n_splits: int = 5,
    reg_c: float = 0.25,
    active_folds: set[int] | None = None,
) -> dict[str, Any]:
    """Fit permutation-invariant listwise meta-ranker strictly out-of-fold."""
    feat_names = [name for name, _ in feature_blocks_train]
    x_train = np.stack([_normalize_feature_tensor(mat) for _, mat in feature_blocks_train], axis=-1)
    x_test = np.stack([_normalize_feature_tensor(mat) for _, mat in feature_blocks_test], axis=-1)

    y_all = np.array(
        [OPTION_LETTERS.index(q.answer) if q.answer is not None else 0 for q in train_questions],
        dtype=np.int64,
    )
    folds_arr = np.array(
        [cid_to_fold[q.canonical_id or q.question_id] for q in train_questions],
        dtype=np.int64,
    )

    # Deduplicate clean realizations for meta-fitting and weight inversely by cluster size
    clean_seen: set[tuple[str, ...]] = set()
    uniq_mask = np.zeros(len(train_questions), dtype=bool)
    for idx, q in enumerate(train_questions):
        key = (
            (q.clean_prompt or q.prompt).strip().lower(),
            *(q.options[o].strip().lower() for o in OPTION_LETTERS),
        )
        if key not in clean_seen:
            clean_seen.add(key)
            uniq_mask[idx] = True

    oof_meta_logits = np.zeros((len(train_questions), len(OPTION_LETTERS)), dtype=np.float32)
    fold_weights: list[np.ndarray] = []

    active_set = active_folds if active_folds is not None else set(range(n_splits))
    active_mask = np.isin(folds_arr, sorted(active_set))

    for f in sorted(active_set):
        val_mask = folds_arr == f
        tr_mask = (folds_arr != f) & uniq_mask & active_mask
        if not np.any(val_mask):
            continue
        if not np.any(tr_mask):
            tr_mask = val_mask & uniq_mask

        tr_cids = [
            train_questions[i].canonical_id or train_questions[i].question_id
            for i in np.where(tr_mask)[0]
        ]
        cid_cnts = Counter(tr_cids)
        sw = np.array([1.0 / math.sqrt(cid_cnts[cid]) for cid in tr_cids], dtype=np.float64)
        sw /= float(np.mean(sw))

        w_f = _fit_convex_listwise_ranker(
            x_train[tr_mask].astype(np.float64),
            y_all[tr_mask],
            sw,
            reg_c=reg_c,
        )
        fold_weights.append(w_f)
        oof_meta_logits[val_mask] = np.einsum(
            "ijf,f->ij", x_train[val_mask].astype(np.float64), w_f
        ).astype(np.float32)

    mean_w = (
        np.mean(fold_weights, axis=0)
        if fold_weights
        else np.ones(len(feat_names), dtype=np.float64) / max(1, len(feat_names))
    )
    test_meta_logits = np.einsum("ijf,f->ij", x_test.astype(np.float64), mean_w).astype(np.float32)

    return {
        "feature_names": feat_names,
        "mean_weights": {
            name: round(float(val), 4) for name, val in zip(feat_names, mean_w, strict=True)
        },
        "oof_logits": oof_meta_logits,
        "test_logits": test_meta_logits,
    }


def _compute_stat_feature_matrices(
    questions: Sequence[MCQQuestion],
    raw_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    *,
    top_k_chunks: int,
) -> dict[str, np.ndarray]:
    sig_cache: dict[str, np.ndarray] = {}
    rows: list[np.ndarray] = []
    for q in questions:
        sig = question_signature(q)
        if sig not in sig_cache:
            sig_cache[sig] = extract_statistical_evidence_features(
                q,
                raw_chunks_by_qid.get(q.question_id, []),
                top_k_chunks=top_k_chunks,
            )
        rows.append(sig_cache[sig])
    stacked = np.stack(rows, axis=0)  # [N, 5, 5]
    return {
        "stat_idf_uni": stacked[:, :, 0],
        "stat_idf_bi": stacked[:, :, 1],
        "stat_span_lcs": stacked[:, :, 2],
        "stat_c1_rare": stacked[:, :, 3],
        "stat_polarity": stacked[:, :, 4],
    }


def run_hybrid_5fold_cv(
    train_questions: list[MCQQuestion],
    test_questions: list[MCQQuestion],
    context_cache: RAGContextCache,
    output_dir: Path,
    *,
    config: HybridTrainingConfig | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    resume: bool = False,
    meta_only: bool = False,
    expected_test_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run regularized dual-family 5-fold CV + OOF convex meta-ranker."""
    cfg = config or HybridTrainingConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Capture raw RAGContextCache bindings SEPARATELY per split BEFORE cleaning/permutation!
    # Note: train.csv (1..2000) and test.csv (1..500) share colliding numeric IDs!
    train_ctx = RawContextIndex.from_questions(train_questions, context_cache)
    test_ctx = RawContextIndex.from_questions(test_questions, context_cache)
    raw_train_hits = sum(1 for q in train_questions if train_ctx.chunks_by_qid[q.question_id])
    raw_test_hits = sum(1 for q in test_questions if test_ctx.chunks_by_qid[q.question_id])
    print(
        f"Bound raw RAGContextCache hits -> train={raw_train_hits}/{len(train_questions)} | "
        f"test={raw_test_hits}/{len(test_questions)}",
        flush=True,
    )

    # 2. Assign canonical clusters & deterministic 5-fold StratifiedGroupKFold on raw train
    clustered_raw, cluster_audit = assign_canonical_clusters(train_questions)
    cid_to_fold = assign_grouped_folds(clustered_raw, n_splits=cfg.n_splits, seed=cfg.seed)
    canonical_rep_qids = {
        q.question_id for q in select_canonical_representatives(clustered_raw)
    }

    # 3. Build Transformer-safe preprocessing pipeline (clean eval views once; train views per fold)
    prep_cfg = PreprocessingConfig(
        strip_wrappers=True,
        normalize_whitespace_and_invisible=True,
        normalize_unk_hyphens=True,
        deduplicate_clean_realizations=cfg.deduplicate_clean_realizations,
        cluster_weight_power=cfg.cluster_weight_power,
        balance_option_slots=cfg.balance_option_slots,
        seed=cfg.seed,
    )
    pipeline = MCQPreprocessingPipeline(prep_cfg)
    train_clean_eval = pipeline.transform_eval(clustered_raw)
    test_clean_eval = pipeline.transform_eval(test_questions)

    families: list[tuple[str, str]] = [("nli", cfg.nli_backbone)]
    if cfg.rel_backbone and cfg.rel_backbone.lower() != "none":
        families.append(("rel", cfg.rel_backbone))

    family_reports: dict[str, Any] = {}
    zs_by_family: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ft_by_family: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for family_tag, backbone_name in families:
        fam_dir = output_dir / family_tag
        fam_dir.mkdir(parents=True, exist_ok=True)
        zs_tr, zs_te = _ensure_zeroshot_logits(
            backbone_name,
            train_clean_eval,
            test_clean_eval,
            train_ctx.chunks_by_qid,
            test_ctx.chunks_by_qid,
            fam_dir,
            device,
            top_k_chunks=cfg.top_k_chunks,
            max_length=cfg.max_length,
            max_window_words=cfg.max_window_words,
            resume=resume or meta_only,
        )
        zs_by_family[family_tag] = (zs_tr, zs_te)

        zs_metrics = compute_oof_metrics(
            train_clean_eval,
            {q.question_id: zs_tr[i] for i, q in enumerate(train_clean_eval)},
            canonical_rep_qids=canonical_rep_qids,
        )
        print(f"[{family_tag}] Zero-shot baseline={zs_metrics}", flush=True)

        fold_summaries: list[dict[str, Any]] = []
        if not meta_only:
            for f in folds:
                if f < 0 or f >= cfg.n_splits:
                    raise ValueError(f"Fold {f} out of range for n_splits={cfg.n_splits}")
                fold_dir = fam_dir / f"fold_{f}"
                oof_p = fold_dir / "oof_logits.npz"
                test_p = fold_dir / "test_logits.npz"

                fold_train_raw = [
                    q
                    for q in clustered_raw
                    if q.canonical_id is not None and cid_to_fold[q.canonical_id] != f
                ]
                fold_val_clean = [
                    q
                    for q in train_clean_eval
                    if q.canonical_id is not None and cid_to_fold[q.canonical_id] == f
                ]

                if resume and oof_p.is_file() and test_p.is_file():
                    oof_npz = np.load(oof_p, allow_pickle=False)
                    oof_map = {
                        str(qid): np.asarray(oof_npz["logits"][i], dtype=np.float32)
                        for i, qid in enumerate(oof_npz["ids"])
                    }
                    oof_m = compute_oof_metrics(
                        fold_val_clean, oof_map, canonical_rep_qids=canonical_rep_qids
                    )
                    print(f"[{family_tag}][Fold {f}] Resumed OOF={oof_m}", flush=True)
                    fold_summaries.append(
                        {"fold": f, "resumed": True, "oof_metrics": oof_m}
                    )
                    continue

                fold_summaries.append(
                    _train_family_fold(
                        family_tag,
                        backbone_name,
                        f,
                        fold_train_raw,
                        fold_val_clean,
                        test_clean_eval,
                        train_ctx.chunks_by_qid,
                        test_ctx.chunks_by_qid,
                        canonical_rep_qids,
                        pipeline,
                        fold_dir,
                        cfg,
                        device,
                    )
                )

        oof_mat, test_mat, completed_folds = _collect_family_outputs(
            fam_dir, train_clean_eval, test_clean_eval, cfg.n_splits
        )
        ft_by_family[family_tag] = (oof_mat, test_mat)
        completed_set = set(completed_folds)
        ft_metrics = compute_oof_metrics(
            train_clean_eval,
            {
                q.question_id: oof_mat[i]
                for i, q in enumerate(train_clean_eval)
                if cid_to_fold[q.canonical_id or q.question_id] in completed_set
            },
            canonical_rep_qids=canonical_rep_qids,
        )
        family_reports[family_tag] = {
            "backbone": backbone_name,
            "completed_folds": completed_folds,
            "zeroshot_oof": zs_metrics,
            "finetuned_oof": ft_metrics,
            "folds": fold_summaries,
        }
        print(f"[{family_tag}] Fine-tuned OOF={ft_metrics}", flush=True)

    # 4. Extract permutation-invariant statistical minimal-pair evidence alignment features
    stat_train = _compute_stat_feature_matrices(
        train_clean_eval, train_ctx.chunks_by_qid, top_k_chunks=cfg.top_k_chunks
    )
    stat_test = _compute_stat_feature_matrices(
        test_clean_eval, test_ctx.chunks_by_qid, top_k_chunks=cfg.top_k_chunks
    )
    stat_combined_train = 0.5 * stat_train["stat_idf_uni"] + 0.5 * stat_train["stat_idf_bi"]
    stat_metrics = compute_oof_metrics(
        train_clean_eval,
        {q.question_id: stat_combined_train[i] for i, q in enumerate(train_clean_eval)},
        canonical_rep_qids=canonical_rep_qids,
    )

    # 5. Fit strictly out-of-fold permutation-invariant convex meta-ranker
    train_blocks: list[tuple[str, np.ndarray]] = [
        ("nli_ft", ft_by_family["nli"][0]),
        ("nli_zs", zs_by_family["nli"][0]),
    ]
    test_blocks: list[tuple[str, np.ndarray]] = [
        ("nli_ft", ft_by_family["nli"][1]),
        ("nli_zs", zs_by_family["nli"][1]),
    ]
    if "rel" in ft_by_family:
        train_blocks.extend(
            [("rel_ft", ft_by_family["rel"][0]), ("rel_zs", zs_by_family["rel"][0])]
        )
        test_blocks.extend(
            [("rel_ft", ft_by_family["rel"][1]), ("rel_zs", zs_by_family["rel"][1])]
        )
    for stat_name in (
        "stat_idf_uni",
        "stat_idf_bi",
        "stat_span_lcs",
        "stat_c1_rare",
        "stat_polarity",
    ):
        train_blocks.append((stat_name, stat_train[stat_name]))
        test_blocks.append((stat_name, stat_test[stat_name]))

    active_folds = set.intersection(
        *(set(family_reports[tag]["completed_folds"]) for tag, _ in families)
    )
    meta_out = fit_oof_meta_ranker(
        train_clean_eval,
        cid_to_fold,
        train_blocks,
        test_blocks,
        n_splits=cfg.n_splits,
        reg_c=cfg.meta_reg_c,
        active_folds=active_folds,
    )
    hybrid_oof_logits = meta_out["oof_logits"]
    hybrid_test_logits = meta_out["test_logits"]

    active_indices = [
        i
        for i, q in enumerate(train_clean_eval)
        if cid_to_fold[q.canonical_id or q.question_id] in active_folds
    ]
    hybrid_oof_metrics = compute_oof_metrics(
        train_clean_eval,
        {train_clean_eval[i].question_id: hybrid_oof_logits[i] for i in active_indices},
        canonical_rep_qids=canonical_rep_qids,
    )
    print(
        f"[Hybrid Meta-Ranker] OOF={hybrid_oof_metrics} | weights={meta_out['mean_weights']}",
        flush=True,
    )

    np.savez(
        output_dir / "oof_logits.npz",
        ids=np.array([train_clean_eval[i].question_id for i in active_indices]),
        logits=hybrid_oof_logits[active_indices],
        canonical_ids=np.array([train_clean_eval[i].canonical_id or "" for i in active_indices]),
        answers=np.array([train_clean_eval[i].answer or "" for i in active_indices]),
    )
    np.savez(
        output_dir / "test_logits_mean.npz",
        ids=np.array([q.question_id for q in test_clean_eval]),
        logits=hybrid_test_logits,
    )
    sub_path = write_validated_submission(
        [q.question_id for q in test_clean_eval],
        hybrid_test_logits,
        output_dir / "submission.csv",
        expected_ids=expected_test_ids,
    )

    report = {
        "config": cfg.model_dump(),
        "raw_cache_hits": {"train": raw_train_hits, "test": raw_test_hits},
        "cluster_audit": cluster_audit,
        "families": family_reports,
        "statistical_idf_evidence_oof": stat_metrics,
        "meta_ranker": {
            "feature_names": meta_out["feature_names"],
            "mean_weights": meta_out["mean_weights"],
            "oof_metrics": hybrid_oof_metrics,
        },
        "artifacts": {
            "oof_logits": str(output_dir / "oof_logits.npz"),
            "test_logits_mean": str(output_dir / "test_logits_mean.npz"),
            "submission_csv": str(sub_path),
        },
    }
    report_path = output_dir / "hybrid_cv_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote validated submission to {sub_path} and report to {report_path}", flush=True)
    return report
