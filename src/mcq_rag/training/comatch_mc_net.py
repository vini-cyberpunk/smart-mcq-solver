"""CoMatchingOptionContrastNet (DCMN-Lite NLI-RAG) and resumable 5-fold CV pipeline."""

from __future__ import annotations

import gc
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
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
from mcq_rag.training.hybrid_mc_rag import (
    RawContextIndex,
    _compute_option_idf_weights,
    idf_salient_window,
)
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import strip_prompt_wrappers, tokenize_lexical

logger = get_logger(__name__)


class CoMatchTrainingConfig(BaseModel):
    """Configuration for CoMatchingOptionContrastNet 5-fold StratifiedGroupKFold training."""

    backbone_name: str = "cross-encoder/nli-deberta-v3-base"
    n_splits: int = Field(default=5, ge=2)
    seed: int = 42
    epochs: int = Field(default=3, ge=1)
    keep_last_n_layers: int = Field(default=4, ge=0)
    top_k_chunks: int = Field(default=3, ge=1)
    max_length: int = Field(default=512, ge=64)
    max_window_words: int = Field(default=240, ge=32)
    backbone_lr: float = Field(default=2e-5, gt=0.0)
    head_lr: float = Field(default=1e-4, gt=0.0)
    gate_lr: float = Field(default=3e-3, gt=0.0)
    llrd: float = Field(default=0.90, gt=0.0, le=1.0)
    grad_accum_steps: int = Field(default=8, ge=1)
    warmup_ratio: float = Field(default=0.1, ge=0.0, lt=1.0)
    label_smoothing: float = Field(default=0.05, ge=0.0, lt=0.5)
    beta_kl: float = Field(default=0.25, ge=0.0)
    kl_temperature: float = Field(default=2.0, gt=0.0)
    cluster_weight_power: float = Field(default=0.5, ge=0.0, le=2.0)
    balance_option_slots: bool = True
    deduplicate_clean_realizations: bool = True
    grad_checkpointing: bool = False
    c1_rank_bonus: float = Field(default=0.15, ge=0.0)
    num_mix_layers: int = Field(default=4, ge=1)
    contrast_dim: int = Field(default=64, ge=8)
    num_dropout_samples: int = Field(default=5, ge=1)
    dropout: float = Field(default=0.2, ge=0.0, lt=1.0)


def select_comatch_evidence_pairs(
    question: MCQQuestion,
    chunks: list[dict[str, Any]],
    *,
    top_k_chunks: int = 3,
    max_window_words: int = 240,
    c1_rank_bonus: float = 0.15,
) -> list[tuple[str, str]]:
    """Build clean NLI `(premise, hyp)` pairs with IDF windowing and soft C1 rank bonus."""
    clean_q = (question.clean_prompt or strip_prompt_wrappers(question.prompt)).strip()
    q_toks = set(tokenize_lexical(clean_q))
    uni_w, bi_w = _compute_option_idf_weights(question)

    def _hyp(opt: OptionLetter) -> str:
        return f"{clean_q} {question.options[opt].strip()}"

    if not chunks:
        return [("", _hyp(opt)) for opt in OPTION_LETTERS for _ in range(top_k_chunks)]

    pairs: list[tuple[str, str]] = []
    for opt in OPTION_LETTERS:
        hyp = _hyp(opt)
        opt_toks = tokenize_lexical(question.options[opt])
        opt_uni = set(opt_toks)
        opt_bi = set(zip(opt_toks, opt_toks[1:], strict=False))

        local_uni_w: dict[str, float] = {t: 0.4 for t in q_toks}
        for t in opt_uni:
            local_uni_w[t] = max(local_uni_w.get(t, 0.0), uni_w.get(t, 1.0))
        local_bi_w: dict[tuple[str, str], float] = {bg: bi_w.get(bg, 1.0) for bg in opt_bi}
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
            rank_bonus = c1_rank_bonus if idx == 0 else 0.0
            scored_chunks.append((lex + base_rr + rank_bonus, idx, ch))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        chosen = [item[2] for item in scored_chunks[:top_k_chunks]]
        while len(chosen) < top_k_chunks:
            chosen.append(chosen[0])

        for ch in chosen:
            win = idf_salient_window(
                str(ch.get("text") or ""),
                local_uni_w,
                local_bi_w,
                max_words=max_window_words,
            )
            premise = f"{ch.get('title', '')}: {win}".strip(": ")
            pairs.append((premise, hyp))

    return pairs


def compute_segment_masks(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    token_type_ids: torch.Tensor | None = None,
    sep_token_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identify premise vs. hypothesis non-special tokens from `token_type_ids` or `[SEP]`."""
    seq_len = input_ids.shape[1]
    positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
    valid = (attention_mask > 0) & (positions > 0)
    if sep_token_id is not None:
        valid = valid & (input_ids != sep_token_id)

    use_token_type = token_type_ids is not None and bool((token_type_ids > 0).any().item())
    if use_token_type and token_type_ids is not None:
        premise_mask = valid & (token_type_ids == 0)
        hyp_mask = valid & (token_type_ids == 1)
        return premise_mask, hyp_mask

    if sep_token_id is not None and bool((input_ids == sep_token_id).any().item()):
        sep_cumsum = (input_ids == sep_token_id).cumsum(dim=1)
        premise_mask = valid & (sep_cumsum == 0)
        hyp_mask = valid & (sep_cumsum == 1)
        return premise_mask, hyp_mask

    empty = torch.zeros_like(valid, dtype=torch.bool)
    return empty, empty


class CoMatchingOptionContrastNet(nn.Module):
    """DCMN-Lite NLI-RAG network with zero-init residual co-matching and OCN option contrast."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        hidden_size: int | None = None,
        num_mix_layers: int = 4,
        contrast_dim: int = 64,
        num_dropout_samples: int = 5,
        dropout: float = 0.2,
        sep_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        cfg = getattr(backbone, "config", None)
        num_labels = int(getattr(cfg, "num_labels", 3))
        if num_labels < 2:
            raise ValueError(
                f"CoMatchingOptionContrastNet requires an NLI backbone with >=2 labels, got {num_labels}."
            )
        self.contra_idx, self.entail_idx = _resolve_nli_indices(backbone)

        in_dim = hidden_size or int(getattr(cfg, "hidden_size", 768))
        self.num_mix_layers = max(1, num_mix_layers)
        self.contrast_dim = contrast_dim
        self.sep_token_id = (
            sep_token_id if sep_token_id is not None else getattr(cfg, "sep_token_id", None)
        )

        # Learnable softmax mix over the last N encoder hidden states
        self.layer_mix_logits = nn.Parameter(torch.zeros(self.num_mix_layers))

        # Low-rank projection + gated relative-to-mean option contrast + 5x Multi-Sample Dropout
        self.low_rank_proj = nn.Sequential(
            nn.Linear(in_dim, contrast_dim),
            nn.LayerNorm(contrast_dim),
            nn.GELU(),
        )
        self.contrast_gate_proj = nn.Linear(contrast_dim * 3, contrast_dim)
        self.contrast_mlp = nn.Sequential(
            nn.Linear(contrast_dim * 3, contrast_dim),
            nn.LayerNorm(contrast_dim),
            nn.GELU(),
        )
        self.ms_dropouts = nn.ModuleList(
            [nn.Dropout(dropout) for _ in range(max(1, num_dropout_samples))]
        )
        self.delta_head = nn.Linear(contrast_dim, 1)

        # Zero-init residual gates so Step-0 matches pure pretrained zero-shot NLI identically
        self.nli_scale = nn.Parameter(torch.tensor(1.0))
        self.comatch_gate = nn.Parameter(torch.tensor(0.0))
        self.contrast_gate = nn.Parameter(torch.tensor(0.0))

    def freeze_backbone_except_last_n(self, keep_last_n: int = 4) -> tuple[int, int]:
        """Freeze embeddings and lower encoder blocks; unfreeze last N layers + top modules."""
        total_layers = int(getattr(getattr(self.backbone, "config", None), "num_hidden_layers", 12))
        cutoff = max(0, total_layers - keep_last_n)
        keep_prefixes = tuple(f"encoder.layer.{i}." for i in range(cutoff, total_layers))
        for name, param in self.backbone.named_parameters():
            trainable = (
                any(pref in name for pref in keep_prefixes)
                or "encoder.LayerNorm" in name
                or "rel_embeddings" in name
                or "classifier" in name
                or "pooler" in name
            )
            param.requires_grad = trainable
        trainable_cnt = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_cnt = sum(p.numel() for p in self.parameters())
        return trainable_cnt, total_cnt

    def _scalar_mix_hidden_states(
        self, hidden_states: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        avail = hidden_states[-self.num_mix_layers :]
        n_avail = len(avail)
        weights = torch.softmax(self.layer_mix_logits[-n_avail:], dim=0)
        stacked = torch.stack(list(avail), dim=0)  # [M, B, L, H]
        return torch.sum(weights.view(n_avail, 1, 1, 1) * stacked, dim=0)

    def _compute_comatch_signal(
        self,
        mixed_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        token_type_ids: torch.Tensor | None,
        num_options: int,
        chunks_per_option: int,
    ) -> torch.Tensor:
        """Compute zero-parameter differential token-to-passage Cosine MaxSim signal `[5]`."""
        premise_mask, hyp_mask = compute_segment_masks(
            input_ids,
            attention_mask,
            token_type_ids=token_type_ids,
            sep_token_id=self.sep_token_id,
        )
        h_norm = F.normalize(mixed_hidden.float(), p=2, dim=-1, eps=1e-8)
        sim = torch.bmm(h_norm, h_norm.transpose(1, 2))  # [B, L, L]
        sim = sim.masked_fill(~premise_mask.unsqueeze(1), -1e4)
        max_sim = sim.max(dim=-1).values  # [B, L]

        has_premise = premise_mask.any(dim=-1, keepdim=True)
        valid_hyp = hyp_mask & has_premise
        max_sim = max_sim.masked_fill(~valid_hyp, 0.0)
        hyp_counts = valid_hyp.sum(dim=-1).clamp_min(1).to(max_sim.dtype)
        pair_comatch = max_sim.sum(dim=-1) / hyp_counts

        chunk_comatch = pair_comatch.view(num_options, chunks_per_option)
        pooled_comatch = torch.logsumexp(chunk_comatch, dim=-1) - math.log(
            float(max(1, chunks_per_option))
        )
        # Center across options so co-matching adds zero constant bias shift
        return pooled_comatch - pooled_comatch.mean()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        token_type_ids: torch.Tensor | None = None,
        num_options: int = 5,
        chunks_per_option: int = 3,
    ) -> torch.Tensor:
        """Forward pass mapping `[5*K, L]` evidence pairs to `[5]` option logits."""
        backbone_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True,
        }
        if token_type_ids is not None:
            backbone_kwargs["token_type_ids"] = token_type_ids

        try:
            outputs = self.backbone(**backbone_kwargs)
        except TypeError:
            backbone_kwargs.pop("token_type_ids", None)
            outputs = self.backbone(**backbone_kwargs)

        logits_flat = outputs.logits
        logits = logits_flat.view(num_options, chunks_per_option, -1)
        chunk_scores = logits[..., self.entail_idx] - logits[..., self.contra_idx]
        base_nli = torch.logsumexp(chunk_scores, dim=-1)

        mixed_hidden = self._scalar_mix_hidden_states(outputs.hidden_states)

        comatch_score = self._compute_comatch_signal(
            mixed_hidden,
            input_ids,
            attention_mask,
            token_type_ids=token_type_ids,
            num_options=num_options,
            chunks_per_option=chunks_per_option,
        )

        # NLI-weighted CLS pooling -> d=64 projection -> relative-to-mean contrast
        chunk_weights = torch.softmax(chunk_scores.detach(), dim=-1).unsqueeze(-1)
        cls_mix = mixed_hidden[:, 0, :].view(num_options, chunks_per_option, -1)
        opt_cls = torch.sum(chunk_weights * cls_mix, dim=1)  # [5, H]

        h = self.low_rank_proj(opt_cls)  # [5, d]
        if num_options > 1:
            h_sum = h.sum(dim=0, keepdim=True)
            other_mean = (h_sum - h) / float(num_options - 1)
            c = h - other_mean
        else:
            c = torch.zeros_like(h)

        pair_feat = torch.cat([h, c, h * c], dim=-1)  # [5, 3*d]
        gate = torch.sigmoid(self.contrast_gate_proj(pair_feat))
        update = self.contrast_mlp(pair_feat)
        fused = h + gate * update

        delta = torch.stack(
            [self.delta_head(drop(fused)).squeeze(-1) for drop in self.ms_dropouts],
            dim=0,
        ).mean(dim=0)

        combined: torch.Tensor = (
            self.nli_scale * base_nli
            + self.comatch_gate * comatch_score
            + self.contrast_gate * delta
        )
        return combined


def _extract_layer_index(param_name: str) -> int | None:
    marker = "encoder.layer."
    if marker not in param_name:
        return None
    tail = param_name.split(marker, 1)[1]
    idx_str = tail.split(".", 1)[0]
    return int(idx_str) if idx_str.isdigit() else None


def _is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    return (
        param.ndim <= 1
        or name.endswith(".bias")
        or "LayerNorm" in name
        or "layernorm" in name
    )


_GATE_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "comatch_gate",
        "contrast_gate",
        "nli_scale",
        "layer_mix_logits",
    }
)


def _release_vram() -> None:
    """Run Python GC and empty CUDA cache to avoid VRAM fragmentation across folds."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Atomically write a PyTorch checkpoint via a temporary file + `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _optimizer_state_to_device(
    state_dict: dict[str, Any],
    target_device: torch.device,
) -> dict[str, Any]:
    """Copy optimizer state dict while placing tensor slots on `target_device`."""
    moved_state: dict[Any, dict[str, Any]] = {}
    for param_id, slot in state_dict.get("state", {}).items():
        moved_slot: dict[str, Any] = {}
        for k, v in slot.items():
            if isinstance(v, torch.Tensor):
                # PyTorch AdamW expects scalar `step` tensor on CPU unless capturable=True
                dst = (
                    torch.device("cpu")
                    if (k == "step" and target_device.type != "cpu" and v.device.type == "cpu")
                    else target_device
                )
                moved_slot[k] = v.detach().to(dst).clone()
            else:
                moved_slot[k] = v
        moved_state[param_id] = moved_slot
    return {
        "state": moved_state,
        "param_groups": [
            {k: (list(v) if isinstance(v, list) else v) for k, v in grp.items()}
            for grp in state_dict.get("param_groups", [])
        ],
    }


def build_llrd_optimizer_param_groups(
    net: CoMatchingOptionContrastNet,
    *,
    backbone_lr: float = 2e-5,
    head_lr: float = 1e-4,
    gate_lr: float = 3e-3,
    llrd: float = 0.90,
    keep_last_n_layers: int = 4,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build AdamW param groups with LLRD, contrast head LR, and dedicated zero-decay gate LR."""
    total_layers = int(getattr(getattr(net.backbone, "config", None), "num_hidden_layers", 12))
    grouped: dict[tuple[float, float], list[torch.Tensor]] = {}

    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if name in _GATE_PARAM_NAMES:
            lr = gate_lr
            wd = 0.0
        elif not name.startswith("backbone."):
            lr = head_lr
            wd = 0.0 if _is_no_decay_param(name, param) else weight_decay
        else:
            wd = 0.0 if _is_no_decay_param(name, param) else weight_decay
            layer_idx = _extract_layer_index(name)
            if layer_idx is not None:
                depth = max(0, (total_layers - 1) - layer_idx)
                lr = backbone_lr * (llrd**depth)
            elif "rel_embeddings" in name or "embeddings" in name:
                depth = max(1, keep_last_n_layers)
                lr = backbone_lr * (llrd**depth)
            else:
                lr = backbone_lr
        grouped.setdefault((lr, wd), []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in sorted(grouped.items(), key=lambda kv: (-kv[0][0], kv[0][1]))
    ]


def extract_comatch_delta_state(net: CoMatchingOptionContrastNet) -> dict[str, torch.Tensor]:
    """Extract only trainable parameters cast to FP16 on CPU (~56 MB for DeBERTa-v3-base)."""
    return {
        name: param.detach().cpu().half().clone()
        for name, param in net.named_parameters()
        if param.requires_grad
    }


def load_comatch_delta_checkpoint(
    delta_ckpt_path: Path,
    device: torch.device | None = None,
) -> tuple[CoMatchingOptionContrastNet, Any, dict[str, Any]]:
    """Load pretrained HF NLI backbone in FP32 and overlay FP32-cast FP16 delta checkpoint."""
    if not delta_ckpt_path.is_file():
        raise FileNotFoundError(f"Delta checkpoint not found: {delta_ckpt_path}")
    ckpt = torch.load(delta_ckpt_path, map_location="cpu", weights_only=False)
    backbone_name = str(ckpt["backbone_name"])
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    net = CoMatchingOptionContrastNet(
        backbone,
        num_mix_layers=int(ckpt.get("num_mix_layers", 4)),
        contrast_dim=int(ckpt.get("contrast_dim", 64)),
        num_dropout_samples=int(ckpt.get("num_dropout_samples", 5)),
        dropout=float(ckpt.get("dropout", 0.2)),
        sep_token_id=ckpt.get("sep_token_id", tokenizer.sep_token_id),
    ).float()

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


def _encode_pairs(
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    max_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    enc = tokenizer(
        pairs,
        padding=True,
        truncation="only_first",
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    raw_tt = enc.get("token_type_ids")
    token_type_ids = raw_tt.to(device) if raw_tt is not None else None
    return input_ids, attention_mask, token_type_ids


@torch.no_grad()
def predict_comatch_logits(
    net: CoMatchingOptionContrastNet,
    tokenizer: Any,
    questions: Sequence[MCQQuestion],
    raw_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    device: torch.device,
    *,
    top_k_chunks: int = 3,
    max_length: int = 512,
    max_window_words: int = 240,
    c1_rank_bonus: float = 0.15,
) -> np.ndarray:
    """Compute `[N, 5]` logits using `raw_chunks_by_qid` and chunk-aware signature dedup."""
    net.eval()
    sig_cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
    outputs: list[np.ndarray] = []

    for q in questions:
        chunks = raw_chunks_by_qid.get(q.question_id, [])
        chunk_key = tuple(str(ch.get("chunk_id", "")) for ch in chunks[: max(top_k_chunks, 5)])
        cache_key = (question_signature(q), chunk_key)
        if cache_key not in sig_cache:
            pairs = select_comatch_evidence_pairs(
                q,
                chunks,
                top_k_chunks=top_k_chunks,
                max_window_words=max_window_words,
                c1_rank_bonus=c1_rank_bonus,
            )
            input_ids, attention_mask, token_type_ids = _encode_pairs(
                tokenizer, pairs, max_length=max_length, device=device
            )
            logits = net(
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
                num_options=len(OPTION_LETTERS),
                chunks_per_option=top_k_chunks,
            )
            sig_cache[cache_key] = logits.detach().float().cpu().numpy().astype(np.float32)
        outputs.append(sig_cache[cache_key])

    if not outputs:
        return np.zeros((0, len(OPTION_LETTERS)), dtype=np.float32)
    return np.stack(outputs, axis=0)


def _align_zeroshot_teacher(
    cleaned_q: MCQQuestion,
    orig_clean_q: MCQQuestion,
    orig_zs_logits: np.ndarray,
) -> np.ndarray:
    """Align precomputed zero-shot teacher logits `[5]` after option-slot permutation."""
    used_orig: set[int] = set()
    aligned: list[float] = []
    for opt in OPTION_LETTERS:
        target_text = cleaned_q.options[opt]
        matched_idx = next(
            (
                i
                for i, orig_opt in enumerate(OPTION_LETTERS)
                if i not in used_orig and orig_clean_q.options[orig_opt] == target_text
            ),
            None,
        )
        if matched_idx is None:
            raise ValueError(
                f"Option mismatch aligning zero-shot teacher for question {cleaned_q.question_id!r}."
            )
        used_orig.add(matched_idx)
        aligned.append(float(orig_zs_logits[matched_idx]))
    return np.asarray(aligned, dtype=np.float32)


def _ensure_zeroshot_cache(
    cfg: CoMatchTrainingConfig,
    train_clean_eval: Sequence[MCQQuestion],
    test_clean_eval: Sequence[MCQQuestion],
    train_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    test_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    output_dir: Path,
    device: torch.device,
    *,
    resume: bool,
) -> tuple[np.ndarray, np.ndarray]:
    zs_tr_path = output_dir / "zeroshot_train.npz"
    zs_te_path = output_dir / "zeroshot_test.npz"
    expected_tr_ids = [q.question_id for q in train_clean_eval]
    expected_te_ids = [q.question_id for q in test_clean_eval]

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

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(cfg.backbone_name).float()
    net = CoMatchingOptionContrastNet(
        backbone,
        num_mix_layers=cfg.num_mix_layers,
        contrast_dim=cfg.contrast_dim,
        num_dropout_samples=cfg.num_dropout_samples,
        dropout=cfg.dropout,
        sep_token_id=tokenizer.sep_token_id,
    ).to(device=device, dtype=torch.float32)
    net.eval()

    tr_logits = predict_comatch_logits(
        net,
        tokenizer,
        train_clean_eval,
        train_chunks_by_qid,
        device,
        top_k_chunks=cfg.top_k_chunks,
        max_length=cfg.max_length,
        max_window_words=cfg.max_window_words,
        c1_rank_bonus=cfg.c1_rank_bonus,
    )
    te_logits = predict_comatch_logits(
        net,
        tokenizer,
        test_clean_eval,
        test_chunks_by_qid,
        device,
        top_k_chunks=cfg.top_k_chunks,
        max_length=cfg.max_length,
        max_window_words=cfg.max_window_words,
        c1_rank_bonus=cfg.c1_rank_bonus,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(zs_tr_path, ids=np.array(expected_tr_ids), logits=tr_logits)
    np.savez(zs_te_path, ids=np.array(expected_te_ids), logits=te_logits)

    del net, backbone
    _release_vram()
    return tr_logits, te_logits


def _train_single_fold(
    fold: int,
    fold_train_raw: list[MCQQuestion],
    fold_val_clean: list[MCQQuestion],
    test_clean_eval: list[MCQQuestion],
    train_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    test_chunks_by_qid: Mapping[str, list[dict[str, Any]]],
    clean_eval_by_qid: Mapping[str, MCQQuestion],
    zs_logits_by_qid: Mapping[str, np.ndarray],
    canonical_rep_qids: set[str],
    pipeline: MCQPreprocessingPipeline,
    fold_dir: Path,
    cfg: CoMatchTrainingConfig,
    device: torch.device,
    *,
    resume: bool = False,
    resume_ckpt: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fold_seed = cfg.seed + fold
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)

    # Strict train-only preprocessing & slot balancing inside the fold
    train_batch = pipeline.fit_transform_train(fold_train_raw)
    train_qs = train_batch.questions
    train_weights = train_batch.sample_weights
    val_canonical = [q for q in fold_val_clean if q.question_id in canonical_rep_qids]
    if not val_canonical:
        val_canonical = select_canonical_representatives(fold_val_clean)

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(cfg.backbone_name).float()
    if cfg.grad_checkpointing and hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()

    net = CoMatchingOptionContrastNet(
        backbone,
        num_mix_layers=cfg.num_mix_layers,
        contrast_dim=cfg.contrast_dim,
        num_dropout_samples=cfg.num_dropout_samples,
        dropout=cfg.dropout,
        sep_token_id=tokenizer.sep_token_id,
    ).to(device=device, dtype=torch.float32)

    trainable_cnt, total_cnt = net.freeze_backbone_except_last_n(
        keep_last_n=cfg.keep_last_n_layers
    )
    print(
        f"[CoMatch][Fold {fold}] Initialized {cfg.backbone_name}: {trainable_cnt}/{total_cnt} "
        f"trainable | train_clean={len(train_qs)} (from {len(fold_train_raw)} raw) | "
        f"val={len(fold_val_clean)} (canonical={len(val_canonical)})",
        flush=True,
    )

    def _eval_val_canonical(model: CoMatchingOptionContrastNet) -> dict[str, float]:
        val_logits = predict_comatch_logits(
            model,
            tokenizer,
            val_canonical,
            train_chunks_by_qid,
            device,
            top_k_chunks=cfg.top_k_chunks,
            max_length=cfg.max_length,
            max_window_words=cfg.max_window_words,
            c1_rank_bonus=cfg.c1_rank_bonus,
        )
        by_qid = {q.question_id: val_logits[i] for i, q in enumerate(val_canonical)}
        return compute_oof_metrics(
            val_canonical, by_qid, canonical_rep_qids=canonical_rep_qids
        )["canonical"]

    fold_dir.mkdir(parents=True, exist_ok=True)
    delta_path = fold_dir / "best_delta.pt"
    last_ckpt_path = fold_dir / "last_checkpoint.pt"
    sep_token_id = net.sep_token_id

    def _save_delta(state: dict[str, torch.Tensor], best_map3: float) -> None:
        _atomic_torch_save(
            {
                "backbone_name": cfg.backbone_name,
                "fold": fold,
                "keep_last_n_layers": cfg.keep_last_n_layers,
                "top_k_chunks": cfg.top_k_chunks,
                "max_length": cfg.max_length,
                "max_window_words": cfg.max_window_words,
                "c1_rank_bonus": cfg.c1_rank_bonus,
                "num_mix_layers": cfg.num_mix_layers,
                "contrast_dim": cfg.contrast_dim,
                "num_dropout_samples": cfg.num_dropout_samples,
                "dropout": cfg.dropout,
                "sep_token_id": sep_token_id,
                "best_val_canonical_map3": best_map3,
                "delta_state_dict": state,
            },
            delta_path,
        )

    param_groups = build_llrd_optimizer_param_groups(
        net,
        backbone_lr=cfg.backbone_lr,
        head_lr=cfg.head_lr,
        gate_lr=cfg.gate_lr,
        llrd=cfg.llrd,
        keep_last_n_layers=cfg.keep_last_n_layers,
    )
    orig_initial_lrs = [float(g["lr"]) for g in param_groups]
    optimizer = torch.optim.AdamW(param_groups)
    updates_per_epoch = max(1, math.ceil(len(train_qs) / cfg.grad_accum_steps))
    total_updates = updates_per_epoch * cfg.epochs
    warmup_steps = int(round(cfg.warmup_ratio * total_updates))

    active_ckpt = resume_ckpt
    if resume and active_ckpt is None and last_ckpt_path.is_file():
        active_ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)

    resumed_from_epoch = False
    if resume and active_ckpt is not None:
        ckpt_epoch = int(active_ckpt["epoch"])
        ckpt_planned = int(active_ckpt.get("planned_epochs", ckpt_epoch))
        delta_fp32 = {k: v.float() for k, v in active_ckpt["delta_state_dict"].items()}
        _, unexpected = net.load_state_dict(delta_fp32, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in {last_ckpt_path}: {unexpected}")

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_updates,
        )
        restored_opt = _optimizer_state_to_device(active_ckpt["optimizer_state_dict"], device)
        optimizer.load_state_dict(restored_opt)

        if cfg.epochs == ckpt_planned and "scheduler_state_dict" in active_ckpt:
            scheduler.load_state_dict(active_ckpt["scheduler_state_dict"])
            for grp, lr_val in zip(
                optimizer.param_groups, scheduler.get_last_lr(), strict=True
            ):
                grp["lr"] = lr_val
        elif cfg.epochs > ckpt_planned:
            remaining_epochs = max(1, cfg.epochs - ckpt_epoch)
            remaining_updates = updates_per_epoch * remaining_epochs
            for grp, init_lr in zip(optimizer.param_groups, orig_initial_lrs, strict=True):
                ext_lr = 0.35 * init_lr
                grp["lr"] = ext_lr
                grp["initial_lr"] = ext_lr
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=0,
                num_training_steps=remaining_updates,
            )

        if "rng_bit_generator_state" in active_ckpt:
            rng.bit_generator.state = active_ckpt["rng_bit_generator_state"]

        best_val_map3 = float(active_ckpt["best_val_canonical_map3"])
        history = list(active_ckpt.get("history", []))
        prior_elapsed_s = float(active_ckpt.get("elapsed_s", 0.0))
        start_epoch = ckpt_epoch + 1
        resumed_from_epoch = True
        if not delta_path.is_file():
            _save_delta(extract_comatch_delta_state(net), best_val_map3)
        print(
            f"[CoMatch][Fold {fold}] Resumed checkpoint from epoch={ckpt_epoch} "
            f"(planned={ckpt_planned} -> target={cfg.epochs}) | "
            f"best_val_map3={best_val_map3:.4f} | next_epoch={start_epoch}",
            flush=True,
        )
    else:
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_updates,
        )
        zero_shot_val = _eval_val_canonical(net)
        best_val_map3 = float(zero_shot_val["map3"])
        best_delta = extract_comatch_delta_state(net)
        print(f"[CoMatch][Fold {fold}] Epoch 0 | val_canonical={zero_shot_val}", flush=True)
        _save_delta(best_delta, best_val_map3)
        history = [{"epoch": 0, "val_canonical": zero_shot_val}]
        prior_elapsed_s = 0.0
        start_epoch = 1

    # Pre-align precomputed zero-shot teacher logits to each post-permutation training question
    aligned_teacher_by_idx: list[np.ndarray] = [
        _align_zeroshot_teacher(
            q,
            clean_eval_by_qid[q.question_id],
            zs_logits_by_qid[q.question_id],
        )
        for q in train_qs
    ]

    t0 = time.perf_counter()
    temp = cfg.kl_temperature

    for epoch in range(start_epoch, cfg.epochs + 1):
        net.train()
        order = rng.permutation(len(train_qs)).tolist()
        running_loss = 0.0
        running_ce = 0.0
        running_kl = 0.0
        optimizer.zero_grad()

        for step_idx, q_idx in enumerate(order, start=1):
            q = train_qs[q_idx]
            assert q.answer is not None
            sample_w = float(train_weights[q_idx])
            chunks = train_chunks_by_qid.get(q.question_id, [])
            pairs = select_comatch_evidence_pairs(
                q,
                chunks,
                top_k_chunks=cfg.top_k_chunks,
                max_window_words=cfg.max_window_words,
                c1_rank_bonus=cfg.c1_rank_bonus,
            )
            input_ids, attention_mask, token_type_ids = _encode_pairs(
                tokenizer, pairs, max_length=cfg.max_length, device=device
            )
            logits = net(
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
                num_options=len(OPTION_LETTERS),
                chunks_per_option=cfg.top_k_chunks,
            )
            target_idx = OPTION_LETTERS.index(q.answer)
            target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)

            ce_loss = F.cross_entropy(
                logits.unsqueeze(0),
                target_tensor,
                label_smoothing=cfg.label_smoothing,
            )
            if cfg.beta_kl > 0.0:
                teacher_logits = torch.tensor(
                    aligned_teacher_by_idx[q_idx], dtype=torch.float32, device=device
                ).unsqueeze(0)
                log_p_student = F.log_softmax(logits.unsqueeze(0) / temp, dim=-1)
                p_teacher = F.softmax(teacher_logits / temp, dim=-1)
                kl_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temp * temp)
                step_loss = sample_w * (ce_loss + cfg.beta_kl * kl_loss)
                running_kl += float(kl_loss.item())
            else:
                step_loss = sample_w * ce_loss

            (step_loss / cfg.grad_accum_steps).backward()
            running_loss += float(step_loss.item())
            running_ce += float(ce_loss.item())

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_metrics = _eval_val_canonical(net)
        n_steps = max(1, len(order))
        avg_loss = round(running_loss / n_steps, 4)
        avg_ce = round(running_ce / n_steps, 4)
        avg_kl = round(running_kl / n_steps, 4)
        elapsed = round(prior_elapsed_s + (time.perf_counter() - t0), 1)
        print(
            f"[CoMatch][Fold {fold}] Epoch {epoch}/{cfg.epochs} | "
            f"loss={avg_loss:.4f} (ce={avg_ce:.4f}, kl={avg_kl:.4f}) | "
            f"nli_scale={float(net.nli_scale.item()):.3f} "
            f"cm_gate={float(net.comatch_gate.item()):.4f} "
            f"ct_gate={float(net.contrast_gate.item()):.4f} | "
            f"val_canonical={val_metrics} | elapsed={elapsed:.1f}s",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "train_ce": avg_ce,
                "train_kl": avg_kl,
                "nli_scale": round(float(net.nli_scale.item()), 4),
                "comatch_gate": round(float(net.comatch_gate.item()), 4),
                "contrast_gate": round(float(net.contrast_gate.item()), 4),
                "val_canonical": val_metrics,
            }
        )

        epoch_delta = extract_comatch_delta_state(net)
        if float(val_metrics["map3"]) >= best_val_map3:
            best_val_map3 = float(val_metrics["map3"])
            _save_delta(epoch_delta, best_val_map3)

        _atomic_torch_save(
            {
                "epoch": epoch,
                "planned_epochs": cfg.epochs,
                "delta_state_dict": epoch_delta,
                "optimizer_state_dict": _optimizer_state_to_device(
                    optimizer.state_dict(), torch.device("cpu")
                ),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_bit_generator_state": rng.bit_generator.state,
                "best_val_canonical_map3": best_val_map3,
                "history": history,
                "elapsed_s": elapsed,
            },
            last_ckpt_path,
        )

    del net, optimizer, scheduler
    _release_vram()

    best_net, best_tok, _ = load_comatch_delta_checkpoint(delta_path, device=device)
    oof_logits = predict_comatch_logits(
        best_net,
        best_tok,
        fold_val_clean,
        train_chunks_by_qid,
        device,
        top_k_chunks=cfg.top_k_chunks,
        max_length=cfg.max_length,
        max_window_words=cfg.max_window_words,
        c1_rank_bonus=cfg.c1_rank_bonus,
    )
    test_logits = predict_comatch_logits(
        best_net,
        best_tok,
        test_clean_eval,
        test_chunks_by_qid,
        device,
        top_k_chunks=cfg.top_k_chunks,
        max_length=cfg.max_length,
        max_window_words=cfg.max_window_words,
        c1_rank_bonus=cfg.c1_rank_bonus,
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
        ids=np.array([q.question_id for q in test_clean_eval]),
        logits=test_logits,
    )

    oof_metrics = compute_oof_metrics(
        fold_val_clean,
        {q.question_id: oof_logits[i] for i, q in enumerate(fold_val_clean)},
        canonical_rep_qids=canonical_rep_qids,
    )
    print(f"[CoMatch][Fold {fold}] Complete | OOF={oof_metrics}", flush=True)

    del best_net, best_tok
    _release_vram()

    return {
        "fold": fold,
        "resumed": resumed_from_epoch,
        "delta_checkpoint": str(delta_path),
        "last_checkpoint": str(last_ckpt_path),
        "trainable_params": trainable_cnt,
        "total_params": total_cnt,
        "best_val_canonical_map3": best_val_map3,
        "oof_metrics": oof_metrics,
        "train_preprocessing_audit": train_batch.audit_report,
        "elapsed_s": round(prior_elapsed_s + (time.perf_counter() - t0), 1),
        "history": history,
    }


def run_comatch_5fold_cv(
    train_questions: list[MCQQuestion],
    test_questions: list[MCQQuestion],
    context_cache: RAGContextCache,
    output_dir: Path,
    *,
    config: CoMatchTrainingConfig | None = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    resume: bool = False,
    expected_test_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run resumable 5-fold StratifiedGroupKFold training and inference for CoMatchingOptionContrastNet."""
    cfg = config or CoMatchTrainingConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Bind train and test RawContextIndex SEPARATELY before cleaning/permutation
    train_ctx = RawContextIndex.from_questions(train_questions, context_cache)
    test_ctx = RawContextIndex.from_questions(test_questions, context_cache)
    raw_train_hits = sum(1 for q in train_questions if train_ctx.chunks_by_qid[q.question_id])
    raw_test_hits = sum(1 for q in test_questions if test_ctx.chunks_by_qid[q.question_id])
    print(
        f"[CoMatch] Bound raw RAGContextCache hits -> train={raw_train_hits}/{len(train_questions)} | "
        f"test={raw_test_hits}/{len(test_questions)}",
        flush=True,
    )

    # 2. Cluster and fold-split raw train rows while preserving canonical representative IDs
    clustered_raw, cluster_audit = assign_canonical_clusters(train_questions)
    cid_to_fold = assign_grouped_folds(clustered_raw, n_splits=cfg.n_splits, seed=cfg.seed)
    canonical_rep_qids = {
        q.question_id for q in select_canonical_representatives(clustered_raw)
    }

    # 3. Clean eval/teacher views once; train preprocessing runs strictly per fold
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
    clean_eval_by_qid = {q.question_id: q for q in train_clean_eval}

    # 4. Precompute frozen zero-shot NLI logits once (used for Epoch-0 audit + KL self-distillation)
    zs_tr_logits, _ = _ensure_zeroshot_cache(
        cfg,
        train_clean_eval,
        test_clean_eval,
        train_ctx.chunks_by_qid,
        test_ctx.chunks_by_qid,
        output_dir,
        device,
        resume=resume,
    )
    zs_logits_by_qid = {
        q.question_id: zs_tr_logits[idx] for idx, q in enumerate(train_clean_eval)
    }
    zeroshot_oof = compute_oof_metrics(
        train_clean_eval,
        zs_logits_by_qid,
        canonical_rep_qids=canonical_rep_qids,
    )
    print(f"[CoMatch] Epoch-0 zero-shot NLI baseline={zeroshot_oof}", flush=True)

    # 5. Train or resume requested folds
    fold_summaries: list[dict[str, Any]] = []
    for f in folds:
        if f < 0 or f >= cfg.n_splits:
            raise ValueError(f"Fold index {f} out of range for n_splits={cfg.n_splits}.")
        fold_dir = output_dir / f"fold_{f}"
        oof_p = fold_dir / "oof_logits.npz"
        test_p = fold_dir / "test_logits.npz"
        last_ckpt_p = fold_dir / "last_checkpoint.pt"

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

        last_ckpt: dict[str, Any] | None = None
        if resume and last_ckpt_p.is_file():
            last_ckpt = torch.load(last_ckpt_p, map_location="cpu", weights_only=False)

        has_fold_outputs = oof_p.is_file() and test_p.is_file()
        if (
            resume
            and has_fold_outputs
            and (last_ckpt is None or int(last_ckpt.get("epoch", 0)) >= cfg.epochs)
        ):
            oof_npz = np.load(oof_p, allow_pickle=False)
            oof_map = {
                str(qid): np.asarray(oof_npz["logits"][idx], dtype=np.float32)
                for idx, qid in enumerate(oof_npz["ids"])
            }
            oof_m = compute_oof_metrics(
                fold_val_clean, oof_map, canonical_rep_qids=canonical_rep_qids
            )
            print(f"[CoMatch][Fold {f}] Resumed existing logits | OOF={oof_m}", flush=True)
            fold_summaries.append(
                {
                    "fold": f,
                    "resumed": True,
                    "delta_checkpoint": str(fold_dir / "best_delta.pt"),
                    "oof_metrics": oof_m,
                }
            )
            continue

        fold_summaries.append(
            _train_single_fold(
                f,
                fold_train_raw,
                fold_val_clean,
                test_clean_eval,
                train_ctx.chunks_by_qid,
                test_ctx.chunks_by_qid,
                clean_eval_by_qid,
                zs_logits_by_qid,
                canonical_rep_qids,
                pipeline,
                fold_dir,
                cfg,
                device,
                resume=resume,
                resume_ckpt=last_ckpt,
            )
        )

    # 6. Aggregate completed folds into oof_logits.npz, test_logits_mean.npz, submission.csv, cv_report.json
    completed_folds: list[int] = []
    oof_logits_by_qid: dict[str, np.ndarray] = {}
    fold_test_normed: list[np.ndarray] = []
    test_ids_ref = [q.question_id for q in test_clean_eval]

    for f in range(cfg.n_splits):
        fold_dir = output_dir / f"fold_{f}"
        oof_p = fold_dir / "oof_logits.npz"
        test_p = fold_dir / "test_logits.npz"
        if not (oof_p.is_file() and test_p.is_file()):
            continue
        completed_folds.append(f)
        oof_npz = np.load(oof_p, allow_pickle=False)
        for idx, qid in enumerate(oof_npz["ids"]):
            oof_logits_by_qid[str(qid)] = np.asarray(oof_npz["logits"][idx], dtype=np.float32)

        test_npz = np.load(test_p, allow_pickle=False)
        t_map = {
            str(qid): np.asarray(test_npz["logits"][idx], dtype=np.float32)
            for idx, qid in enumerate(test_npz["ids"])
        }
        aligned_test = np.stack([t_map[qid] for qid in test_ids_ref], axis=0)
        fold_test_normed.append(z_normalize_logits(aligned_test))

    if not completed_folds:
        raise RuntimeError(f"No completed folds found in {output_dir}.")

    ordered_oof_qs = [q for q in train_clean_eval if q.question_id in oof_logits_by_qid]
    ordered_oof_logits = np.stack(
        [oof_logits_by_qid[q.question_id] for q in ordered_oof_qs], axis=0
    )
    np.savez(
        output_dir / "oof_logits.npz",
        ids=np.array([q.question_id for q in ordered_oof_qs]),
        logits=ordered_oof_logits,
        canonical_ids=np.array([q.canonical_id or "" for q in ordered_oof_qs]),
        answers=np.array([q.answer or "" for q in ordered_oof_qs]),
    )

    oof_overall = compute_oof_metrics(
        ordered_oof_qs,
        oof_logits_by_qid,
        canonical_rep_qids=canonical_rep_qids,
    )
    mean_test_logits = np.mean(fold_test_normed, axis=0).astype(np.float32)
    np.savez(
        output_dir / "test_logits_mean.npz",
        ids=np.array(test_ids_ref),
        logits=mean_test_logits,
    )

    sub_path = write_validated_submission(
        test_ids_ref,
        mean_test_logits,
        output_dir / "submission.csv",
        expected_ids=expected_test_ids,
    )

    report = {
        "architecture": "CoMatchingOptionContrastNet",
        "config": cfg.model_dump(),
        "raw_cache_hits": {"train": raw_train_hits, "test": raw_test_hits},
        "cluster_audit": cluster_audit,
        "zeroshot_oof": zeroshot_oof,
        "completed_folds": completed_folds,
        "oof_overall": oof_overall,
        "folds": fold_summaries,
        "artifacts": {
            "oof_logits": str(output_dir / "oof_logits.npz"),
            "test_logits_mean": str(output_dir / "test_logits_mean.npz"),
            "submission_csv": str(sub_path),
        },
    }
    report_path = output_dir / "cv_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[CoMatch] Aggregated OOF ({len(completed_folds)} folds): {oof_overall}", flush=True)
    print(f"[CoMatch] Wrote submission to {sub_path} and report to {report_path}", flush=True)
    return report
