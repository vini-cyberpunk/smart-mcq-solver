"""Self-contained CPU inference engine: INT8 CoMatch DeBERTa-v3-large + Gemma-4-E4B-it GGUF."""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .rag_engine import (
        OPTION_LETTERS,
        compute_option_idf_weights,
        strip_prompt_wrappers,
        tokenize_lexical,
    )
except ImportError:
    from rag_engine import (
        OPTION_LETTERS,
        compute_option_idf_weights,
        strip_prompt_wrappers,
        tokenize_lexical,
    )

DEFAULT_COMATCH_REPO = "vini-cyberpunk/smart-mcq-comatch-deberta-v3"
DEFAULT_COMATCH_FILENAME = "comatch_deberta_v3_large_v4/fold_0/best_delta.pt"
DEFAULT_GEMMA4_REPO = "ggml-org/gemma-4-E4B-it-GGUF"
DEFAULT_GEMMA4_FILENAME = "gemma-4-E4B-it-Q4_0.gguf"

# Exact v34c calibration parameters from Notebook 02 (nested 5-fold OOF on N=200 canonical)
DEFAULT_COMATCH_TEMPERATURE = 0.394814
DEFAULT_GEMMA4_TEMPERATURE = 0.448430
DEFAULT_COMATCH_WEIGHT = 0.349129
DEFAULT_GEMMA4_WEIGHT = 0.650871


def z_normalize_logits_1d(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Apply zero-mean unit-variance normalization across 5 option logits."""
    arr = np.asarray(logits, dtype=np.float64)
    mean = float(np.mean(arr))
    std = max(float(np.std(arr)), 1e-6)
    return (arr - mean) / std


def log_softmax_1d(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Numerically stable 1D log-softmax."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    return shifted - float(np.log(np.sum(np.exp(shifted))))


def softmax_1d(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Numerically stable 1D softmax."""
    return np.exp(log_softmax_1d(logits))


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
        score = sum(token_weights.get(t, 0.0) for t in win_uni) + 1.5 * sum(
            bigram_weights.get(bg, 0.0) for bg in win_bi
        )
        if score > best_score:
            best_score = score
            best_idx = start
    return " ".join(words[best_idx : best_idx + max_words])


def select_comatch_evidence_pairs(
    prompt: str,
    options: Mapping[str, str],
    chunks: Sequence[Mapping[str, Any]],
    *,
    top_k_chunks: int = 3,
    max_window_words: int = 240,
    c1_rank_bonus: float = 0.15,
) -> list[tuple[str, str]]:
    """Build `(premise, hypothesis)` pairs matching CoMatch training evidence selection."""
    clean_q = strip_prompt_wrappers(prompt, lowercase=False).strip()
    q_toks = set(tokenize_lexical(clean_q))
    uni_w, bi_w = compute_option_idf_weights(options)

    def _hyp(opt: str) -> str:
        return f"{clean_q} {str(options[opt]).strip()}"

    if not chunks:
        return [("", _hyp(opt)) for opt in OPTION_LETTERS for _ in range(top_k_chunks)]

    pairs: list[tuple[str, str]] = []
    for opt in OPTION_LETTERS:
        hyp = _hyp(opt)
        opt_toks = tokenize_lexical(str(options[opt]))
        opt_uni = set(opt_toks)
        opt_bi = set(zip(opt_toks, opt_toks[1:], strict=False))

        local_uni_w: dict[str, float] = {t: 0.4 for t in q_toks}
        for t in opt_uni:
            local_uni_w[t] = max(local_uni_w.get(t, 0.0), uni_w.get(t, 1.0))
        local_bi_w: dict[tuple[str, str], float] = {bg: bi_w.get(bg, 1.0) for bg in opt_bi}
        denom = max(1e-6, sum(local_uni_w.values()) + 1.5 * sum(local_bi_w.values()))

        scored_chunks: list[tuple[float, int, Mapping[str, Any]]] = []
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

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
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


def _resolve_nli_indices(model: nn.Module) -> tuple[int, int]:
    config = getattr(model, "config", None)
    id2label = getattr(config, "id2label", None) or {}
    normalized = {int(k): str(v).lower() for k, v in id2label.items()}
    contra_idx = next((idx for idx, lbl in normalized.items() if "contra" in lbl), None)
    entail_idx = next((idx for idx, lbl in normalized.items() if "entail" in lbl), None)
    if contra_idx is not None and entail_idx is not None:
        return contra_idx, entail_idx
    label2id = getattr(config, "label2id", None) or {}
    norm_l2i = {str(k).lower(): int(v) for k, v in label2id.items()}
    if "contradiction" in norm_l2i and "entailment" in norm_l2i:
        return norm_l2i["contradiction"], norm_l2i["entailment"]
    num_labels = int(getattr(config, "num_labels", 3))
    if num_labels == 3:
        return 0, 2
    return 0, 1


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
        return valid & (token_type_ids == 0), valid & (token_type_ids == 1)

    if sep_token_id is not None and bool((input_ids == sep_token_id).any().item()):
        sep_cumsum = (input_ids == sep_token_id).cumsum(dim=1)
        return valid & (sep_cumsum == 0), valid & (sep_cumsum == 1)

    empty = torch.zeros_like(valid, dtype=torch.bool)
    return empty, empty


class CoMatchingOptionContrastNet(nn.Module):
    """Exact mirror of `CoMatchingOptionContrastNet` for standalone HF Space inference."""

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
        self.contra_idx, self.entail_idx = _resolve_nli_indices(backbone)

        in_dim = hidden_size or int(getattr(cfg, "hidden_size", 768))
        self.num_mix_layers = max(1, num_mix_layers)
        self.contrast_dim = contrast_dim
        self.sep_token_id = (
            sep_token_id if sep_token_id is not None else getattr(cfg, "sep_token_id", None)
        )

        self.layer_mix_logits = nn.Parameter(torch.zeros(self.num_mix_layers))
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
        self.nli_scale = nn.Parameter(torch.tensor(1.0))
        self.comatch_gate = nn.Parameter(torch.tensor(0.0))
        self.contrast_gate = nn.Parameter(torch.tensor(0.0))

    def _scalar_mix_hidden_states(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        avail = hidden_states[-self.num_mix_layers :]
        n_avail = len(avail)
        weights = torch.softmax(self.layer_mix_logits[-n_avail:], dim=0)
        stacked = torch.stack(list(avail), dim=0)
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
        premise_mask, hyp_mask = compute_segment_masks(
            input_ids,
            attention_mask,
            token_type_ids=token_type_ids,
            sep_token_id=self.sep_token_id,
        )
        h_norm = F.normalize(mixed_hidden.float(), p=2, dim=-1, eps=1e-8)
        sim = torch.bmm(h_norm, h_norm.transpose(1, 2))
        sim = sim.masked_fill(~premise_mask.unsqueeze(1), -1e4)
        max_sim = sim.max(dim=-1).values

        has_premise = premise_mask.any(dim=-1, keepdim=True)
        valid_hyp = hyp_mask & has_premise
        max_sim = max_sim.masked_fill(~valid_hyp, 0.0)
        hyp_counts = valid_hyp.sum(dim=-1).clamp_min(1).to(max_sim.dtype)
        pair_comatch = max_sim.sum(dim=-1) / hyp_counts

        chunk_comatch = pair_comatch.view(num_options, chunks_per_option)
        pooled_comatch = torch.logsumexp(chunk_comatch, dim=-1) - math.log(
            float(max(1, chunks_per_option))
        )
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

        logits = outputs.logits.view(num_options, chunks_per_option, -1)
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

        chunk_weights = torch.softmax(chunk_scores.detach(), dim=-1).unsqueeze(-1)
        cls_mix = mixed_hidden[:, 0, :].view(num_options, chunks_per_option, -1)
        opt_cls = torch.sum(chunk_weights * cls_mix, dim=1)

        h = self.low_rank_proj(opt_cls)
        if num_options > 1:
            h_sum = h.sum(dim=0, keepdim=True)
            c = h - (h_sum - h) / float(num_options - 1)
        else:
            c = torch.zeros_like(h)

        pair_feat = torch.cat([h, c, h * c], dim=-1)
        gate = torch.sigmoid(self.contrast_gate_proj(pair_feat))
        fused = h + gate * self.contrast_mlp(pair_feat)

        delta = torch.stack(
            [self.delta_head(drop(fused)).squeeze(-1) for drop in self.ms_dropouts],
            dim=0,
        ).mean(dim=0)

        return (
            self.nli_scale * base_nli
            + self.comatch_gate * comatch_score
            + self.contrast_gate * delta
        )


@dataclass
class CoMatchBundle:
    """Loaded INT8 CoMatch DeBERTa-v3-large model, tokenizer, and checkpoint hyperparameters."""

    model: CoMatchingOptionContrastNet
    tokenizer: Any
    backbone_name: str
    top_k_chunks: int
    max_length: int
    max_window_words: int
    c1_rank_bonus: float
    quantized_int8: bool


def load_comatch_encoder_cpu(
    delta_ckpt_path: Path | None = None,
    *,
    repo_id: str = DEFAULT_COMATCH_REPO,
    filename: str = DEFAULT_COMATCH_FILENAME,
    quantize_int8: bool = True,
    backbone: nn.Module | None = None,
    tokenizer: Any | None = None,
) -> CoMatchBundle:
    """Download/load CoMatch delta checkpoint, overlay weights cleanly, and quantize to INT8."""
    resolved_path = (
        Path(delta_ckpt_path)
        if delta_ckpt_path is not None
        else Path(hf_hub_download(repo_id=repo_id, filename=filename))
    )
    ckpt = torch.load(resolved_path, map_location="cpu", weights_only=False)
    backbone_name = str(ckpt["backbone_name"])
    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(backbone_name)
    bb = (
        backbone
        if backbone is not None
        else AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    )

    net = CoMatchingOptionContrastNet(
        bb,
        num_mix_layers=int(ckpt.get("num_mix_layers", 4)),
        contrast_dim=int(ckpt.get("contrast_dim", 64)),
        num_dropout_samples=int(ckpt.get("num_dropout_samples", 5)),
        dropout=float(ckpt.get("dropout", 0.2)),
        sep_token_id=ckpt.get("sep_token_id", getattr(tok, "sep_token_id", None)),
    ).float()

    delta_fp32 = {k: v.float() for k, v in ckpt["delta_state_dict"].items()}
    expected_head = {name for name, _ in net.named_parameters() if not name.startswith("backbone.")}
    missing_head = expected_head - set(delta_fp32)
    if missing_head:
        raise RuntimeError(f"Delta checkpoint missing head parameters: {sorted(missing_head)}")
    _, unexpected = net.load_state_dict(delta_fp32, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected delta checkpoint keys: {unexpected}")

    net.eval()
    if quantize_int8:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            net = torch.ao.quantization.quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8)
        net.eval()

    return CoMatchBundle(
        model=net,
        tokenizer=tok,
        backbone_name=backbone_name,
        top_k_chunks=int(ckpt.get("top_k_chunks", 3)),
        max_length=int(ckpt.get("max_length", 512)),
        max_window_words=int(ckpt.get("max_window_words", 240)),
        c1_rank_bonus=float(ckpt.get("c1_rank_bonus", 0.15)),
        quantized_int8=quantize_int8,
    )


@torch.no_grad()
def score_comatch_cpu(
    bundle: CoMatchBundle,
    prompt: str,
    options: Mapping[str, str],
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, float]:
    """Run CPU forward pass for one 5-way MCQ and return `[5]` logits + elapsed seconds."""
    t0 = time.perf_counter()
    pairs = select_comatch_evidence_pairs(
        prompt,
        options,
        chunks,
        top_k_chunks=bundle.top_k_chunks,
        max_window_words=bundle.max_window_words,
        c1_rank_bonus=bundle.c1_rank_bonus,
    )
    enc = bundle.tokenizer(
        pairs,
        padding=True,
        truncation="only_first",
        max_length=bundle.max_length,
        return_tensors="pt",
    )
    tt = enc.get("token_type_ids")
    logits_t = bundle.model(
        enc["input_ids"],
        enc["attention_mask"],
        token_type_ids=tt,
        num_options=len(OPTION_LETTERS),
        chunks_per_option=bundle.top_k_chunks,
    )
    logits_np = logits_t.detach().float().cpu().numpy().astype(np.float64)
    return logits_np, round(time.perf_counter() - t0, 3)


def apply_cyclic_permutation(options: Mapping[str, str], shift: int) -> dict[str, str]:
    """Cyclically rotate option texts A..E by `shift` slots."""
    n = len(OPTION_LETTERS)
    s = shift % n
    return {OPTION_LETTERS[i]: str(options[OPTION_LETTERS[(i + s) % n]]) for i in range(n)}


def unpermute_logits(permuted_logits: Sequence[float] | np.ndarray, shift: int) -> np.ndarray:
    """Invert `apply_cyclic_permutation` back to canonical option indices."""
    arr = np.asarray(permuted_logits, dtype=np.float64)
    n = len(OPTION_LETTERS)
    s = shift % n
    restored = np.empty(n, dtype=np.float64)
    for new_i in range(n):
        restored[(new_i + s) % n] = arr[new_i]
    return restored


def format_gemma4_mcq_prompt(
    prompt: str,
    options: Mapping[str, str],
    chunks: Sequence[Mapping[str, Any]],
    *,
    max_context_words: int = 850,
    use_legacy_start_turn: bool = False,
) -> str:
    """Format Gemma-4 non-thinking MCQ prompt fitting comfortably within 2048 context."""
    clean_p = strip_prompt_wrappers(prompt, lowercase=False).strip()
    ctx_parts: list[str] = []
    words_used = 0
    for idx, ch in enumerate(chunks[:5], start=1):
        title = str(ch.get("title") or "Wikipedia").strip()
        text = str(ch.get("text") or "").strip()
        if not text:
            continue
        rem = max_context_words - words_used
        if rem <= 0:
            break
        toks = text.split()
        if len(toks) > rem:
            text = " ".join(toks[:rem])
            toks = text.split()
        words_used += len(toks)
        ctx_parts.append(f"[{idx}] {title}: {text}")

    ctx_block = "\n\n".join(ctx_parts) if ctx_parts else "No external reference passages retrieved."
    opt_block = "\n".join(f"{letter}. {str(options[letter]).strip()}" for letter in OPTION_LETTERS)

    sys_msg = (
        "You are a precision scientific MCQ solver. "
        "Reply with ONLY one capital letter from A, B, C, D, or E."
    )
    user_msg = (
        f"Reference Passages:\n{ctx_block}\n\n"
        f"Question:\n{clean_p}\n\n"
        f"Options:\n{opt_block}\n\n"
        "Respond with ONLY the single capital letter (A, B, C, D, or E) of the correct option."
    )
    if use_legacy_start_turn:
        return (
            f"<start_of_turn>user\n{sys_msg}\n\n{user_msg}<end_of_turn>\n"
            "<start_of_turn>model\n"
        )
    return (
        f"<|turn>system\n{sys_msg}<turn|>\n"
        f"<|turn>user\n{user_msg}<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
    )


def resolve_gguf_option_token_ids(llm: Any) -> list[int]:
    """Resolve single-token IDs for `A`, `B`, `C`, `D`, `E` inside a GGUF Llama instance."""
    ids: list[int] = []
    for letter in OPTION_LETTERS:
        cand = llm.tokenize(letter.encode("utf-8"), add_bos=False, special=False)
        if len(cand) != 1:
            spaced = llm.tokenize(f" {letter}".encode(), add_bos=False, special=False)
            if len(spaced) == 1:
                cand = spaced
            elif cand:
                cand = [cand[-1]]
            else:
                raise ValueError(f"Could not tokenize option '{letter}' via GGUF tokenizer.")
        ids.append(int(cand[0]))
    return ids


def _extract_last_token_vocab_logits(llm: Any) -> np.ndarray:
    """Fetch last-position vocabulary logits cleanly even when `logits_all=False`."""
    try:
        import llama_cpp

        ctx_wrapper = getattr(llm, "_ctx", None)
        ctx_ptr = getattr(ctx_wrapper, "ctx", None)
        if ctx_ptr is not None and hasattr(llama_cpp, "llama_get_logits_ith"):
            ptr = llama_cpp.llama_get_logits_ith(ctx_ptr, -1)
            if ptr:
                n_vocab = int(llm.n_vocab())
                return np.ctypeslib.as_array(ptr, shape=(n_vocab,)).astype(np.float64).copy()
    except Exception:
        pass

    eval_logits = getattr(llm, "eval_logits", None)
    if eval_logits is not None and len(eval_logits) > 0:
        return np.asarray(eval_logits[-1], dtype=np.float64).copy()

    scores = getattr(llm, "scores", None)
    if scores is not None and len(scores) > 0:
        n_tok = int(getattr(llm, "n_tokens", 1))
        pos = max(0, n_tok - 1) if n_tok <= len(scores) else -1
        return np.asarray(scores[pos], dtype=np.float64).copy()

    raise RuntimeError("Unable to extract last-token logits from llama_cpp.Llama instance.")


def load_gemma4_gguf_cpu(
    model_path: Path | None = None,
    *,
    repo_id: str = DEFAULT_GEMMA4_REPO,
    filename: str = DEFAULT_GEMMA4_FILENAME,
    n_ctx: int = 2048,
    n_threads: int = 2,
) -> Any:
    """Download/load quantized Gemma-4-E4B-it GGUF via llama-cpp-python for CPU inference."""
    from llama_cpp import Llama

    resolved = (
        Path(model_path)
        if model_path is not None
        else Path(hf_hub_download(repo_id=repo_id, filename=filename))
    )
    return Llama(
        model_path=str(resolved),
        n_ctx=n_ctx,
        n_threads=n_threads,
        logits_all=False,
        verbose=False,
    )


def score_gemma4_gguf_cpu(
    llm: Any,
    prompt: str,
    options: Mapping[str, str],
    chunks: Sequence[Mapping[str, Any]],
    *,
    tta_shifts: Sequence[int] = (0,),
    max_context_words: int = 850,
) -> tuple[np.ndarray, float]:
    """Run single-token [A..E] logit extraction on Gemma-4 GGUF (optional Cyclic TTA)."""
    if not tta_shifts:
        raise ValueError("tta_shifts must contain at least one cyclic shift.")
    t0 = time.perf_counter()
    opt_ids = resolve_gguf_option_token_ids(llm)
    meta = getattr(llm, "metadata", {}) or {}
    tmpl_str = str(meta.get("tokenizer.chat_template", ""))
    legacy_turn = bool(tmpl_str and "<|turn>" not in tmpl_str and "<start_of_turn>" in tmpl_str)
    n_ctx = int(llm.n_ctx()) if callable(getattr(llm, "n_ctx", None)) else 2048

    accum = np.zeros(len(OPTION_LETTERS), dtype=np.float64)
    for shift in tta_shifts:
        perm_opts = apply_cyclic_permutation(options, shift)
        ctx_limit = max_context_words
        rendered = format_gemma4_mcq_prompt(
            prompt,
            perm_opts,
            chunks,
            max_context_words=ctx_limit,
            use_legacy_start_turn=legacy_turn,
        )
        tokens = llm.tokenize(rendered.encode("utf-8"), add_bos=True, special=True)
        # Progressively shrink evidence word budget if custom question is long so n_ctx is safe
        while len(tokens) > n_ctx - 8 and ctx_limit > 100:
            ctx_limit = max(100, ctx_limit // 2)
            rendered = format_gemma4_mcq_prompt(
                prompt,
                perm_opts,
                chunks,
                max_context_words=ctx_limit,
                use_legacy_start_turn=legacy_turn,
            )
            tokens = llm.tokenize(rendered.encode("utf-8"), add_bos=True, special=True)
        if len(tokens) > n_ctx - 2:
            tokens = tokens[-(n_ctx - 2) :]

        llm.reset()
        llm.eval(tokens)
        vocab_logits = _extract_last_token_vocab_logits(llm)
        raw_5 = np.asarray([vocab_logits[tid] for tid in opt_ids], dtype=np.float64)
        accum += unpermute_logits(raw_5, shift)

    return accum / float(len(tta_shifts)), round(time.perf_counter() - t0, 3)


def combine_v34c_predictions(
    comatch_logits: np.ndarray,
    options: Mapping[str, str],
    *,
    gemma4_logits: np.ndarray | None = None,
    comatch_temp: float = DEFAULT_COMATCH_TEMPERATURE,
    gemma4_temp: float = DEFAULT_GEMMA4_TEMPERATURE,
    comatch_weight: float = DEFAULT_COMATCH_WEIGHT,
    gemma4_weight: float = DEFAULT_GEMMA4_WEIGHT,
) -> dict[str, Any]:
    """Compute calibrated probabilities and Top-3 MAP@3 ranking (`v34c` or CoMatch-only)."""
    z_comatch = z_normalize_logits_1d(comatch_logits)
    lp_comatch = log_softmax_1d(z_comatch / comatch_temp)
    probs_comatch = np.exp(lp_comatch)

    if gemma4_logits is not None:
        z_gemma = z_normalize_logits_1d(gemma4_logits)
        lp_gemma = log_softmax_1d(z_gemma / gemma4_temp)
        probs_gemma: np.ndarray | None = np.exp(lp_gemma)
        w_sum = comatch_weight + gemma4_weight
        w_c = comatch_weight / w_sum
        w_g = gemma4_weight / w_sum
        mixed_lp = w_c * lp_comatch + w_g * lp_gemma
        final_probs = softmax_1d(mixed_lp)
    else:
        probs_gemma = None
        final_probs = probs_comatch

    order = np.argsort(-final_probs)
    ranked = [
        {
            "rank": rank_idx + 1,
            "letter": OPTION_LETTERS[int(opt_idx)],
            "probability": float(final_probs[int(opt_idx)]),
            "text": str(options[OPTION_LETTERS[int(opt_idx)]]).strip(),
        }
        for rank_idx, opt_idx in enumerate(order)
    ]
    return {
        "top3_string": " ".join(item["letter"] for item in ranked[:3]),
        "ranked": ranked,
        "ensemble_probs": {
            OPTION_LETTERS[i]: float(final_probs[i]) for i in range(len(OPTION_LETTERS))
        },
        "comatch_probs": {
            OPTION_LETTERS[i]: float(probs_comatch[i]) for i in range(len(OPTION_LETTERS))
        },
        "gemma4_probs": (
            {OPTION_LETTERS[i]: float(probs_gemma[i]) for i in range(len(OPTION_LETTERS))}
            if probs_gemma is not None
            else None
        ),
    }
