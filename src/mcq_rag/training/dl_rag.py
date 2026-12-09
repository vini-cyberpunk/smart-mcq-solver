"""PyTorch DL + RAG Transformer multiple-choice ranker with cross-option self-attention."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from mcq_rag.config.settings import AppConfig
from mcq_rag.evaluation.metrics import score_single_map3
from mcq_rag.reranking.reranker import BaseReranker, ContextAssembler, apply_reranking
from mcq_rag.retrieval.hybrid import HybridRetriever
from mcq_rag.schemas import OPTION_LETTERS, MCQPrediction, MCQQuestion, RetrievedChunk
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import tokenize_lexical

logger = get_logger(__name__)


def salient_evidence_window(
    text: str,
    query_tokens: set[str],
    max_words: int = 115,
    boost_tokens: set[str] | None = None,
    boost_weight: float = 3.0,
) -> str:
    """Extract the highest query-overlap window inside a long parent passage."""
    words = text.split()
    if len(words) <= max_words:
        return text
    best_idx = 0
    best_score = -1.0
    step = max(10, max_words // 6)
    for start in range(0, max(1, len(words) - max_words + 1), step):
        win_tokens = set(tokenize_lexical(" ".join(words[start : start + max_words])))
        score = float(len(win_tokens & query_tokens))
        if boost_tokens:
            score += (boost_weight - 1.0) * float(len(win_tokens & boost_tokens))
        if score > best_score:
            best_score = score
            best_idx = start
    return " ".join(words[best_idx : best_idx + max_words])


def question_signature(question: MCQQuestion) -> str:
    """Deterministic label-free signature for caching retrieved contexts across splits."""
    payload = json.dumps(
        {
            "clean_prompt": (question.clean_prompt or question.prompt).strip(),
            "options": [question.options[o].strip() for o in OPTION_LETTERS],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CachedEvidenceItem:
    """Retrieved top chunks serialized without any label information."""

    sig: str
    chunks: list[dict[str, Any]]


class RAGContextCache:
    """Persistent label-free cache of top reranked passages per unique MCQ."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._items: dict[str, list[dict[str, Any]]] = {}
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self._items[str(rec["sig"])] = list(rec["chunks"])

    def __len__(self) -> int:
        return len(self._items)

    def get(self, question: MCQQuestion) -> list[dict[str, Any]] | None:
        return self._items.get(question_signature(question))

    def populate(
        self,
        questions: list[MCQQuestion],
        retriever: HybridRetriever,
        reranker: BaseReranker | None,
        config: AppConfig,
    ) -> int:
        """Retrieve and cache assembled evidence chunks for any unseen unique prompts."""
        assembler = ContextAssembler(config.reranking)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        added = 0
        seen_sigs: set[str] = set()
        unique_todo: list[tuple[str, MCQQuestion]] = []
        for q in questions:
            sig = question_signature(q)
            if sig not in self._items and sig not in seen_sigs:
                seen_sigs.add(sig)
                unique_todo.append((sig, q))

        if not unique_todo:
            return 0

        t0 = time.perf_counter()
        with self.cache_path.open("a", encoding="utf-8") as fh:
            for idx, (sig, q) in enumerate(unique_todo, start=1):
                query_used, candidates = retriever.retrieve_for_question(q)
                clean_q = q.clean_prompt or q.prompt
                reranked = apply_reranking(
                    reranker,
                    clean_query=clean_q,
                    option_query=query_used,
                    candidates=candidates,
                    config=config.reranking,
                )
                _, selected, _ = assembler.assemble(reranked)
                serialized = [
                    {
                        "chunk_id": rc.chunk.chunk_id,
                        "title": rc.chunk.title,
                        "text": rc.chunk.parent_text or rc.chunk.text,
                        "rerank_score": rc.rerank_score,
                    }
                    for rc in selected
                ]
                self._items[sig] = serialized
                fh.write(json.dumps({"sig": sig, "chunks": serialized}) + "\n")
                added += 1
                if idx % 50 == 0 or idx == len(unique_todo):
                    fh.flush()
                    logger.info(
                        "RAG context cache populated %d/%d unique questions (%.1fs)",
                        idx,
                        len(unique_todo),
                        time.perf_counter() - t0,
                    )
        return added


_OPTION_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def extract_option_distinctions(options: Mapping[Any, str], max_terms: int = 20) -> dict[str, str]:
    """Return per-option distinguishing terms (doc_freq <= 2 across options), preserving surface form."""
    option_tokens: dict[str, list[tuple[str, str]]] = {}
    doc_freq: dict[str, int] = {}

    for opt, text in options.items():
        seen_norms: set[str] = set()
        deduped: list[tuple[str, str]] = []
        for surface in _OPTION_TOKEN_RE.findall(text):
            norm = surface.lower()
            if norm not in seen_norms:
                seen_norms.add(norm)
                deduped.append((norm, surface))
                doc_freq[norm] = doc_freq.get(norm, 0) + 1
        option_tokens[str(opt)] = deduped

    return {
        opt: " ".join(
            [surface for norm, surface in tok_pairs if doc_freq.get(norm, 0) <= 2][:max_terms]
        )
        for opt, tok_pairs in option_tokens.items()
    }


def select_option_evidence_pairs(
    question: MCQQuestion,
    chunks: list[dict[str, Any]],
    *,
    top_k_chunks: int = 2,
    max_window_words: int = 115,
    use_contrastive_focus: bool = False,
) -> list[tuple[str, str]]:
    """Build (premise, hypothesis) pairs for A..E, choosing C1 + best option-matching passages."""
    prompt_txt = (question.clean_prompt or question.prompt).strip()
    distinctions = extract_option_distinctions(question.options)

    def _build_hyp(opt: str, raw_opt_text: str) -> tuple[str, str]:
        opt_text = raw_opt_text.strip()
        diff_terms = distinctions.get(opt, "")
        if use_contrastive_focus and diff_terms:
            return (
                f"{prompt_txt} [Focus: {diff_terms}] {opt_text}",
                f"{prompt_txt} {diff_terms} {opt_text}",
            )
        base = f"{prompt_txt} {opt_text}"
        return base, base

    if not chunks:
        return [("", _build_hyp(o, question.options[o])[0]) for o in OPTION_LETTERS]

    pairs: list[tuple[str, str]] = []
    for opt in OPTION_LETTERS:
        hyp, window_query = _build_hyp(opt, question.options[opt])
        qtoks = set(tokenize_lexical(window_query))
        boost_tokens = set(tokenize_lexical(distinctions.get(opt, "")))
        scored_chunks: list[tuple[float, int, dict[str, Any]]] = []
        for idx, ch in enumerate(chunks):
            txt = str(ch.get("text") or "")
            ctoks = set(tokenize_lexical(f"{ch.get('title', '')} {txt}"))
            lex = (len(qtoks & ctoks) / max(1, len(qtoks))) if qtoks else 0.0
            base_rr = float(ch["rerank_score"]) * 0.05 if ch.get("rerank_score") is not None else 0.0
            # Always keep C1 (idx == 0) in slot 0, rank remaining chunks by option lexical + rerank affinity
            priority = 100.0 if idx == 0 else (lex + base_rr)
            scored_chunks.append((priority, idx, ch))
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        chosen = [item[2] for item in scored_chunks[:top_k_chunks]]
        while len(chosen) < top_k_chunks:
            chosen.append(chosen[0])
        for ch in chosen:
            win = salient_evidence_window(
                str(ch.get("text") or ""),
                qtoks,
                max_words=max_window_words,
                boost_tokens=boost_tokens,
            )
            premise = f"{ch.get('title', '')}: {win}".strip(": ")
            pairs.append((premise, hyp))
    return pairs


def _resolve_nli_indices(backbone: nn.Module) -> tuple[int, int, int]:
    """Identify (contradiction_idx, entailment_idx, neutral_idx) from backbone config.label2id."""
    cfg = getattr(backbone, "config", None)
    label2id = getattr(cfg, "label2id", None) or {}
    lowered = {str(k).lower(): int(v) for k, v in label2id.items()}
    contra = next((v for k, v in lowered.items() if "contradict" in k), 0)
    entail = next((v for k, v in lowered.items() if "entail" in k), 1)
    remaining = next((i for i in (0, 1, 2) if i not in {contra, entail}), 2)
    neutral = next((v for k, v in lowered.items() if "neutral" in k), remaining)
    return contra, entail, neutral


class DeBERTaRAGMultipleChoiceNet(nn.Module):
    """Cross-encoder NLI backbone fused with cross-option self-attention for 5-way MCQ ranking."""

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
        self.contra_idx, self.entail_idx, self.neutral_idx = _resolve_nli_indices(backbone)
        in_dim = hidden_size or int(getattr(getattr(backbone, "config", None), "hidden_size", 768))

        self.proj = nn.Sequential(
            nn.Linear(2 * in_dim + 3, interaction_dim),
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
        # Residual start: step-0 matches zero-shot dual-channel NLI log-prob scoring cleanly
        self.entail_scale = nn.Parameter(torch.tensor(1.0))
        self.contra_scale = nn.Parameter(torch.tensor(1.0))
        self.res_gate = nn.Parameter(torch.tensor(0.0))

    def freeze_backbone_except_last_n(self, keep_last_n: int = 2) -> tuple[int, int]:
        """Freeze embeddings and lower encoder blocks; train last N transformer layers + head."""
        total_layers = int(getattr(getattr(self.backbone, "config", None), "num_hidden_layers", 6))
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
        trainable_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_count = sum(p.numel() for p in self.parameters())
        return trainable_count, total_count

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        num_options: int = 5,
        chunks_per_option: int = 2,
    ) -> torch.Tensor:
        """Score `[num_options * chunks_per_option, seq_len]` into `[num_options]` logits."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        logits_flat = outputs.logits  # [5*K, C]
        cls_flat = outputs.hidden_states[-1][:, 0, :]  # [5*K, H]

        logits = logits_flat.view(num_options, chunks_per_option, -1)
        cls_emb = cls_flat.view(num_options, chunks_per_option, -1)

        if logits.shape[-1] >= 2:
            log_probs = F.log_softmax(logits, dim=-1)  # [5, K, C]
            entail_lp = log_probs[..., self.entail_idx]  # [5, K]
            contra_lp = log_probs[..., self.contra_idx]  # [5, K]
            max_entail = torch.logsumexp(entail_lp, dim=-1)  # [5]
            max_contra = torch.logsumexp(contra_lp, dim=-1)  # [5]
            mean_neutral = (
                log_probs[..., self.neutral_idx].mean(dim=-1)
                if logits.shape[-1] >= 3
                else torch.zeros_like(max_entail)
            )
            base_nli = self.entail_scale * max_entail - self.contra_scale * max_contra
            entail_cls = torch.sum(
                torch.softmax(entail_lp.detach(), dim=-1).unsqueeze(-1) * cls_emb,
                dim=1,
            )
            contra_cls = torch.sum(
                torch.softmax(contra_lp.detach(), dim=-1).unsqueeze(-1) * cls_emb,
                dim=1,
            )
            nli_stats = torch.stack([max_entail, max_contra, mean_neutral], dim=-1)  # [5, 3]
            opt_feat = torch.cat([entail_cls, contra_cls, nli_stats], dim=-1)  # [5, 2*H + 3]
        else:
            scores = logits.squeeze(-1)
            base_nli = torch.logsumexp(scores, dim=-1)
            w = torch.softmax(scores.detach(), dim=-1).unsqueeze(-1)
            pooled = torch.sum(w * cls_emb, dim=1)
            opt_feat = torch.cat(
                [
                    pooled,
                    pooled,
                    torch.zeros(num_options, 3, device=pooled.device, dtype=pooled.dtype),
                ],
                dim=-1,
            )

        inter_in = self.proj(opt_feat).unsqueeze(0)  # [1, 5, D]
        inter_out = self.option_attention(inter_in).squeeze(0)  # [5, D]
        delta = self.delta_head(inter_out).squeeze(-1)  # [5]

        combined: torch.Tensor = base_nli + self.res_gate * delta
        return combined


class DeBERTaRAGScorer:
    """Inference wrapper matching the repo's MCQPrediction interface cleanly."""

    def __init__(
        self,
        model: DeBERTaRAGMultipleChoiceNet,
        tokenizer: Any,
        *,
        top_k_chunks: int = 2,
        max_length: int = 384,
        max_window_words: int = 220,
        use_contrastive_focus: bool = False,
    ) -> None:
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.top_k_chunks = top_k_chunks
        self.max_length = max_length
        self.max_window_words = max_window_words
        self.use_contrastive_focus = use_contrastive_focus

    @torch.no_grad()
    def score_cached(
        self,
        question: MCQQuestion,
        chunks: list[dict[str, Any]],
        *,
        retrieved_objs: list[RetrievedChunk] | None = None,
    ) -> MCQPrediction:
        self.model.eval()
        t0 = time.perf_counter()
        pairs = select_option_evidence_pairs(
            question,
            chunks,
            top_k_chunks=self.top_k_chunks,
            max_window_words=self.max_window_words,
            use_contrastive_focus=self.use_contrastive_focus,
        )
        enc = self.tokenizer(
            pairs,
            padding=True,
            truncation="only_first",
            max_length=self.max_length,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        logits = self.model(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
            num_options=len(OPTION_LETTERS),
            chunks_per_option=self.top_k_chunks,
        )
        probs = torch.softmax(logits, dim=-1).float().cpu().numpy()
        scores = logits.cpu().numpy()
        ranked = [
            o for _, o in sorted(zip(scores.tolist(), OPTION_LETTERS, strict=True), reverse=True)[:3]
        ]
        cites = ["C1"] if chunks else []
        return MCQPrediction(
            question_id=question.question_id,
            ranked_options=ranked,
            formatted_top3=" ".join(ranked),
            evidence_sufficient=bool(chunks),
            abstained=False,
            is_valid_output=True,
            parse_method="scorer",
            cited_chunk_ids=cites,
            valid_citations=cites,
            citation_validity=1.0 if cites else 0.0,
            rationale="Ranked via fine-tuned DeBERTa-v3 NLI + cross-option self-attention over retrieved passages.",
            confidence=round(float(np.max(probs)), 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            retrieved_chunks=retrieved_objs or [],
        )


def evaluate_cached_split(
    scorer: DeBERTaRAGScorer,
    questions: list[MCQQuestion],
    context_cache: RAGContextCache,
) -> tuple[dict[str, float], dict[str, str], dict[str, list[float]]]:
    """Evaluate a deduplicated split in one pass; returns (metrics, top3_by_qid, logits_or_probs_by_qid)."""
    pred_cache: dict[str, tuple[str, list[float]]] = {}
    top3_map: dict[str, str] = {}
    conf_map: dict[str, list[float]] = {}
    m3_scores: list[float] = []
    t1_scores: list[float] = []

    for q in questions:
        sig = question_signature(q)
        if sig not in pred_cache:
            chunks = context_cache.get(q) or []
            pred = scorer.score_cached(q, chunks)
            # Capture normalized top-option confidence cleanly
            pred_cache[sig] = (pred.formatted_top3, [pred.confidence])
        top3, probs = pred_cache[sig]
        top3_map[q.question_id] = top3
        conf_map[q.question_id] = probs
        if q.answer is not None:
            ranked = top3.split()
            m3_scores.append(score_single_map3(q.answer, ranked))
            t1_scores.append(1.0 if ranked and ranked[0] == q.answer else 0.0)

    metrics = {
        "num_questions": float(len(questions)),
        "unique_prompts": float(len(pred_cache)),
        "map3": round(float(np.mean(m3_scores)), 4) if m3_scores else 0.0,
        "top1_accuracy": round(float(np.mean(t1_scores)), 4) if t1_scores else 0.0,
    }
    return metrics, top3_map, conf_map


def train_deberta_rag(
    train_questions: list[MCQQuestion],
    val_canonical: list[MCQQuestion],
    context_cache: RAGContextCache,
    output_dir: Path,
    *,
    backbone_name: str = "cross-encoder/nli-deberta-v3-small",
    epochs: int = 3,
    keep_last_n_layers: int = 2,
    grad_accum_steps: int = 8,
    backbone_lr: float = 2e-5,
    head_lr: float = 3e-4,
    top_k_chunks: int = 2,
    max_length: int = 384,
    max_window_words: int = 220,
    use_contrastive_focus: bool = False,
    margin_loss_weight: float = 0.0,
    margin: float = 0.5,
    label_smoothing: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune DeBERTaRAGMultipleChoiceNet with listwise cross-entropy and val early-stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    model = DeBERTaRAGMultipleChoiceNet(backbone).to(device=device, dtype=torch.float32)
    trainable_cnt, total_cnt = model.freeze_backbone_except_last_n(keep_last_n=keep_last_n_layers)
    logger.info(
        "Initialized DeBERTaRAGMultipleChoiceNet (%s): %d/%d trainable params",
        backbone_name,
        trainable_cnt,
        total_cnt,
    )

    # Deduplicate identical training realizations so repeated variants don't distort epochs
    uniq_train: list[MCQQuestion] = []
    seen_train: set[str] = set()
    for q in train_questions:
        if q.answer is None:
            continue
        sig = question_signature(q)
        if sig not in seen_train:
            seen_train.add(sig)
            uniq_train.append(q)

    # Evaluate zero-shot baseline before any gradient updates
    output_dir.mkdir(parents=True, exist_ok=True)
    scorer = DeBERTaRAGScorer(
        model,
        tokenizer,
        top_k_chunks=top_k_chunks,
        max_length=max_length,
        max_window_words=max_window_words,
        use_contrastive_focus=use_contrastive_focus,
    )
    zero_shot_val, _, _ = evaluate_cached_split(scorer, val_canonical, context_cache)
    logger.info("Zero-shot val baseline before DL+RAG training: %s", zero_shot_val)

    best_val_map3 = float(zero_shot_val["map3"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("backbone.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    total_updates = max(1, math.ceil(len(uniq_train) / grad_accum_steps) * epochs)
    warmup_steps = int(round(0.1 * total_updates))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    history: list[dict[str, Any]] = [{"epoch": 0, "val": zero_shot_val}]
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(uniq_train)).tolist()
        running_loss = 0.0
        optimizer.zero_grad()

        for step_idx, q_idx in enumerate(order, start=1):
            q = uniq_train[q_idx]
            assert q.answer is not None
            chunks = context_cache.get(q) or []
            pairs = select_option_evidence_pairs(
                q,
                chunks,
                top_k_chunks=top_k_chunks,
                max_window_words=max_window_words,
                use_contrastive_focus=use_contrastive_focus,
            )
            enc = tokenizer(
                pairs,
                padding=True,
                truncation="only_first",
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
                num_options=len(OPTION_LETTERS),
                chunks_per_option=top_k_chunks,
            )
            target_idx = OPTION_LETTERS.index(q.answer)
            target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)
            ce_loss = F.cross_entropy(
                logits.unsqueeze(0),
                target_tensor,
                label_smoothing=label_smoothing,
            )
            if margin_loss_weight > 0:
                mask_not_target = torch.ones(logits.shape[0], dtype=torch.bool, device=device)
                mask_not_target[target_idx] = False
                pos_logit = logits[target_idx]
                hardest_neg = logits[mask_not_target].max()
                margin_loss = F.relu(margin - (pos_logit - hardest_neg))
                step_loss = (1.0 - margin_loss_weight) * ce_loss + margin_loss_weight * margin_loss
            else:
                step_loss = ce_loss
            loss = step_loss / grad_accum_steps
            loss.backward()
            running_loss += float(step_loss.item())

            if step_idx % grad_accum_steps == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step_idx % 100 == 0:
                logger.info(
                    "Epoch %d/%d step %d/%d avg_loss=%.4f elapsed=%.1fs",
                    epoch,
                    epochs,
                    step_idx,
                    len(order),
                    running_loss / step_idx,
                    time.perf_counter() - t_start,
                )

        val_metrics, _, _ = evaluate_cached_split(scorer, val_canonical, context_cache)
        avg_loss = round(running_loss / max(1, len(order)), 4)
        logger.info("Epoch %d complete: train_loss=%.4f val=%s", epoch, avg_loss, val_metrics)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val": val_metrics})

        if float(val_metrics["map3"]) >= best_val_map3:
            best_val_map3 = float(val_metrics["map3"])
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt_path = output_dir / "best_model.pt"
    torch.save(
        {
            "backbone_name": backbone_name,
            "top_k_chunks": top_k_chunks,
            "max_length": max_length,
            "max_window_words": max_window_words,
            "use_contrastive_focus": use_contrastive_focus,
            "label_smoothing": label_smoothing,
            "state_dict": best_state,
            "best_val_map3": best_val_map3,
            "history": history,
        },
        ckpt_path,
    )
    return {
        "checkpoint": str(ckpt_path),
        "trainable_params": trainable_cnt,
        "total_params": total_cnt,
        "unique_train_questions": len(uniq_train),
        "best_val_map3": best_val_map3,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
