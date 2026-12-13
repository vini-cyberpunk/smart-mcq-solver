"""Stage-2 Pairwise Comparative Cross-Encoder to resolve Top-1 vs Top-2 MCQ ties."""

from __future__ import annotations

import math
import time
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

from mcq_rag.evaluation.metrics import score_single_map3
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion, OptionLetter
from mcq_rag.training.dl_rag import (
    DeBERTaRAGMultipleChoiceNet,
    RAGContextCache,
    question_signature,
    salient_evidence_window,
    select_option_evidence_pairs,
)
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import strip_prompt_wrappers, tokenize_lexical

logger = get_logger(__name__)

ALPHA_GRID: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8)


@dataclass(frozen=True)
class PairwiseExample:
    """Single directed pairwise comparison example for training."""

    premise: str
    hypothesis: str
    label: float


@dataclass(frozen=True)
class Stage1QuestionOutput:
    """Stage-1 5-option scores and ranked option letters for a single question."""

    scores: dict[OptionLetter, float]
    ranked: list[OptionLetter]


class PairwiseComparativeNet(nn.Module):
    """Single-logit Cross-Encoder comparing two candidate options given diff-focused evidence."""

    def __init__(
        self,
        backbone_name: str = "cross-encoder/nli-deberta-v3-base",
        *,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if backbone is not None:
            self.backbone = backbone
        else:
            self.backbone = AutoModelForSequenceClassification.from_pretrained(
                backbone_name,
                num_labels=1,
                ignore_mismatched_sizes=True,
            ).float()

    def freeze_backbone_except_last_n(self, keep_last_n: int = 4) -> tuple[int, int]:
        """Freeze embeddings and lower encoder blocks; train last N transformer layers + head."""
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
        trainable_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_count = sum(p.numel() for p in self.parameters())
        return trainable_count, total_count

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Score `[B, seq_len]` pairwise inputs into `[B]` logits."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        logits: torch.Tensor = outputs.logits.squeeze(-1)
        return logits


def build_diff_focused_premise(
    question: MCQQuestion,
    opt1_text: str,
    opt2_text: str,
    chunks: list[dict[str, Any]],
    *,
    top_k_chunks: int = 3,
    max_window_words: int = 220,
) -> str:
    """Select top-k evidence windows prioritizing tokens in `question | (opt1 ^ opt2)`."""
    if not chunks:
        return ""
    clean_q = (question.clean_prompt or strip_prompt_wrappers(question.prompt)).strip()
    q_tokens = set(tokenize_lexical(clean_q))
    opt1_tokens = set(tokenize_lexical(opt1_text))
    opt2_tokens = set(tokenize_lexical(opt2_text))
    diff_tokens = opt1_tokens ^ opt2_tokens
    query_tokens = q_tokens | diff_tokens

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, ch in enumerate(chunks):
        txt = str(ch.get("text") or "")
        ctoks = set(tokenize_lexical(f"{ch.get('title', '')} {txt}"))
        q_overlap = len(query_tokens & ctoks) / max(1, len(query_tokens))
        diff_overlap = len(diff_tokens & ctoks) / max(1, len(diff_tokens)) if diff_tokens else 0.0
        base_rr = float(ch["rerank_score"]) * 0.05 if ch.get("rerank_score") is not None else 0.0
        priority = 100.0 if idx == 0 else (q_overlap + 2.0 * diff_overlap + base_rr)
        scored.append((priority, idx, ch))
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = [item[2] for item in scored[:top_k_chunks]]

    windows: list[str] = []
    for ch in chosen:
        win = salient_evidence_window(
            str(ch.get("text") or ""),
            query_tokens,
            max_words=max_window_words,
        )
        formatted = f"{ch.get('title', '')}: {win}".strip(": ")
        if formatted:
            windows.append(formatted)
    return "\n".join(windows)


def build_pairwise_hypothesis(clean_q: str, opt1_text: str, opt2_text: str) -> str:
    """Format the canonical Stage-2 hypothesis comparing Option 1 vs Option 2."""
    return f"Question: {clean_q.strip()}\nOption 1: {opt1_text.strip()}\nOption 2: {opt2_text.strip()}"


def load_stage1_scorer(
    stage1_model_dir: Path,
    device: torch.device,
) -> tuple[DeBERTaRAGMultipleChoiceNet, Any, dict[str, Any]]:
    """Load Stage-1 DeBERTaRAGMultipleChoiceNet checkpoint and tokenizer."""
    ckpt_path = stage1_model_dir / "best_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(ckpt["backbone_name"])
    backbone = AutoModelForSequenceClassification.from_pretrained(ckpt["backbone_name"]).float()
    net = DeBERTaRAGMultipleChoiceNet(backbone).to(device=device, dtype=torch.float32)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, tok, ckpt


@torch.no_grad()
def predict_stage1_split(
    questions: list[MCQQuestion],
    context_cache: RAGContextCache,
    stage1_net: DeBERTaRAGMultipleChoiceNet,
    stage1_tok: Any,
    stage1_ckpt: dict[str, Any],
    device: torch.device,
) -> dict[str, Stage1QuestionOutput]:
    """Compute Stage-1 5-option scores and rankings, deduplicated by question signature."""
    top_k_chunks = int(stage1_ckpt.get("top_k_chunks", 2))
    max_length = int(stage1_ckpt.get("max_length", 384))
    max_window_words = int(stage1_ckpt.get("max_window_words", 220))
    use_contrastive_focus = bool(stage1_ckpt.get("use_contrastive_focus", False))

    sig_cache: dict[str, Stage1QuestionOutput] = {}
    outputs: dict[str, Stage1QuestionOutput] = {}

    for q in questions:
        sig = question_signature(q)
        if sig not in sig_cache:
            chunks = context_cache.get(q) or []
            pairs = select_option_evidence_pairs(
                q,
                chunks,
                top_k_chunks=top_k_chunks,
                max_window_words=max_window_words,
                use_contrastive_focus=use_contrastive_focus,
            )
            enc = stage1_tok(
                pairs,
                padding=True,
                truncation="only_first",
                max_length=max_length,
                return_tensors="pt",
            )
            logits = stage1_net(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
                num_options=len(OPTION_LETTERS),
                chunks_per_option=top_k_chunks,
            )
            score_vals = logits.detach().float().cpu().tolist()
            score_map: dict[OptionLetter, float] = {
                opt: float(val) for opt, val in zip(OPTION_LETTERS, score_vals, strict=True)
            }
            ranked = sorted(OPTION_LETTERS, key=lambda o: score_map[o], reverse=True)
            sig_cache[sig] = Stage1QuestionOutput(scores=score_map, ranked=ranked)
        outputs[q.question_id] = sig_cache[sig]
    return outputs


def _closest_lexical_wrong_option(question: MCQQuestion, gold: OptionLetter) -> OptionLetter:
    gold_toks = set(tokenize_lexical(question.options[gold]))
    best_opt: OptionLetter = next(o for o in OPTION_LETTERS if o != gold)
    best_jac = -1.0
    for opt in OPTION_LETTERS:
        if opt == gold:
            continue
        cand_toks = set(tokenize_lexical(question.options[opt]))
        union_len = len(gold_toks | cand_toks)
        jac = len(gold_toks & cand_toks) / union_len if union_len > 0 else 0.0
        if jac > best_jac:
            best_jac = jac
            best_opt = opt
    return best_opt


def build_training_pairs(
    train_questions: list[MCQQuestion],
    stage1_outputs: dict[str, Stage1QuestionOutput],
    context_cache: RAGContextCache,
    *,
    top_k_chunks: int = 3,
    max_window_words: int = 220,
) -> list[PairwiseExample]:
    """Mine hard negatives (closest lexical + highest Stage-1 wrong) and emit symmetric pairs."""
    seen_triples: set[tuple[str, str, str]] = set()
    examples: list[PairwiseExample] = []

    for q in train_questions:
        if q.answer is None:
            continue
        gold = q.answer
        clean_q = (q.clean_prompt or strip_prompt_wrappers(q.prompt)).strip()
        chunks = context_cache.get(q) or []

        lex_neg = _closest_lexical_wrong_option(q, gold)
        s1_out = stage1_outputs[q.question_id]
        s1_neg = next(o for o in s1_out.ranked if o != gold)

        neg_candidates: list[OptionLetter] = []
        for neg in (lex_neg, s1_neg):
            if neg not in neg_candidates:
                neg_candidates.append(neg)

        gold_text = q.options[gold].strip()
        for neg in neg_candidates:
            neg_text = q.options[neg].strip()
            triple_key = (clean_q.lower(), gold_text.lower(), neg_text.lower())
            if triple_key in seen_triples:
                continue
            seen_triples.add(triple_key)

            premise = build_diff_focused_premise(
                q,
                gold_text,
                neg_text,
                chunks,
                top_k_chunks=top_k_chunks,
                max_window_words=max_window_words,
            )
            examples.append(
                PairwiseExample(
                    premise=premise,
                    hypothesis=build_pairwise_hypothesis(clean_q, gold_text, neg_text),
                    label=1.0,
                )
            )
            examples.append(
                PairwiseExample(
                    premise=premise,
                    hypothesis=build_pairwise_hypothesis(clean_q, neg_text, gold_text),
                    label=0.0,
                )
            )

    return examples


class PairwiseScorer:
    """Antisymmetric inference wrapper for Stage-2 pairwise comparison."""

    def __init__(
        self,
        model: PairwiseComparativeNet,
        tokenizer: Any,
        context_cache: RAGContextCache,
        *,
        top_k_chunks: int = 3,
        max_window_words: int = 220,
        max_length: int = 512,
    ) -> None:
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.context_cache = context_cache
        self.top_k_chunks = top_k_chunks
        self.max_window_words = max_window_words
        self.max_length = max_length

    @torch.no_grad()
    def score_pair(
        self,
        q: MCQQuestion,
        opt1_letter: OptionLetter,
        opt2_letter: OptionLetter,
    ) -> float:
        """Compute antisymmetric score `0.5 * (logit(opt1, opt2) - logit(opt2, opt1))`."""
        self.model.eval()
        clean_q = (q.clean_prompt or strip_prompt_wrappers(q.prompt)).strip()
        opt1_text = q.options[opt1_letter].strip()
        opt2_text = q.options[opt2_letter].strip()
        chunks = self.context_cache.get(q) or []
        premise = build_diff_focused_premise(
            q,
            opt1_text,
            opt2_text,
            chunks,
            top_k_chunks=self.top_k_chunks,
            max_window_words=self.max_window_words,
        )
        pairs = [
            (premise, build_pairwise_hypothesis(clean_q, opt1_text, opt2_text)),
            (premise, build_pairwise_hypothesis(clean_q, opt2_text, opt1_text)),
        ]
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
        )
        fwd, rev = float(logits[0].item()), float(logits[1].item())
        return 0.5 * (fwd - rev)


def _compute_split_metrics(
    questions: list[MCQQuestion],
    ranked_by_qid: dict[str, list[OptionLetter]],
) -> dict[str, float]:
    m3_scores: list[float] = []
    t1_scores: list[float] = []
    for q in questions:
        if q.answer is None:
            continue
        ranked = ranked_by_qid[q.question_id]
        m3_scores.append(score_single_map3(q.answer, ranked[:3]))
        t1_scores.append(1.0 if ranked and ranked[0] == q.answer else 0.0)
    return {
        "num_questions": float(len(questions)),
        "map3": round(float(np.mean(m3_scores)), 4) if m3_scores else 0.0,
        "top1_accuracy": round(float(np.mean(t1_scores)), 4) if t1_scores else 0.0,
    }


def _score_top2_for_split(
    scorer: PairwiseScorer,
    questions: list[MCQQuestion],
    stage1_outputs: dict[str, Stage1QuestionOutput],
) -> dict[str, float]:
    """Run antisymmetric Stage-2 on Stage-1's Top-2 `(c1, c2)`, cached by question signature."""
    sig_s2: dict[str, float] = {}
    s2_by_qid: dict[str, float] = {}
    for q in questions:
        sig = question_signature(q)
        if sig not in sig_s2:
            c1, c2 = stage1_outputs[q.question_id].ranked[:2]
            sig_s2[sig] = scorer.score_pair(q, c1, c2)
        s2_by_qid[q.question_id] = sig_s2[sig]
    return s2_by_qid


def _apply_rerank_rule(
    questions: list[MCQQuestion],
    stage1_outputs: dict[str, Stage1QuestionOutput],
    s2_by_qid: dict[str, float],
    *,
    alpha: float | None,
) -> dict[str, list[OptionLetter]]:
    """Return reranked option lists; `alpha=None` applies hard swap (`s2 < 0`)."""
    ranked_map: dict[str, list[OptionLetter]] = {}
    for q in questions:
        s1_out = stage1_outputs[q.question_id]
        ranked = list(s1_out.ranked)
        c1, c2 = ranked[0], ranked[1]
        s2 = s2_by_qid[q.question_id]
        if alpha is None:
            swap = s2 < 0.0
        else:
            s1_diff = s1_out.scores[c1] - s1_out.scores[c2]
            blended = alpha * s1_diff + (1.0 - alpha) * s2
            swap = blended < 0.0
        if swap:
            ranked[0], ranked[1] = c2, c1
        ranked_map[q.question_id] = ranked
    return ranked_map


def evaluate_stage2_reranking(
    scorer: PairwiseScorer,
    splits: dict[str, list[MCQQuestion]],
    stage1_by_split: dict[str, dict[str, Stage1QuestionOutput]],
    *,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
) -> dict[str, Any]:
    """Evaluate Stage-1 baseline, Stage-2 hard swap, and val_grouped-tuned blended Top-2."""
    s2_by_split: dict[str, dict[str, float]] = {
        name: _score_top2_for_split(scorer, qs, stage1_by_split[name])
        for name, qs in splits.items()
    }

    # Grid-search alpha strictly on val_grouped
    val_grouped_qs = splits["val_grouped"]
    val_grouped_s1 = stage1_by_split["val_grouped"]
    val_grouped_s2 = s2_by_split["val_grouped"]

    best_alpha = alpha_grid[0]
    best_tuple = (-1.0, -1.0)
    alpha_sweep: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        ranked = _apply_rerank_rule(val_grouped_qs, val_grouped_s1, val_grouped_s2, alpha=alpha)
        metrics = _compute_split_metrics(val_grouped_qs, ranked)
        alpha_sweep.append({"alpha": alpha, **metrics})
        score_tuple = (metrics["map3"], metrics["top1_accuracy"])
        if score_tuple > best_tuple:
            best_tuple = score_tuple
            best_alpha = alpha

    results: dict[str, Any] = {
        "best_alpha_from_val_grouped": best_alpha,
        "alpha_sweep_val_grouped": alpha_sweep,
        "splits": {},
    }
    for name, qs in splits.items():
        s1_out = stage1_by_split[name]
        s2_scores = s2_by_split[name]
        s1_ranked = {q.question_id: s1_out[q.question_id].ranked for q in qs}
        swap_ranked = _apply_rerank_rule(qs, s1_out, s2_scores, alpha=None)
        blend_ranked = _apply_rerank_rule(qs, s1_out, s2_scores, alpha=best_alpha)
        results["splits"][name] = {
            "stage1_baseline": _compute_split_metrics(qs, s1_ranked),
            "stage2_hard_swap": _compute_split_metrics(qs, swap_ranked),
            "stage2_blended": _compute_split_metrics(qs, blend_ranked),
        }
    return results


def train_pairwise_reranker(
    train_questions: list[MCQQuestion],
    val_canonical: list[MCQQuestion],
    val_grouped: list[MCQQuestion],
    context_cache: RAGContextCache,
    stage1_model_dir: Path,
    output_dir: Path,
    *,
    backbone_name: str = "cross-encoder/nli-deberta-v3-base",
    epochs: int = 4,
    keep_last_n_layers: int = 4,
    lr: float = 2e-5,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    top_k_chunks: int = 3,
    max_window_words: int = 220,
    max_length: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Train PairwiseComparativeNet on Stage-1 + lexical hard negatives with val early-stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage1_net, stage1_tok, stage1_ckpt = load_stage1_scorer(stage1_model_dir, device)
    s1_train = predict_stage1_split(
        train_questions, context_cache, stage1_net, stage1_tok, stage1_ckpt, device
    )
    s1_val_can = predict_stage1_split(
        val_canonical, context_cache, stage1_net, stage1_tok, stage1_ckpt, device
    )
    s1_val_grp = predict_stage1_split(
        val_grouped, context_cache, stage1_net, stage1_tok, stage1_ckpt, device
    )
    del stage1_net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_examples = build_training_pairs(
        train_questions,
        s1_train,
        context_cache,
        top_k_chunks=top_k_chunks,
        max_window_words=max_window_words,
    )
    print(
        f"Built {len(train_examples)} symmetric pairwise training examples "
        f"({len(train_examples) // 2} unique pairs).",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    model = PairwiseComparativeNet(backbone_name).to(device=device, dtype=torch.float32)
    trainable_cnt, total_cnt = model.freeze_backbone_except_last_n(keep_last_n=keep_last_n_layers)
    print(
        f"Initialized PairwiseComparativeNet ({backbone_name}): "
        f"{trainable_cnt}/{total_cnt} trainable params",
        flush=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    scorer = PairwiseScorer(
        model,
        tokenizer,
        context_cache,
        top_k_chunks=top_k_chunks,
        max_window_words=max_window_words,
        max_length=max_length,
    )

    def _eval_val_canonical() -> dict[str, float]:
        s2_scores = _score_top2_for_split(scorer, val_canonical, s1_val_can)
        ranked = _apply_rerank_rule(val_canonical, s1_val_can, s2_scores, alpha=None)
        return _compute_split_metrics(val_canonical, ranked)

    zero_shot_val = _eval_val_canonical()
    s1_can_metrics = _compute_split_metrics(
        val_canonical, {q.question_id: s1_val_can[q.question_id].ranked for q in val_canonical}
    )
    print(
        f"Epoch 0 | Stage-1 val_canonical={s1_can_metrics} | "
        f"Zero-shot Stage-2 swap val_canonical={zero_shot_val}",
        flush=True,
    )

    best_score = (zero_shot_val["top1_accuracy"], zero_shot_val["map3"])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    num_batches = max(1, math.ceil(len(train_examples) / batch_size))
    total_updates = max(1, math.ceil(num_batches / grad_accum_steps) * epochs)
    warmup_steps = int(round(0.1 * total_updates))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_updates,
    )

    history: list[dict[str, Any]] = [{"epoch": 0, "val_canonical": zero_shot_val}]
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_examples)).tolist()
        running_loss = 0.0
        steps_in_epoch = 0
        optimizer.zero_grad()

        for batch_idx, start in enumerate(range(0, len(order), batch_size), start=1):
            batch_indices = order[start : start + batch_size]
            batch_items = [train_examples[i] for i in batch_indices]
            pairs = [(ex.premise, ex.hypothesis) for ex in batch_items]
            labels = torch.tensor(
                [ex.label for ex in batch_items],
                dtype=torch.float32,
                device=device,
            )
            enc = tokenizer(
                pairs,
                padding=True,
                truncation="only_first",
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            step_loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss = step_loss / grad_accum_steps
            loss.backward()
            running_loss += float(step_loss.item())
            steps_in_epoch += 1

            if batch_idx % grad_accum_steps == 0 or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_metrics = _eval_val_canonical()
        avg_loss = round(running_loss / max(1, steps_in_epoch), 4)
        elapsed = round(time.perf_counter() - t_start, 1)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | "
            f"val_canonical={val_metrics} | elapsed={elapsed:.1f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_canonical": val_metrics})

        cur_score = (val_metrics["top1_accuracy"], val_metrics["map3"])
        if cur_score >= best_score:
            best_score = cur_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt_path = output_dir / "best_model.pt"
    torch.save(
        {
            "backbone_name": backbone_name,
            "top_k_chunks": top_k_chunks,
            "max_window_words": max_window_words,
            "max_length": max_length,
            "state_dict": best_state,
            "best_val_top1": best_score[0],
            "best_val_map3": best_score[1],
            "history": history,
        },
        ckpt_path,
    )

    val_eval = evaluate_stage2_reranking(
        scorer,
        {"val_canonical": val_canonical, "val_grouped": val_grouped},
        {"val_canonical": s1_val_can, "val_grouped": s1_val_grp},
    )
    return {
        "checkpoint": str(ckpt_path),
        "trainable_params": trainable_cnt,
        "total_params": total_cnt,
        "num_train_examples": len(train_examples),
        "best_val_top1": best_score[0],
        "best_val_map3": best_score[1],
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "history": history,
        "val_summary": val_eval,
    }
