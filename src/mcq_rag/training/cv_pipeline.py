"""Resumable 5-fold StratifiedGroupKFold training, OOF evaluation, and blending for DeBERTa-RAG."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from mcq_rag.evaluation.metrics import score_single_map3
from mcq_rag.ingestion.dataset import (
    assign_canonical_clusters,
    assign_grouped_folds,
    select_canonical_representatives,
)
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.submission import SUBMISSION_COLUMNS, validate_submission_rows
from mcq_rag.training.dl_rag import (
    DeBERTaRAGMultipleChoiceNet,
    RAGContextCache,
    question_signature,
    select_option_evidence_pairs,
)
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import strip_prompt_wrappers

logger = get_logger(__name__)


def z_normalize_logits(logits: np.ndarray) -> np.ndarray:
    """Row-wise z-normalize `[N, 5]` option logits while guarding against zero std."""
    arr = np.asarray(logits, dtype=np.float32)
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    safe_std = np.where(std < 1e-8, 1.0, std)
    result: np.ndarray = (arr - mean) / safe_std
    return result


def logits_to_top3_strings(logits: np.ndarray) -> list[str]:
    """Convert `[N, 5]` logits into Kaggle top-3 space-delimited option strings."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot convert logits to predictions: array contains NaN or Inf.")
    preds: list[str] = []
    for row in arr:
        ranked = [
            opt
            for _, opt in sorted(zip(row.tolist(), OPTION_LETTERS, strict=True), reverse=True)[:3]
        ]
        preds.append(" ".join(ranked))
    return preds


def compute_oof_metrics(
    questions: list[MCQQuestion],
    logits_by_qid: dict[str, np.ndarray],
    *,
    canonical_rep_qids: set[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute both grouped (all rows) and canonical-cluster OOF MAP@3 and Top-1 accuracy."""
    eval_qs = [q for q in questions if q.question_id in logits_by_qid and q.answer is not None]
    if not eval_qs:
        return {
            "grouped": {"num_questions": 0.0, "map3": 0.0, "top1_accuracy": 0.0},
            "canonical": {"num_questions": 0.0, "map3": 0.0, "top1_accuracy": 0.0},
        }

    def _score_subset(subset: list[MCQQuestion]) -> dict[str, float]:
        m3: list[float] = []
        t1: list[float] = []
        for q in subset:
            assert q.answer is not None
            row = logits_by_qid[q.question_id]
            ranked = [
                opt
                for _, opt in sorted(zip(row.tolist(), OPTION_LETTERS, strict=True), reverse=True)[:3]
            ]
            m3.append(score_single_map3(q.answer, ranked))
            t1.append(1.0 if ranked[0] == q.answer else 0.0)
        return {
            "num_questions": float(len(subset)),
            "map3": round(float(np.mean(m3)), 4),
            "top1_accuracy": round(float(np.mean(t1)), 4),
        }

    if canonical_rep_qids is not None:
        canonical_reps = [q for q in eval_qs if q.question_id in canonical_rep_qids]
    else:
        canonical_reps = select_canonical_representatives(eval_qs)
    return {
        "grouped": _score_subset(eval_qs),
        "canonical": _score_subset(canonical_reps),
    }


def write_validated_submission(
    ids: Sequence[str],
    logits: np.ndarray,
    output_csv: Path,
    expected_ids: Sequence[str] | None = None,
) -> Path:
    """Format `[N, 5]` logits into `ID,Prediction` rows, validate, and write CSV."""
    top3_strs = logits_to_top3_strings(logits)
    rows = [
        {"ID": str(qid).strip(), "Prediction": pred}
        for qid, pred in zip(ids, top3_strs, strict=True)
    ]
    validate_submission_rows(rows, list(expected_ids) if expected_ids is not None else [str(i).strip() for i in ids])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUBMISSION_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return output_csv


def extract_delta_state(net: DeBERTaRAGMultipleChoiceNet) -> dict[str, torch.Tensor]:
    """Extract only trainable parameters cast to FP16 on CPU for lightweight checkpoints."""
    return {
        name: param.detach().cpu().half().clone()
        for name, param in net.named_parameters()
        if param.requires_grad
    }


def load_delta_checkpoint(
    delta_ckpt_path: Path,
    device: torch.device | None = None,
) -> tuple[DeBERTaRAGMultipleChoiceNet, Any, dict[str, Any]]:
    """Load HF base weights in FP32 and overlay FP32-cast trainable delta weights."""
    if not delta_ckpt_path.is_file():
        raise FileNotFoundError(f"Delta checkpoint not found: {delta_ckpt_path}")
    ckpt = torch.load(delta_ckpt_path, map_location="cpu", weights_only=False)
    backbone_name = str(ckpt["backbone_name"])
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    net = DeBERTaRAGMultipleChoiceNet(backbone).float()

    delta_fp32 = {k: v.float() for k, v in ckpt["delta_state_dict"].items()}
    _, unexpected = net.load_state_dict(delta_fp32, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in delta checkpoint {delta_ckpt_path}: {unexpected}")

    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device=target_device, dtype=torch.float32)
    net.eval()
    return net, tokenizer, ckpt


@torch.no_grad()
def predict_logits_for_questions(
    net: DeBERTaRAGMultipleChoiceNet,
    tokenizer: Any,
    questions: list[MCQQuestion],
    context_cache: RAGContextCache,
    device: torch.device,
    *,
    top_k_chunks: int = 3,
    max_length: int = 384,
    max_window_words: int = 220,
    use_contrastive_focus: bool = False,
) -> np.ndarray:
    """Compute raw `[N, 5]` logits for `questions`, deduplicating forward passes by signature."""
    net.eval()
    sig_cache: dict[str, np.ndarray] = {}
    all_logits: list[np.ndarray] = []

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
            enc = tokenizer(
                pairs,
                padding=True,
                truncation="only_first",
                max_length=max_length,
                return_tensors="pt",
            )
            logits = net(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
                num_options=len(OPTION_LETTERS),
                chunks_per_option=top_k_chunks,
            )
            sig_cache[sig] = logits.detach().float().cpu().numpy().astype(np.float32)
        all_logits.append(sig_cache[sig])

    if not all_logits:
        return np.zeros((0, len(OPTION_LETTERS)), dtype=np.float32)
    return np.stack(all_logits, axis=0)


def _deduplicate_train_questions(questions: list[MCQQuestion]) -> list[MCQQuestion]:
    uniq: list[MCQQuestion] = []
    seen: set[str] = set()
    for q in questions:
        if q.answer is None:
            continue
        sig = question_signature(q)
        if sig not in seen:
            seen.add(sig)
            uniq.append(q)
    return uniq


def _train_single_fold(
    fold: int,
    train_rows: list[MCQQuestion],
    val_rows: list[MCQQuestion],
    test_questions: list[MCQQuestion],
    context_cache: RAGContextCache,
    fold_dir: Path,
    *,
    backbone_name: str,
    epochs: int,
    keep_last_n_layers: int,
    top_k_chunks: int,
    max_length: int,
    max_window_words: int,
    lr: float,
    grad_accum_steps: int,
    seed: int,
) -> dict[str, Any]:
    fold_seed = seed + fold
    torch.manual_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_canonical = select_canonical_representatives(val_rows)
    uniq_train = _deduplicate_train_questions(train_rows)

    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    backbone = AutoModelForSequenceClassification.from_pretrained(backbone_name).float()
    net = DeBERTaRAGMultipleChoiceNet(backbone).to(device=device, dtype=torch.float32)
    trainable_cnt, total_cnt = net.freeze_backbone_except_last_n(keep_last_n=keep_last_n_layers)
    print(
        f"[Fold {fold}] Initialized {backbone_name}: {trainable_cnt}/{total_cnt} trainable params | "
        f"uniq_train={len(uniq_train)} | val_rows={len(val_rows)} (canonical={len(val_canonical)})",
        flush=True,
    )

    def _eval_val_canonical(model: DeBERTaRAGMultipleChoiceNet) -> dict[str, float]:
        val_logits = predict_logits_for_questions(
            model,
            tokenizer,
            val_canonical,
            context_cache,
            device,
            top_k_chunks=top_k_chunks,
            max_length=max_length,
            max_window_words=max_window_words,
            use_contrastive_focus=False,
        )
        by_qid = {q.question_id: val_logits[i] for i, q in enumerate(val_canonical)}
        return compute_oof_metrics(val_canonical, by_qid)["canonical"]

    zero_shot_val = _eval_val_canonical(net)
    best_val_map3 = float(zero_shot_val["map3"])
    best_delta = extract_delta_state(net)
    print(f"[Fold {fold}] Epoch 0 | zero_shot_val_canonical={zero_shot_val}", flush=True)

    backbone_params = [p for p in net.backbone.parameters() if p.requires_grad]
    head_params = [
        p
        for n, p in net.named_parameters()
        if p.requires_grad and not n.startswith("backbone.")
    ]
    head_lr = max(lr, 3e-4)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr},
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

    history: list[dict[str, Any]] = [{"epoch": 0, "val_canonical": zero_shot_val}]
    t0 = time.perf_counter()

    fold_dir.mkdir(parents=True, exist_ok=True)
    delta_path = fold_dir / "best_delta.pt"

    def _save_delta(state: dict[str, torch.Tensor], best_map3: float) -> None:
        torch.save(
            {
                "backbone_name": backbone_name,
                "fold": fold,
                "keep_last_n_layers": keep_last_n_layers,
                "top_k_chunks": top_k_chunks,
                "max_length": max_length,
                "max_window_words": max_window_words,
                "use_contrastive_focus": False,
                "best_val_canonical_map3": best_map3,
                "delta_state_dict": state,
            },
            delta_path,
        )

    _save_delta(best_delta, best_val_map3)

    for epoch in range(1, epochs + 1):
        net.train()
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
                use_contrastive_focus=False,
            )
            enc = tokenizer(
                pairs,
                padding=True,
                truncation="only_first",
                max_length=max_length,
                return_tensors="pt",
            )
            logits = net(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
                num_options=len(OPTION_LETTERS),
                chunks_per_option=top_k_chunks,
            )
            target_idx = OPTION_LETTERS.index(q.answer)
            target_tensor = torch.tensor([target_idx], dtype=torch.long, device=device)
            step_loss = F.cross_entropy(logits.unsqueeze(0), target_tensor)
            loss = step_loss / grad_accum_steps
            loss.backward()
            running_loss += float(step_loss.item())

            if step_idx % grad_accum_steps == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_metrics = _eval_val_canonical(net)
        avg_loss = round(running_loss / max(1, len(order)), 4)
        elapsed = round(time.perf_counter() - t0, 1)
        print(
            f"[Fold {fold}] Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | "
            f"val_canonical={val_metrics} | elapsed={elapsed:.1f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_canonical": val_metrics})

        if float(val_metrics["map3"]) >= best_val_map3:
            best_val_map3 = float(val_metrics["map3"])
            best_delta = extract_delta_state(net)
            _save_delta(best_delta, best_val_map3)

    # Free training state and reload best FP16 delta checkpoint cleanly for OOF + test logits
    del net, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_net, best_tok, _ = load_delta_checkpoint(delta_path, device=device)
    oof_logits = predict_logits_for_questions(
        best_net,
        best_tok,
        val_rows,
        context_cache,
        device,
        top_k_chunks=top_k_chunks,
        max_length=max_length,
        max_window_words=max_window_words,
        use_contrastive_focus=False,
    )
    test_logits = predict_logits_for_questions(
        best_net,
        best_tok,
        test_questions,
        context_cache,
        device,
        top_k_chunks=top_k_chunks,
        max_length=max_length,
        max_window_words=max_window_words,
        use_contrastive_focus=False,
    )

    np.savez(
        fold_dir / "oof_logits.npz",
        ids=np.array([q.question_id for q in val_rows]),
        logits=oof_logits,
        canonical_ids=np.array([q.canonical_id or "" for q in val_rows]),
        answers=np.array([q.answer or "" for q in val_rows]),
    )
    np.savez(
        fold_dir / "test_logits.npz",
        ids=np.array([q.question_id for q in test_questions]),
        logits=test_logits,
    )

    oof_metrics = compute_oof_metrics(
        val_rows,
        {q.question_id: oof_logits[i] for i, q in enumerate(val_rows)},
    )
    print(f"[Fold {fold}] Complete | OOF={oof_metrics}", flush=True)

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
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "history": history,
    }


def run_5fold_cv(
    train_questions: list[MCQQuestion],
    test_questions: list[MCQQuestion],
    context_cache: RAGContextCache,
    output_dir: Path,
    *,
    backbone_name: str = "cross-encoder/nli-deberta-v3-base",
    n_splits: int = 5,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    epochs: int = 2,
    keep_last_n_layers: int = 4,
    top_k_chunks: int = 3,
    max_length: int = 384,
    max_window_words: int = 220,
    lr: float = 2e-5,
    grad_accum_steps: int = 8,
    seed: int = 42,
    resume: bool = False,
    expected_test_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run resumable StratifiedGroupKFold training, OOF evaluation, and test inference."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clustered_train, cluster_audit = assign_canonical_clusters(train_questions)
    cid_to_fold = assign_grouped_folds(clustered_train, n_splits=n_splits, seed=seed)

    fold_summaries: list[dict[str, Any]] = []
    for f in folds:
        if f < 0 or f >= n_splits:
            raise ValueError(f"Fold index {f} out of range for n_splits={n_splits}.")
        fold_dir = output_dir / f"fold_{f}"
        oof_path = fold_dir / "oof_logits.npz"
        test_path = fold_dir / "test_logits.npz"

        train_rows = [
            q for q in clustered_train if q.canonical_id is not None and cid_to_fold[q.canonical_id] != f
        ]
        val_rows = [
            q for q in clustered_train if q.canonical_id is not None and cid_to_fold[q.canonical_id] == f
        ]

        if resume and oof_path.is_file() and test_path.is_file():
            oof_npz = np.load(oof_path, allow_pickle=False)
            oof_by_qid = {
                str(qid): oof_npz["logits"][idx] for idx, qid in enumerate(oof_npz["ids"])
            }
            oof_metrics = compute_oof_metrics(val_rows, oof_by_qid)
            print(
                f"[Fold {f}] Resumed existing OOF/test logits from {fold_dir} | OOF={oof_metrics}",
                flush=True,
            )
            fold_summaries.append(
                {
                    "fold": f,
                    "resumed": True,
                    "delta_checkpoint": str(fold_dir / "best_delta.pt"),
                    "oof_metrics": oof_metrics,
                }
            )
            continue

        summary = _train_single_fold(
            f,
            train_rows,
            val_rows,
            test_questions,
            context_cache,
            fold_dir,
            backbone_name=backbone_name,
            epochs=epochs,
            keep_last_n_layers=keep_last_n_layers,
            top_k_chunks=top_k_chunks,
            max_length=max_length,
            max_window_words=max_window_words,
            lr=lr,
            grad_accum_steps=grad_accum_steps,
            seed=seed,
        )
        fold_summaries.append(summary)

    # Aggregate all completed folds under output_dir
    completed_folds: list[int] = []
    oof_logits_by_qid: dict[str, np.ndarray] = {}
    fold_test_normed: list[np.ndarray] = []
    test_ids_ref: list[str] = [q.question_id for q in test_questions]

    for f in range(n_splits):
        fold_dir = output_dir / f"fold_{f}"
        oof_path = fold_dir / "oof_logits.npz"
        test_path = fold_dir / "test_logits.npz"
        if not (oof_path.is_file() and test_path.is_file()):
            continue
        completed_folds.append(f)
        oof_npz = np.load(oof_path, allow_pickle=False)
        for idx, qid in enumerate(oof_npz["ids"]):
            oof_logits_by_qid[str(qid)] = np.asarray(oof_npz["logits"][idx], dtype=np.float32)

        test_npz = np.load(test_path, allow_pickle=False)
        test_id_map = {
            str(qid): np.asarray(test_npz["logits"][idx], dtype=np.float32)
            for idx, qid in enumerate(test_npz["ids"])
        }
        aligned_test = np.stack([test_id_map[qid] for qid in test_ids_ref], axis=0)
        fold_test_normed.append(z_normalize_logits(aligned_test))

    if not completed_folds:
        raise RuntimeError(f"No completed folds found in {output_dir}.")

    ordered_oof_qs = [q for q in clustered_train if q.question_id in oof_logits_by_qid]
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

    oof_overall = compute_oof_metrics(clustered_train, oof_logits_by_qid)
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
        "backbone": backbone_name,
        "n_splits": n_splits,
        "completed_folds": completed_folds,
        "seed": seed,
        "epochs": epochs,
        "keep_last_n_layers": keep_last_n_layers,
        "top_k_chunks": top_k_chunks,
        "max_length": max_length,
        "max_window_words": max_window_words,
        "lr": lr,
        "cluster_audit": cluster_audit,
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
    print(f"Aggregated OOF ({len(completed_folds)} folds): {oof_overall}", flush=True)
    print(f"Wrote submission to {sub_path} and report to {report_path}", flush=True)
    return report


def _dataframe_to_questions(df: pd.DataFrame) -> list[MCQQuestion]:
    questions: list[MCQQuestion] = []
    for idx, row in df.iterrows():
        q = MCQQuestion.from_record(row.to_dict(), idx=int(idx) if isinstance(idx, int) else 0)
        q.clean_prompt = strip_prompt_wrappers(q.prompt, lowercase=False)
        questions.append(q)
    return questions


def blend_cv_runs(
    run_dirs: Sequence[Path],
    weights: Sequence[float] | None,
    train_df: pd.DataFrame,
    output_csv: Path,
    *,
    expected_test_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Blend completed 5-fold CV runs using z-normalized OOF & test logits."""
    if not run_dirs:
        raise ValueError("run_dirs must contain at least one CV directory.")
    if weights is None:
        norm_weights = [1.0 / len(run_dirs)] * len(run_dirs)
    else:
        if len(weights) != len(run_dirs):
            raise ValueError("weights length must match run_dirs length.")
        total_w = float(sum(weights))
        if total_w <= 0.0:
            raise ValueError("Sum of blend weights must be positive.")
        norm_weights = [float(w) / total_w for w in weights]

    train_questions = _dataframe_to_questions(train_df)
    clustered_train, _ = assign_canonical_clusters(train_questions)

    per_run_metrics: dict[str, dict[str, dict[str, float]]] = {}
    blended_oof_by_qid: dict[str, np.ndarray] = {}
    blended_test_logits: np.ndarray | None = None
    test_ids_ref: list[str] | None = None

    for run_dir, weight in zip(run_dirs, norm_weights, strict=True):
        oof_path = run_dir / "oof_logits.npz"
        test_path = run_dir / "test_logits_mean.npz"
        if not oof_path.is_file() or not test_path.is_file():
            raise FileNotFoundError(
                f"Expected oof_logits.npz and test_logits_mean.npz in {run_dir}"
            )

        oof_npz = np.load(oof_path, allow_pickle=False)
        raw_oof_logits = np.asarray(oof_npz["logits"], dtype=np.float32)
        raw_by_qid = {
            str(qid): raw_oof_logits[idx] for idx, qid in enumerate(oof_npz["ids"])
        }
        per_run_metrics[str(run_dir)] = compute_oof_metrics(clustered_train, raw_by_qid)

        norm_oof_logits = z_normalize_logits(raw_oof_logits)
        for idx, qid in enumerate(oof_npz["ids"]):
            qid_str = str(qid)
            contrib = weight * norm_oof_logits[idx]
            if qid_str not in blended_oof_by_qid:
                blended_oof_by_qid[qid_str] = contrib.copy()
            else:
                blended_oof_by_qid[qid_str] += contrib

        test_npz = np.load(test_path, allow_pickle=False)
        cur_ids = [str(qid) for qid in test_npz["ids"]]
        raw_test_logits = np.asarray(test_npz["logits"], dtype=np.float32)
        if test_ids_ref is None:
            test_ids_ref = cur_ids
            aligned_test = raw_test_logits
        else:
            id_to_row = {qid: raw_test_logits[idx] for idx, qid in enumerate(cur_ids)}
            aligned_test = np.stack([id_to_row[qid] for qid in test_ids_ref], axis=0)

        norm_test = z_normalize_logits(aligned_test)
        if blended_test_logits is None:
            blended_test_logits = (weight * norm_test).astype(np.float32)
        else:
            blended_test_logits += (weight * norm_test).astype(np.float32)

    assert test_ids_ref is not None and blended_test_logits is not None
    blended_oof_metrics = compute_oof_metrics(clustered_train, blended_oof_by_qid)
    sub_path = write_validated_submission(
        test_ids_ref,
        blended_test_logits,
        output_csv,
        expected_ids=expected_test_ids,
    )

    return {
        "run_dirs": [str(p) for p in run_dirs],
        "weights": norm_weights,
        "per_run_oof": per_run_metrics,
        "blended_oof": blended_oof_metrics,
        "submission_csv": str(sub_path),
    }
