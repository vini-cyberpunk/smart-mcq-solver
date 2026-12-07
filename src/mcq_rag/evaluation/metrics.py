"""Retrieval and MCQ answer evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from mcq_rag.schemas import MCQPrediction, MCQQuestion, OptionLetter


def score_single_map3(true_answer: OptionLetter, ranked_options: Iterable[str]) -> float:
    """Compute MAP@3 (equivalently RR@3 for single-target MCQ) over unique top-3 options."""
    seen: list[str] = []
    for opt in ranked_options:
        norm = str(opt).strip().upper()
        if norm in {"A", "B", "C", "D", "E"} and norm not in seen:
            seen.append(norm)
        if len(seen) == 3:
            break
    for rank_idx, opt in enumerate(seen):
        if opt == true_answer:
            return 1.0 / (rank_idx + 1)
    return 0.0


def compute_mcq_metrics(
    questions: list[MCQQuestion],
    predictions: list[MCQPrediction],
) -> dict[str, float]:
    """Compute answer ranking, reliability, citation, latency, and token/cost metrics."""
    if len(questions) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(questions)} questions vs {len(predictions)} predictions."
        )
    if not questions:
        raise ValueError("Cannot compute MCQ metrics over an empty list.")

    pred_by_id = {p.question_id: p for p in predictions}
    map3_scores: list[float] = []
    valid_map3_scores: list[float] = []
    top1_hits: list[float] = []
    top3_hits: list[float] = []
    invalid_flags: list[float] = []
    abstain_flags: list[float] = []
    cite_validities: list[float] = []
    rewrite_flags: list[float] = []
    latencies: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_cost_usd = 0.0

    for idx, q in enumerate(questions):
        pred = pred_by_id.get(q.question_id) or predictions[idx]
        if q.answer is None:
            raise ValueError(f"Question {q.question_id} has no ground-truth answer label.")

        is_valid = bool(pred.is_valid_output and len(pred.ranked_options) > 0)
        invalid_flags.append(0.0 if is_valid else 1.0)
        abstain_flags.append(1.0 if pred.abstained else 0.0)
        rewrite_flags.append(1.0 if pred.query_rewritten else 0.0)
        latencies.append(float(pred.latency_ms))
        prompt_tokens += int(pred.prompt_tokens)
        completion_tokens += int(pred.completion_tokens)
        total_tokens += int(pred.total_tokens)
        total_cost_usd += float(pred.estimated_cost_usd)

        if pred.cited_chunk_ids:
            cite_validities.append(float(pred.citation_validity))

        if is_valid and not pred.abstained:
            sc = score_single_map3(q.answer, pred.ranked_options)
            t1 = 1.0 if pred.ranked_options[0] == q.answer else 0.0
            t3 = 1.0 if q.answer in pred.ranked_options[:3] else 0.0
            valid_map3_scores.append(sc)
        elif is_valid:
            # Abstained questions retain score 0.0 in overall MAP@3 while tracked separately
            sc = 0.0
            t1 = 0.0
            t3 = 0.0
        else:
            sc = 0.0
            t1 = 0.0
            t3 = 0.0

        map3_scores.append(sc)
        top1_hits.append(t1)
        top3_hits.append(t3)

    lat_arr = np.asarray(latencies, dtype=np.float64)
    return {
        "num_questions": float(len(questions)),
        "map3": round(float(np.mean(map3_scores)), 4),
        "recall@3": round(float(np.mean(top3_hits)), 4),
        "map3_valid_non_abstained": round(
            float(np.mean(valid_map3_scores)) if valid_map3_scores else 0.0, 4
        ),
        "top1_accuracy": round(float(np.mean(top1_hits)), 4),
        "top3_accuracy": round(float(np.mean(top3_hits)), 4),
        "mrr": round(float(np.mean(map3_scores)), 4),
        "invalid_output_rate": round(float(np.mean(invalid_flags)), 4),
        "abstention_rate": round(float(np.mean(abstain_flags)), 4),
        "mean_citation_validity": round(
            float(np.mean(cite_validities)) if cite_validities else 0.0, 4
        ),
        "query_rewrite_rate": round(float(np.mean(rewrite_flags)), 4),
        "mean_latency_ms": round(float(np.mean(lat_arr)), 2),
        "p50_latency_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "total_prompt_tokens": float(prompt_tokens),
        "total_completion_tokens": float(completion_tokens),
        "total_tokens": float(total_tokens),
        "total_cost_usd": round(total_cost_usd, 6),
    }


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def compute_retrieval_metrics(
    qrels: dict[str, set[str]],
    retrieved_ids: dict[str, list[str]],
    ks: list[int] | None = None,
) -> dict[str, float]:
    """Compute Recall@K, Precision@K, HitRate@K, nDCG@K, and MRR over verified qrels.

    Each query's ranked candidate IDs are deduplicated in order so document-level qrels
    cannot be artificially inflated by multiple chunks from the same document.
    """
    if not qrels:
        raise ValueError("qrels cannot be empty.")
    eval_ks = sorted(set(ks or [1, 3, 5, 10]))

    recalls: dict[int, list[float]] = {k: [] for k in eval_ks}
    precisions: dict[int, list[float]] = {k: [] for k in eval_ks}
    hit_rates: dict[int, list[float]] = {k: [] for k in eval_ks}
    ndcgs: dict[int, list[float]] = {k: [] for k in eval_ks}
    mrr_list: list[float] = []

    for qid, rel_set in qrels.items():
        if not rel_set:
            continue
        ranked = _dedupe_preserve_order(retrieved_ids.get(qid, []))

        rr = 0.0
        for rank_idx, item_id in enumerate(ranked, start=1):
            if item_id in rel_set:
                rr = 1.0 / rank_idx
                break
        mrr_list.append(rr)

        for k in eval_ks:
            top_k = ranked[:k]
            hits = sum(1 for item_id in top_k if item_id in rel_set)
            recalls[k].append(hits / len(rel_set))
            precisions[k].append(hits / k)
            hit_rates[k].append(1.0 if hits > 0 else 0.0)

            dcg = sum(
                1.0 / math.log2(idx + 2)
                for idx, item_id in enumerate(top_k)
                if item_id in rel_set
            )
            ideal_hits = min(len(rel_set), k)
            idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
            ndcgs[k].append((dcg / idcg) if idcg > 0 else 0.0)

    metrics: dict[str, float] = {
        "num_qrel_queries": float(len(mrr_list)),
        "mrr": round(float(np.mean(mrr_list)) if mrr_list else 0.0, 4),
    }
    for k in eval_ks:
        metrics[f"recall@{k}"] = round(float(np.mean(recalls[k])) if recalls[k] else 0.0, 4)
        metrics[f"precision@{k}"] = round(float(np.mean(precisions[k])) if precisions[k] else 0.0, 4)
        metrics[f"hit_rate@{k}"] = round(float(np.mean(hit_rates[k])) if hit_rates[k] else 0.0, 4)
        metrics[f"ndcg@{k}"] = round(float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0, 4)
    return metrics
