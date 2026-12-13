"""Transformer/NLI-safe MCQ preprocessing and leak-free imbalance handling."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import chisquare

from mcq_rag.ingestion.dataset import assign_canonical_clusters
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion, OptionLetter
from mcq_rag.utils.text import strip_prompt_wrappers

_ZERO_WIDTH_CHARS: tuple[str, ...] = ("\u200b", "\ufeff", "\u200e", "\u200f", "\u00ad")
_NBSP_CHARS: tuple[str, ...] = ("\xa0", "\u2007", "\u202f")
# Hyphens that cause DeBERTa SentencePiece [UNK] or lexical-split bugs; preserves U+2212 (−) & U+2013 (–)
_UNK_HYPHEN_CHARS: tuple[str, ...] = ("\u2010", "\u2011", "\u2012", "\u2043")


class PreprocessingConfig(BaseModel):
    """Configuration for Transformer-safe cleaning and train-only imbalance handling."""

    strip_wrappers: bool = True
    normalize_whitespace_and_invisible: bool = True
    normalize_unk_hyphens: bool = True
    deduplicate_clean_realizations: bool = True
    cluster_weight_power: float = Field(default=1.0, ge=0.0, le=2.0)
    balance_option_slots: bool = True
    seed: int = 42


@dataclass
class PreprocessedTrainBatch:
    """Output of train-only preprocessing and imbalance balancing with audit telemetry."""

    questions: list[MCQQuestion]
    sample_weights: list[float]
    audit_report: dict[str, Any]


def clean_transformer_text(
    text: str,
    *,
    normalize_invisible: bool = True,
    normalize_hyphens: bool = True,
) -> str:
    """Apply lossless, idempotent cleaning safe for DeBERTa NLI cross-encoders.

    Preserves scientific casing, acronyms, numbers, units, negations, Greek/math symbols,
    minus signs (U+2212), and en-dashes (U+2013), while eliminating invisible control chars
    and non-standard hyphen glyphs (e.g., U+2011) that trigger [UNK] tokens.
    """
    cleaned = text
    if normalize_invisible:
        for ch in _ZERO_WIDTH_CHARS:
            cleaned = cleaned.replace(ch, "")
        for ch in _NBSP_CHARS:
            cleaned = cleaned.replace(ch, " ")
    if normalize_hyphens:
        for ch in _UNK_HYPHEN_CHARS:
            cleaned = cleaned.replace(ch, "-")
    return " ".join(cleaned.strip().split())


def clean_mcq_question(
    question: MCQQuestion,
    config: PreprocessingConfig | None = None,
) -> MCQQuestion:
    """Clean prompt and all five options of an MCQQuestion without altering labels or semantics."""
    cfg = config or PreprocessingConfig()
    norm_inv = cfg.normalize_whitespace_and_invisible
    norm_hyph = cfg.normalize_unk_hyphens

    cleaned_prompt = clean_transformer_text(
        question.prompt,
        normalize_invisible=norm_inv,
        normalize_hyphens=norm_hyph,
    )
    stripped_prompt = (
        strip_prompt_wrappers(cleaned_prompt, lowercase=False)
        if cfg.strip_wrappers
        else cleaned_prompt
    )
    final_prompt = stripped_prompt if cfg.strip_wrappers else cleaned_prompt
    cleaned_options: dict[OptionLetter, str] = {
        opt: clean_transformer_text(
            question.options[opt],
            normalize_invisible=norm_inv,
            normalize_hyphens=norm_hyph,
        )
        for opt in OPTION_LETTERS
    }
    return MCQQuestion(
        question_id=question.question_id,
        prompt=final_prompt,
        options=cleaned_options,
        answer=question.answer,
        canonical_id=question.canonical_id,
        clean_prompt=stripped_prompt,
    )


def permute_option_slots(
    question: MCQQuestion,
    target_gold_slot: OptionLetter,
    rng: random.Random,
) -> MCQQuestion:
    """Move gold option text to `target_gold_slot` and deterministically shuffle distractors."""
    if question.answer is None:
        raise ValueError(f"Cannot permute option slots for unlabeled question {question.question_id}")
    gold_text = question.options[question.answer]
    distractor_texts = [question.options[opt] for opt in OPTION_LETTERS if opt != question.answer]
    rng.shuffle(distractor_texts)

    remaining_slots = [opt for opt in OPTION_LETTERS if opt != target_gold_slot]
    new_options: dict[OptionLetter, str] = {target_gold_slot: gold_text}
    for slot, text in zip(remaining_slots, distractor_texts, strict=True):
        new_options[slot] = text

    return question.model_copy(update={"options": new_options, "answer": target_gold_slot})


def _label_stats(questions: Sequence[MCQQuestion], weights: Sequence[float] | None = None) -> dict[str, Any]:
    counts = Counter(q.answer for q in questions if q.answer is not None)
    ordered = [int(counts.get(opt, 0)) for opt in OPTION_LETTERS]
    total = sum(ordered)
    if total >= 5:
        chi2_stat, p_val = chisquare(ordered)
        chi2_f, p_f = float(chi2_stat), float(p_val)
    else:
        chi2_f, p_f = 0.0, 1.0

    weighted_mass: dict[str, float] = {}
    if weights is not None and len(weights) == len(questions):
        mass: dict[str, float] = {opt: 0.0 for opt in OPTION_LETTERS}
        for q, w in zip(questions, weights, strict=True):
            if q.answer is not None:
                mass[q.answer] += float(w)
        weighted_mass = {opt: round(mass[opt], 4) for opt in OPTION_LETTERS}

    return {
        "counts": dict(zip(OPTION_LETTERS, ordered, strict=True)),
        "chi2_stat": round(chi2_f, 4),
        "chi2_pvalue": float(p_f),
        "max_min_ratio": round(max(ordered) / max(1, min(ordered)), 4) if ordered else 1.0,
        "weighted_mass": weighted_mass,
    }


def _cluster_weight_stats(
    questions: Sequence[MCQQuestion],
    weights: Sequence[float],
) -> dict[str, Any]:
    per_cluster_counts: Counter[str] = Counter()
    per_cluster_mass: dict[str, float] = {}
    for q, w in zip(questions, weights, strict=True):
        cid = q.canonical_id or q.question_id
        per_cluster_counts[cid] += 1
        per_cluster_mass[cid] = per_cluster_mass.get(cid, 0.0) + float(w)

    count_vals = list(per_cluster_counts.values()) or [0]
    mass_vals = list(per_cluster_mass.values()) or [0.0]
    return {
        "num_clusters": len(per_cluster_counts),
        "min_rows_per_cluster": int(min(count_vals)),
        "max_rows_per_cluster": int(max(count_vals)),
        "min_cluster_weight_sum": round(float(min(mass_vals)), 4),
        "max_cluster_weight_sum": round(float(max(mass_vals)), 4),
        "cluster_weight_ratio": round(
            float(max(mass_vals)) / max(1e-9, float(min(mass_vals))), 4
        ),
    }


def _count_unk_hyphens(questions: Sequence[MCQQuestion]) -> int:
    total = 0
    for q in questions:
        texts = [q.prompt, *(q.options[o] for o in OPTION_LETTERS)]
        for t in texts:
            for ch in _UNK_HYPHEN_CHARS:
                total += t.count(ch)
    return total


def _deduplicate_clean_realizations(questions: Sequence[MCQQuestion]) -> list[MCQQuestion]:
    """Deduplicate pure wrapper clones sharing exact cleaned prompt and option texts."""
    seen: set[tuple[str, ...]] = set()
    unique: list[MCQQuestion] = []
    for q in questions:
        key = (
            (q.clean_prompt or q.prompt).strip().lower(),
            *(q.options[opt].strip().lower() for opt in OPTION_LETTERS),
        )
        if key not in seen:
            seen.add(key)
            unique.append(q)
    return unique


def balance_training_dataset(
    questions: Sequence[MCQQuestion],
    config: PreprocessingConfig | None = None,
) -> PreprocessedTrainBatch:
    """Clean, optionally deduplicate, weight by canonical cluster, and slot-balance training MCQs.

    All clustering, weighting, and slot permutation happen strictly on `questions` so no
    validation or test information ever leaks into training preprocessing.
    """
    cfg = config or PreprocessingConfig()
    if not questions:
        raise ValueError("Cannot preprocess an empty training question list.")
    if any(q.answer is None for q in questions):
        raise ValueError("All training questions must have ground-truth answer labels.")

    raw_list = list(questions)
    if any(q.canonical_id is None for q in raw_list):
        raw_clustered, _ = assign_canonical_clusters(raw_list)
    else:
        raw_clustered = [q.model_copy() for q in raw_list]

    before_unk_hyphens = _count_unk_hyphens(raw_clustered)
    before_wrappers = sum(
        1
        for q in raw_clustered
        if q.prompt.strip() != strip_prompt_wrappers(q.prompt, lowercase=False).strip()
    )
    before_labels = _label_stats(raw_clustered, [1.0] * len(raw_clustered))
    before_clusters = _cluster_weight_stats(raw_clustered, [1.0] * len(raw_clustered))

    cleaned = [clean_mcq_question(q, cfg) for q in raw_clustered]
    working = (
        _deduplicate_clean_realizations(cleaned)
        if cfg.deduplicate_clean_realizations
        else cleaned
    )

    cluster_counts = Counter(q.canonical_id or q.question_id for q in working)
    raw_weights = [
        1.0 / math.pow(max(1, cluster_counts[q.canonical_id or q.question_id]), cfg.cluster_weight_power)
        for q in working
    ]
    mean_w = float(np.mean(raw_weights))
    weights = [float(w / mean_w) if mean_w > 0.0 else 1.0 for w in raw_weights]

    if cfg.balance_option_slots:
        rng = random.Random(cfg.seed)
        # Assign balanced 5-slot cycles stratified by descending sample weight so both counts
        # and weighted slot mass stay balanced across A..E.
        order = sorted(range(len(working)), key=lambda idx: weights[idx], reverse=True)
        target_slots: list[OptionLetter] = ["A"] * len(working)
        for block_start in range(0, len(order), len(OPTION_LETTERS)):
            block = order[block_start : block_start + len(OPTION_LETTERS)]
            slot_pool = list(OPTION_LETTERS)
            rng.shuffle(slot_pool)
            for pos, q_idx in enumerate(block):
                target_slots[q_idx] = slot_pool[pos]

        balanced_questions = [
            permute_option_slots(q, target_slots[idx], rng)
            for idx, q in enumerate(working)
        ]
    else:
        balanced_questions = working

    after_unk_hyphens = _count_unk_hyphens(balanced_questions)
    after_labels = _label_stats(balanced_questions, weights)
    after_clusters = _cluster_weight_stats(balanced_questions, weights)

    audit_report = {
        "config": cfg.model_dump(),
        "before": {
            "num_rows": len(raw_clustered),
            "wrapped_prompts": before_wrappers,
            "unk_hyphen_count": before_unk_hyphens,
            "labels": before_labels,
            "clusters": before_clusters,
        },
        "after": {
            "num_rows": len(balanced_questions),
            "unk_hyphen_count": after_unk_hyphens,
            "labels": after_labels,
            "clusters": after_clusters,
        },
    }
    return PreprocessedTrainBatch(
        questions=balanced_questions,
        sample_weights=weights,
        audit_report=audit_report,
    )


def _dataframe_to_questions(df: pd.DataFrame) -> list[MCQQuestion]:
    return [
        MCQQuestion.from_record(row.to_dict(), idx=i)
        for i, (_, row) in enumerate(df.iterrows())
    ]


class MCQPreprocessingPipeline:
    """Composable, config-driven preprocessing pipeline for train, val, and test splits."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def clean_text(self, text: str) -> str:
        """Apply Transformer/NLI-safe cleaning to a single text string."""
        return clean_transformer_text(
            text,
            normalize_invisible=self.config.normalize_whitespace_and_invisible,
            normalize_hyphens=self.config.normalize_unk_hyphens,
        )

    def transform_eval(self, questions: Sequence[MCQQuestion]) -> list[MCQQuestion]:
        """Clean evaluation/test MCQs without deduplicating, reweighting, or permuting slots."""
        return [clean_mcq_question(q, self.config) for q in questions]

    def fit_transform_train(self, questions: Sequence[MCQQuestion]) -> PreprocessedTrainBatch:
        """Clean, cluster-balance, and slot-balance labeled training MCQs."""
        return balance_training_dataset(questions, self.config)

    def audit_dataframes(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        *,
        tokenizer: Any | None = None,
    ) -> dict[str, Any]:
        """Compute full before/after cleaning, [UNK], and imbalance proof on raw DataFrames."""
        train_qs = _dataframe_to_questions(train_df)
        test_qs = _dataframe_to_questions(test_df)

        train_batch = self.fit_transform_train(train_qs)
        test_clean = self.transform_eval(test_qs)

        def _tokenizer_unk_fields(qs: Sequence[MCQQuestion]) -> int:
            if tokenizer is None:
                return -1
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if unk_id is None:
                return -1
            hits = 0
            for q in qs:
                for field in (q.prompt, *(q.options[o] for o in OPTION_LETTERS)):
                    if unk_id in tokenizer.encode(field, add_special_tokens=False):
                        hits += 1
            return hits

        return {
            "train_audit": train_batch.audit_report,
            "test_before_unk_hyphens": _count_unk_hyphens(test_qs),
            "test_after_unk_hyphens": _count_unk_hyphens(test_clean),
            "train_before_tokenizer_unk_fields": _tokenizer_unk_fields(train_qs),
            "train_after_tokenizer_unk_fields": _tokenizer_unk_fields(train_batch.questions),
            "test_before_tokenizer_unk_fields": _tokenizer_unk_fields(test_qs),
            "test_after_tokenizer_unk_fields": _tokenizer_unk_fields(test_clean),
        }
