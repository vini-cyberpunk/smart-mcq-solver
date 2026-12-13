"""Unit tests for Transformer-safe preprocessing, imbalance handling, and EDA audits."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from mcq_rag.evaluation.eda import (
    audit_duplicates_and_cluster_imbalance,
    audit_surface_and_synonym_shifts,
    audit_unicode_and_unk_artifacts,
)
from mcq_rag.preprocessing import (
    MCQPreprocessingPipeline,
    PreprocessingConfig,
    balance_training_dataset,
    clean_mcq_question,
    clean_transformer_text,
)
from mcq_rag.schemas import MCQQuestion


def _make_question(
    qid: str,
    prompt: str,
    options: dict[str, str],
    answer: str | None = "B",
    canonical_id: str | None = None,
) -> MCQQuestion:
    return MCQQuestion.from_record(
        {
            "id": qid,
            "prompt": prompt,
            "A": options["A"],
            "B": options["B"],
            "C": options["C"],
            "D": options["D"],
            "E": options["E"],
            "answer": answer,
            "canonical_id": canonical_id,
        }
    )


def test_clean_transformer_text_idempotent_and_preserves_scientific_semantics() -> None:
    raw = "  Choose the\xa0correct\u200b answer: What is d = 1.9\u00b710\u201112 m/V vs kg\u00b7m3\u00b7s\u22123\u00b7A\u22121 for \u03c1\u0302 and tensor\u2013vector\u2013scalar ATP?  "
    once = clean_transformer_text(raw)
    twice = clean_transformer_text(once)
    assert once == twice
    assert "\u2011" not in once
    assert "\xa0" not in once
    assert "\u200b" not in once
    assert "1.9\u00b710-12 m/V" in once
    # Preserve minus sign (U+2212), en-dash (U+2013), combining hat, and uppercase acronyms
    assert "kg\u00b7m3\u00b7s\u22123\u00b7A\u22121" in once
    assert "tensor\u2013vector\u2013scalar" in once
    assert "\u03c1\u0302" in once
    assert "ATP" in once


def test_clean_mcq_question_idempotent_and_preserves_negations() -> None:
    q = _make_question(
        "q1",
        "Choose the correct answer: Which process does NOT require ATP among the listed options.",
        {
            "A": "Active transport\u2011driven pump",
            "B": "Passive diffusion without ATP.",
            "C": "Endocytosis in\xa0cells.",
            "D": "Exocytosis.",
            "E": "Sodium-potassium pump.",
        },
        answer="B",
    )
    cleaned1 = clean_mcq_question(q)
    cleaned2 = clean_mcq_question(cleaned1)
    assert cleaned1 == cleaned2
    assert cleaned1.prompt == "Which process does NOT require ATP"
    assert cleaned1.clean_prompt == "Which process does NOT require ATP"
    assert "NOT" in cleaned1.prompt
    assert "without" in cleaned1.options["B"]
    assert cleaned1.options["A"] == "Active transport-driven pump"
    assert cleaned1.options["C"] == "Endocytosis in cells."
    assert cleaned1.answer == "B"


def test_balance_training_dataset_handles_skew_clusters_and_preserves_semantics() -> None:
    # Build 20 skewed questions across 4 canonical clusters (sizes: 10, 5, 3, 2; mostly labeled B)
    questions: list[MCQQuestion] = []
    # Cluster 1 (10 rows, 7 wrapper clones + 3 synonym-perturbed realizations, answer B)
    base_opts_1 = {
        "A": "An active mechanism using ATP.",
        "B": "A passive framework requiring no cellular energy.",
        "C": "A metallic bond in solids.",
        "D": "A proton gradient across air.",
        "E": "A static charge layer.",
    }
    wrappers = [
        "What is osmosis?",
        "Choose the correct answer: What is osmosis?",
        "Pick the best possible answer: What is osmosis? carefully.",
        "Identify the correct statement: What is osmosis? among the listed options.",
        "Determine the correct option: What is osmosis? based on the given context.",
        "Select the most accurate option: What is osmosis? from the following choices.",
        "Which of the following is correct? What is osmosis?",
    ]
    for i, w in enumerate(wrappers):
        questions.append(_make_question(f"c1_w{i}", w, base_opts_1, answer="B", canonical_id="C001"))
    # Synonym-perturbed variants inside Cluster 1 (must be preserved when deduplicating wrapper clones)
    for j, word in enumerate(("system", "structure", "principle")):
        opts = dict(base_opts_1)
        opts["B"] = f"A passive {word} requiring no cellular energy."
        questions.append(
            _make_question(f"c1_syn{j}", "What is osmosis?", opts, answer="B", canonical_id="C001")
        )

    # Cluster 2 (5 rows, answer B)
    for i in range(5):
        questions.append(
            _make_question(
                f"c2_{i}",
                wrappers[i],
                {
                    "A": "Gamma emission.",
                    "B": "Alpha decay emits a helium-4 nucleus.",
                    "C": "Beta capture.",
                    "D": "Muon decay.",
                    "E": "Neutron scatter.",
                },
                answer="B",
                canonical_id="C002",
            )
        )

    # Cluster 3 (3 rows, answer C)
    for i in range(3):
        questions.append(
            _make_question(
                f"c3_{i}",
                wrappers[i],
                {
                    "A": "1.9\u00b710\u201112 m/V",
                    "B": "2.5\u00b710\u201112 m/V",
                    "C": "3.1\u00b710\u201112 m/V",
                    "D": "4.2\u00b710\u201112 m/V",
                    "E": "5.8\u00b710\u201112 m/V",
                },
                answer="C",
                canonical_id="C003",
            )
        )

    # Cluster 4 (2 rows, answer B)
    for i in range(2):
        questions.append(
            _make_question(
                f"c4_{i}",
                wrappers[i],
                {
                    "A": "Isothermal expansion.",
                    "B": "Adiabatic process transfers zero heat.",
                    "C": "Isobaric heating.",
                    "D": "Isochoric cooling.",
                    "E": "Free expansion with work.",
                },
                answer="B",
                canonical_id="C004",
            )
        )

    cfg = PreprocessingConfig(
        deduplicate_clean_realizations=True,
        cluster_weight_power=1.0,
        balance_option_slots=True,
        seed=42,
    )
    pipeline = MCQPreprocessingPipeline(cfg)
    batch1 = pipeline.fit_transform_train(questions)
    batch2 = pipeline.fit_transform_train(questions)

    # Deterministic output
    assert batch1.questions == batch2.questions
    assert batch1.sample_weights == pytest.approx(batch2.sample_weights)

    # Wrapper clones collapsed (7->1 in C1, 5->1 in C2, 3->1 in C3, 2->1 in C4) + 3 C1 synonym variants = 7
    assert len(batch1.questions) == 7
    assert batch1.audit_report["before"]["unk_hyphen_count"] == 15
    assert batch1.audit_report["after"]["unk_hyphen_count"] == 0

    # Cluster weight balance: every canonical cluster has identical total weight sum
    assert batch1.audit_report["after"]["clusters"]["cluster_weight_ratio"] == pytest.approx(1.0)
    assert sum(batch1.sample_weights) == pytest.approx(len(batch1.questions))

    # Slot balance: A..E differ by at most 1 (before was heavily skewed to B=17/20)
    after_counts = list(batch1.audit_report["after"]["labels"]["counts"].values())
    assert max(after_counts) - min(after_counts) <= 1

    # Semantic preservation: gold text and 5-option multiset unchanged for every question
    orig_by_id = {q.question_id: clean_mcq_question(q, cfg) for q in questions}
    for out_q in batch1.questions:
        assert out_q.answer is not None
        orig_q = orig_by_id[out_q.question_id]
        assert orig_q.answer is not None
        assert out_q.options[out_q.answer] == orig_q.options[orig_q.answer]
        assert Counter(out_q.options.values()) == Counter(orig_q.options.values())


def test_transform_eval_never_permutes_or_drops_unlabeled_rows() -> None:
    unlabeled = [
        _make_question(
            "t1",
            "Choose the correct answer: What is GP\u2011B?",
            {"A": "a1", "B": "b1", "C": "c1", "D": "d1", "E": "e1"},
            answer=None,
        ),
        _make_question(
            "t2",
            "What is GP\u2011B?",
            {"A": "a1", "B": "b1", "C": "c1", "D": "d1", "E": "e1"},
            answer=None,
        ),
    ]
    pipeline = MCQPreprocessingPipeline(PreprocessingConfig())
    out = pipeline.transform_eval(unlabeled)
    assert len(out) == 2
    assert out[0].options == unlabeled[0].options
    assert out[0].prompt == "What is GP-B?"
    assert out[1].prompt == "What is GP-B?"

    with pytest.raises(ValueError, match="answer labels"):
        balance_training_dataset(unlabeled)


def test_eda_diagnostics_and_real_csv_if_present() -> None:
    raw_train = Path("data/raw/train.csv")
    raw_test = Path("data/raw/test.csv")
    if not (raw_train.is_file() and raw_test.is_file()):
        pytest.skip("Raw Kaggle CSVs not present in workspace.")

    tr_df = pd.read_csv(raw_train)
    te_df = pd.read_csv(raw_test)

    uni_audit = audit_unicode_and_unk_artifacts(tr_df, te_df)
    assert uni_audit["train"]["u2011_non_breaking_hyphen_count"] == 50
    assert uni_audit["test"]["u2011_non_breaking_hyphen_count"] == 5

    dup_audit = audit_duplicates_and_cluster_imbalance(tr_df, te_df)
    assert dup_audit["train_exact_row_duplicates"] == 183
    assert dup_audit["train_unique_clean_realizations"] == 620
    assert dup_audit["cluster_summary"]["canonical_clusters"] == 200
    assert dup_audit["test_covered_train_clusters"] == 200

    surf_audit = audit_surface_and_synonym_shifts(tr_df, te_df)
    assert surf_audit["train_wrapper_breakdown"]["wrapped_pct"] == 90.0
    assert surf_audit["test_wrapper_breakdown"]["wrapped_pct"] == 60.0

    # Verify preprocessing pipeline end-to-end on real CSVs
    pipeline = MCQPreprocessingPipeline(PreprocessingConfig())
    audit = pipeline.audit_dataframes(tr_df, te_df)
    assert audit["train_audit"]["before"]["unk_hyphen_count"] == 50
    assert audit["train_audit"]["after"]["unk_hyphen_count"] == 0
    assert audit["test_before_unk_hyphens"] == 5
    assert audit["test_after_unk_hyphens"] == 0
    assert audit["train_audit"]["after"]["num_rows"] == 620
    assert audit["train_audit"]["after"]["clusters"]["cluster_weight_ratio"] == pytest.approx(1.0)
    assert audit["train_audit"]["after"]["labels"]["chi2_pvalue"] > 0.99
