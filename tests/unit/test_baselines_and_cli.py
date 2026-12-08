"""Unit tests for non-RAG baselines, tracker, and CLI entrypoint."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcq_rag.cli import _prediction_cache_key, app
from mcq_rag.config.settings import AppConfig
from mcq_rag.evaluation.baselines import (
    evaluate_majority_baseline,
    evaluate_majority_cv,
    evaluate_tfidf_cosine_baseline,
    evaluate_tfidf_cosine_cv,
    evaluate_tfidf_logreg_cv,
)
from mcq_rag.evaluation.tracker import ExperimentRecord, ExperimentTracker
from mcq_rag.schemas import MCQQuestion
from mcq_rag.submission import validate_submission_rows
from mcq_rag.workflows.consensus import apply_canonical_cluster_consensus


def _make_baseline_questions() -> list[MCQQuestion]:
    qs: list[MCQQuestion] = []
    answers = ["A", "B", "C", "D", "E"]
    for i in range(15):
        ans = answers[i % 5]
        qs.append(
            MCQQuestion(
                question_id=str(i),
                canonical_id=f"C{i:03d}",
                prompt=f"Topic {i} scientific question about phenomenon_{i}?",
                options={
                    "A": f"phenomenon_{i} alpha description" if ans == "A" else f"distractor A {i}",
                    "B": f"phenomenon_{i} beta description" if ans == "B" else f"distractor B {i}",
                    "C": f"phenomenon_{i} gamma description" if ans == "C" else f"distractor C {i}",
                    "D": f"phenomenon_{i} delta description" if ans == "D" else f"distractor D {i}",
                    "E": f"phenomenon_{i} epsilon description" if ans == "E" else f"distractor E {i}",
                },
                answer=ans,  # type: ignore[arg-type]
            )
        )
    return qs


def test_baselines_and_experiment_tracker(tmp_path: Path) -> None:
    qs = _make_baseline_questions()
    _, maj_m = evaluate_majority_baseline(qs[:10], qs[10:])
    assert 0.0 <= maj_m["map3"] <= 1.0

    _, cos_m = evaluate_tfidf_cosine_baseline(qs)
    assert cos_m["map3"] > 0.5

    cv_m = evaluate_tfidf_logreg_cv(qs, n_splits=3, seed=42, grouped=True)
    assert cv_m["num_questions"] == 15.0

    tracker = ExperimentTracker(output_dir=tmp_path / "exp")
    rec = ExperimentRecord(
        experiment_id="unit_exp_1",
        dataset_version="test",
        split_name="val",
        num_questions=15,
        embedding_model="hashing",
        chunking_strategy="recursive_token",
        retrieval_method="hybrid",
        reranker_model="none",
        generation_model="mock",
        workflow_mode="single_pass",
        metrics={"map3": 0.75, "top1_accuracy": 0.6, "top3_accuracy": 0.9, "invalid_output_rate": 0.0, "mean_latency_ms": 12.3},
        execution_time_s=0.5,
    )
    tracker.log(rec)
    tracker.log(rec.model_copy(update={"metrics": {**rec.metrics, "map3": 0.90}}))
    report = tracker.write_markdown_report()
    assert report.exists()
    report_txt = report.read_text(encoding="utf-8")
    assert report_txt.count("`unit_exp_1`") == 1
    assert "0.9000" in report_txt


def test_grouped_cv_baselines_accept_raw_rows_and_return_recall_at_3() -> None:
    questions = _make_baseline_questions()
    questions.extend(
        [
            questions[0].model_copy(
                update={
                    "question_id": "variant-0",
                    "prompt": "Choose the correct answer: Topic 0 scientific question about phenomenon_0?",
                    "canonical_id": None,
                }
            ),
            questions[1].model_copy(
                update={
                    "question_id": "variant-1",
                    "prompt": "Pick the best possible answer: Topic 1 scientific question about phenomenon_1? carefully.",
                    "canonical_id": None,
                }
            ),
        ]
    )
    for evaluator in (evaluate_majority_cv, evaluate_tfidf_cosine_cv):
        metrics = evaluator(questions, n_splits=3, seed=42)
        assert metrics["num_questions"] == len(questions)
        assert 0.0 <= metrics["map3"] <= 1.0
        assert metrics["recall@3"] == metrics["top3_accuracy"]


def test_submission_validator_rejects_bad_ids_and_predictions() -> None:
    expected = ["1", "2"]
    valid_rows = [
        {"ID": "1", "Prediction": "A C E"},
        {"ID": "2", "Prediction": "B D A"},
    ]
    validate_submission_rows(valid_rows, expected)
    with pytest.raises(ValueError, match="IDs"):
        validate_submission_rows(list(reversed(valid_rows)), expected)
    with pytest.raises(ValueError, match="three distinct"):
        validate_submission_rows(
            [{"ID": "1", "Prediction": "A A B"}, valid_rows[1]], expected
        )


def test_mock_provider_cli_writes_and_validates_submission_without_index(tmp_path: Path) -> None:
    input_csv = tmp_path / "test.csv"
    sample_csv = tmp_path / "sample_submission.csv"
    output_csv = tmp_path / "mock_submission.csv"
    with input_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "prompt", *"ABCDE"])
        writer.writeheader()
        for q in _make_baseline_questions()[:2]:
            writer.writerow(
                {
                    "id": q.question_id,
                    "prompt": q.prompt,
                    **q.options,
                }
            )
    with sample_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "Prediction"])
        writer.writeheader()
        writer.writerows(
            [{"ID": "0", "Prediction": "A B C"}, {"ID": "1", "Prediction": "A B C"}]
        )

    result = CliRunner().invoke(
        app,
        [
            "predict",
            "--input",
            str(input_csv),
            "--sample-submission",
            str(sample_csv),
            "--output",
            str(output_csv),
            "--cache-path",
            str(tmp_path / "resume.jsonl"),
            "--provider",
            "mock",
        ],
    )
    assert result.exit_code == 0, result.output
    with output_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    validate_submission_rows(rows, ["0", "1"])


def test_cli_help_succeeds() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "audit-data" in res.stdout
    assert "build-index" in res.stdout


def test_prediction_cache_key_tracks_pipeline_parameters() -> None:
    q = _make_baseline_questions()[0]
    cfg_base = AppConfig()
    cfg_rerank = AppConfig()
    cfg_rerank.reranking.rerank_query_mode = "clean_prompt"
    cfg_parent = AppConfig()
    cfg_parent.reranking.use_parent_text = True
    cfg_think = AppConfig()
    cfg_think.generation.thinking_budget = 512

    keys = {
        _prediction_cache_key(q, cfg_base),
        _prediction_cache_key(q, cfg_rerank),
        _prediction_cache_key(q, cfg_parent),
        _prediction_cache_key(q, cfg_think),
    }
    assert len(keys) == 4


def test_canonical_cluster_consensus_heals_outlier_and_handles_swapped_options() -> None:
    q1 = MCQQuestion(
        question_id="1",
        prompt="What is the contrast between active and passive transport in cells?",
        options={
            "A": "Both require ATP energy",
            "B": "Active transport uses ATP while passive transport follows gradients",
            "C": "Passive uses ATP",
            "D": "Neither crosses membranes",
            "E": "Only osmosis exists",
        },
    )
    q2 = MCQQuestion(
        question_id="2",
        prompt="What is the variation between active and passive transport in cells?",
        options=dict(q1.options),
    )
    # Variant 3 has an outlier prediction A, plus swapped options B <-> C!
    q3 = MCQQuestion(
        question_id="3",
        prompt="What is the difference between active and passive transport in cells?",
        options={
            "A": q1.options["A"],
            "B": q1.options["C"],
            "C": q1.options["B"],
            "D": q1.options["D"],
            "E": q1.options["E"],
        },
    )
    preds = {"1": "B A D", "2": "B D A", "3": "A C B"}
    updated, stats = apply_canonical_cluster_consensus([q1, q2, q3], preds)
    assert stats["rows_updated"] >= 1
    # Variant 3's aligned meaning for q1's B is letter C
    assert updated["1"].startswith("B")
    assert updated["2"].startswith("B")
    assert updated["3"].startswith("C")
    # Unanimous Top-1 variants preserve their own calibrated Rank-2/Rank-3 ordering
    assert updated["1"] == "B A D"
    assert updated["2"] == "B D A"

    # Polarity-aware bipartite alignment must not swap "enhances" <-> "reduces" on synonym swaps
    c1 = MCQQuestion(
        question_id="10",
        prompt="Which statement describes MOND?",
        options={
            "A": "MOND is a theory that reduces the observed missing baryonic mass.",
            "B": "MOND is a theory that increases the discrepancy between mass measurements.",
            "C": "MOND is a theory that explains the missing baryonic mass via cooling.",
            "D": "MOND is a theory that reduces the discrepancy between mass measurements.",
            "E": "MOND is a theory that eliminates the observed missing baryonic mass.",
        },
    )
    c2 = MCQQuestion(
        question_id="11",
        prompt="Which statement characterizes MOND?",
        options={
            "A": "MOND is a framework that reduces the observed missing baryonic mass.",
            "B": "MOND is a framework that enhances the discrepancy between mass measurements.",
            "C": "MOND is a principle that explains the missing baryonic mass via cooling.",
            "D": "MOND is a principle that reduces the discrepancy between mass measurements.",
            "E": "MOND is a principle that eliminates the observed missing baryonic mass.",
        },
    )
    c_preds = {"10": "D E A", "11": "D E A"}
    c_upd, c_stats = apply_canonical_cluster_consensus([c1, c2], c_preds)
    assert c_stats["rows_updated"] == 0
    assert c_upd == c_preds
