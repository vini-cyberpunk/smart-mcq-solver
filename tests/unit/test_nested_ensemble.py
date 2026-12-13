"""Unit tests for cyclic TTA scoring, question-signature RAG lookup, and nested 5-fold calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scripts.ensemble_oof import (
    compute_multiclass_metrics,
    fit_temperature,
    optimize_log_linear_weights,
    run_nested_5fold_ensemble,
)
from scripts.score_decoder_llm import (
    apply_cyclic_permutation,
    compute_question_signature,
    extract_option_logits,
    load_rag_signature_cache,
    resolve_option_token_ids,
    score_question_with_cyclic_tta,
    unpermute_logits,
)

from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.training.dl_rag import question_signature


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        mapping = {letter: 100 + idx for idx, letter in enumerate(OPTION_LETTERS)}
        stripped = text.strip()
        return [mapping[stripped]] if stripped in mapping else [1, 2]


def test_cyclic_tta_permutation_and_scoring_invariance() -> None:
    options = {letter: f"Statement for {letter}" for letter in OPTION_LETTERS}
    for shift in range(5):
        permuted = apply_cyclic_permutation(options, shift)
        raw_scores = np.array([float(ord(permuted[letter].split()[-1])) for letter in OPTION_LETTERS])
        restored = unpermute_logits(raw_scores, shift)
        expected = np.array([float(ord(letter)) for letter in OPTION_LETTERS])
        np.testing.assert_allclose(restored, expected, atol=1e-9)

    def _slot_biased_scorer(prompt_text: str) -> np.ndarray:
        # Simulate intrinsic semantic preference PLUS strong fixed positional slot bias
        intrinsic = np.zeros(5, dtype=np.float64)
        for line in prompt_text.splitlines():
            for slot_idx, slot_letter in enumerate(OPTION_LETTERS):
                prefix = f"{slot_letter}. "
                if line.startswith(prefix):
                    if "Option C payload" in line:
                        intrinsic[slot_idx] = 5.0
                    else:
                        intrinsic[slot_idx] = 1.0
        positional_bias = np.array([0.8, 1.5, -0.4, 0.2, -2.1], dtype=np.float64)
        return intrinsic + positional_bias

    # Average across all 5 cyclic shifts cancels arbitrary positional slot bias identically
    base_opts = {
        letter: ("Option C payload" if letter == "C" else f"Option {letter} payload")
        for letter in OPTION_LETTERS
    }
    res_orig = score_question_with_cyclic_tta(
        _slot_biased_scorer,
        "Which option matches?",
        base_opts,
        "Reference context.",
        None,
        shifts=(0, 1, 2, 3, 4),
    )
    shifted_opts = apply_cyclic_permutation(base_opts, 2)
    res_shifted = unpermute_logits(
        score_question_with_cyclic_tta(
            _slot_biased_scorer,
            "Which option matches?",
            shifted_opts,
            "Reference context.",
            None,
            shifts=(0, 1, 2, 3, 4),
        ),
        2,
    )
    np.testing.assert_allclose(res_orig, res_shifted, atol=1e-9)
    assert int(np.argmax(res_orig)) == 2


def test_question_signature_matches_dl_rag_and_loads_cache(tmp_path: Path) -> None:
    opts = {letter: f"choice {letter}" for letter in OPTION_LETTERS}
    q = MCQQuestion(
        question_id="1",
        prompt="Identify the correct statement: What is entropy? carefully.",
        clean_prompt="What is entropy?",
        options=opts,
    )
    sig_standalone = compute_question_signature("What is entropy?", opts)
    sig_dl = question_signature(q)
    assert sig_standalone == sig_dl

    cache_file = tmp_path / "rag_cache.jsonl"
    cache_file.write_text(
        json.dumps({"sig": sig_standalone, "chunks": [{"title": "Entropy", "text": "Measure of disorder."}]}) + "\n",
        encoding="utf-8",
    )
    loaded = load_rag_signature_cache(cache_file)
    assert sig_standalone in loaded
    assert loaded[sig_standalone][0]["title"] == "Entropy"

    tok = _DummyTokenizer()
    tids = resolve_option_token_ids(tok)
    assert tids == [100, 101, 102, 103, 104]
    vocab_logits = np.arange(120, dtype=np.float64)
    np.testing.assert_allclose(extract_option_logits(vocab_logits, tids), np.array([100.0, 101.0, 102.0, 103.0, 104.0]))


def test_temperature_scaling_monotonicity_and_optimum() -> None:
    rng = np.random.default_rng(7)
    n = 150
    labels = rng.integers(0, 5, size=n)
    true_logits = rng.normal(0.0, 1.0, size=(n, 5))
    true_logits[np.arange(n), labels] += 2.5

    # Temperature invariance + strict calibration improvement: T(scale * logits) == scale * T(logits)
    t_base, _ = fit_temperature(true_logits, labels)
    overconf = true_logits * 4.0
    raw_nll = compute_multiclass_metrics(overconf, labels)["nll"]
    t_opt, cal_nll = fit_temperature(overconf, labels)
    assert cal_nll < raw_nll
    assert t_opt > 1.0
    np.testing.assert_allclose(t_opt / t_base, 4.0, rtol=1e-2)

    # Underconfident logits (scale 0.25x) -> optimal T < t_base and NLL strictly decreases
    underconf = true_logits * 0.25
    raw_under = compute_multiclass_metrics(underconf, labels)["nll"]
    t_under, cal_under = fit_temperature(underconf, labels)
    assert cal_under <= raw_under + 1e-12
    assert t_under < t_base
    np.testing.assert_allclose(t_under / t_base, 0.25, rtol=1e-2)


def test_simplex_weight_bounds_and_nested_cv_zero_leakage() -> None:
    rng = np.random.default_rng(123)
    n_train = 100
    n_test = 20
    labels = rng.integers(0, 5, size=n_train)
    fold_ids = np.repeat(np.arange(5), 20)

    # Strong informative model + pure noise distractors
    good_oof = np.full((n_train, 5), -1.0, dtype=np.float64)
    good_oof[np.arange(n_train), labels] = 3.0
    good_oof += rng.normal(0.0, 0.2, size=(n_train, 5))
    noise1 = rng.normal(0.0, 1.0, size=(n_train, 5))
    noise2 = rng.normal(0.0, 1.0, size=(n_train, 5))

    from scipy.special import log_softmax

    stack = np.stack([log_softmax(good_oof, axis=1), log_softmax(noise1, axis=1), log_softmax(noise2, axis=1)], axis=0)
    w = optimize_log_linear_weights(stack, labels)
    assert np.all(w >= -1e-9)
    assert np.all(w <= 1.0 + 1e-9)
    assert abs(float(np.sum(w)) - 1.0) < 1e-6
    assert w[0] > 0.85

    oof_dict = {"good": good_oof, "n1": noise1, "n2": noise2}
    tst_dict = {
        "good": rng.normal(0.0, 1.0, size=(n_test, 5)),
        "n1": rng.normal(0.0, 1.0, size=(n_test, 5)),
        "n2": rng.normal(0.0, 1.0, size=(n_test, 5)),
    }
    res_orig = run_nested_5fold_ensemble(oof_dict, tst_dict, labels, fold_ids, z_normalize=True)
    assert abs(sum(res_orig["mean_weights"].values()) - 1.0) < 1e-6

    # Mutate labels ONLY in held-out fold 0: inside fold 0's calibration/weights MUST stay identical!
    corrupted_labels = labels.copy()
    corrupted_labels[fold_ids == 0] = (corrupted_labels[fold_ids == 0] + 1) % 5
    res_corrupt = run_nested_5fold_ensemble(oof_dict, tst_dict, corrupted_labels, fold_ids, z_normalize=True)

    np.testing.assert_allclose(res_orig["fold_weights"][0], res_corrupt["fold_weights"][0], atol=1e-12)
    np.testing.assert_allclose(res_orig["fold_temps"][0], res_corrupt["fold_temps"][0], atol=1e-12)


def test_ensemble_oof_cli_writes_validated_submission_and_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv
    import sys

    from scripts.ensemble_oof import main as ensemble_main

    # Build tiny self-contained synthetic CSVs + v4_logits .npz fixtures (CI-safe)
    v4_dir = tmp_path / "v4_logits"
    v4_dir.mkdir()
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    sub_csv = tmp_path / "sample_submission.csv"

    n_canon = 15
    distinct_words = [
        "apple", "barium", "cobalt", "dipole", "electron",
        "fermion", "galaxy", "helium", "inertia", "joule",
        "kelvin", "lepton", "meson", "neutron", "optics",
    ]
    with train_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "prompt", "A", "B", "C", "D", "E", "answer"])
        for c in range(n_canon):
            tag = distinct_words[c]
            for rep_i in range(2):
                qid = str(c * 2 + rep_i + 1)
                w.writerow([
                    qid,
                    f"{tag}stem {tag}query {tag}topic?",
                    f"{tag}alpha",
                    f"{tag}beta",
                    f"{tag}gamma",
                    f"{tag}delta",
                    f"{tag}epsilon",
                    OPTION_LETTERS[c % 5],
                ])

    n_test = 6
    with test_csv.open("w", encoding="utf-8", newline="") as fh, sub_csv.open("w", encoding="utf-8", newline="") as sfh:
        w = csv.writer(fh)
        sw = csv.writer(sfh)
        w.writerow(["id", "prompt", "A", "B", "C", "D", "E"])
        sw.writerow(["ID", "Prediction"])
        for i in range(n_test):
            w.writerow([str(i + 1), f"Test q {i}?", "a", "b", "c", "d", "e"])
            sw.writerow([str(i + 1), "A B C"])

    rng = np.random.default_rng(99)
    deb_dir = v4_dir / "artifacts" / "models" / "comatch_deberta_v3_large_v4"
    deb_dir.mkdir(parents=True)
    rep_ids = np.asarray([str(c * 2 + 1) for c in range(n_canon)])
    np.savez(deb_dir / "oof_logits.npz", ids=rep_ids, logits=rng.normal(size=(n_canon, 5)).astype(np.float32))
    np.savez(deb_dir / "test_logits_mean.npz", ids=np.asarray([str(i + 1) for i in range(n_test)]), logits=rng.normal(size=(n_test, 5)).astype(np.float32))
    np.savez(
        v4_dir / "gemma4_e4b_v4_logits.npz",
        oof_logits=rng.normal(size=(n_canon, 5)).astype(np.float32),
        test_logits=rng.normal(size=(n_test, 5)).astype(np.float32),
    )

    out_csv = tmp_path / "ens_sub.csv"
    out_json = tmp_path / "ens_report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ensemble_oof.py",
            "--v4-dir",
            str(v4_dir),
            "--train-csv",
            str(train_csv),
            "--test-csv",
            str(test_csv),
            "--sample-sub",
            str(sub_csv),
            "--preset",
            "2family",
            "--output-csv",
            str(out_csv),
            "--report-json",
            str(out_json),
        ],
    )
    ensemble_main()
    assert out_csv.is_file()
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == n_test + 1
    assert lines[0] == "ID,Prediction"
    assert json.loads(out_json.read_text(encoding="utf-8"))["nested_overall"]["num_samples"] == float(n_canon)
