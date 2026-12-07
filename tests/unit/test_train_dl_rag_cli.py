"""Tests for the DL-RAG training entrypoint's safe command-line behavior."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from scripts.train_dl_rag import build_parser, main


def test_training_cli_accepts_requested_options() -> None:
    args = build_parser().parse_args(
        [
            "--config",
            "custom.yaml",
            "--model-dir",
            "model-output",
            "--context-cache",
            "contexts.jsonl",
            "--epochs",
            "4",
            "--seed",
            "17",
            "--eval-only",
        ]
    )
    assert args.config == Path("custom.yaml")
    assert args.model_dir == Path("model-output")
    assert args.context_cache == Path("contexts.jsonl")
    assert args.epochs == 4
    assert args.seed == 17
    assert args.eval_only


def test_eval_only_missing_checkpoint_fails_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "model"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_dl_rag.py", "--model-dir", str(model_dir), "--eval-only"],
    )
    with pytest.raises(FileNotFoundError, match="--eval-only requires"):
        main()
    assert not model_dir.exists()
