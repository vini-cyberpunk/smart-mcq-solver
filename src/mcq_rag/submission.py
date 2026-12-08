"""Strict Kaggle submission schema and ID validation."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from mcq_rag.schemas import OPTION_LETTERS

SUBMISSION_COLUMNS = ("ID", "Prediction")


def load_expected_submission_ids(path: Path) -> list[str]:
    """Read unique, ordered IDs from a sample-submission CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Sample submission not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SUBMISSION_COLUMNS:
            raise ValueError(
                f"Sample submission must have columns {SUBMISSION_COLUMNS}, "
                f"got {tuple(reader.fieldnames or ())}."
            )
        ids = [str(row["ID"]).strip() for row in reader]
    if not ids or any(not item for item in ids):
        raise ValueError("Sample submission must contain non-empty IDs.")
    if len(set(ids)) != len(ids):
        raise ValueError("Sample submission contains duplicate IDs.")
    return ids


def validate_submission_rows(
    rows: Sequence[Mapping[str, str]],
    expected_ids: Sequence[str],
) -> None:
    """Raise ValueError unless all rows exactly match expected IDs and Kaggle format."""
    actual_ids = [str(row.get("ID", "")).strip() for row in rows]
    if actual_ids != list(expected_ids):
        mismatch = next(
            (
                idx
                for idx, (actual, expected) in enumerate(
                    zip(actual_ids, expected_ids, strict=False)
                )
                if actual != expected
            ),
            min(len(actual_ids), len(expected_ids)),
        )
        raise ValueError(
            "Submission IDs do not exactly match the sample submission "
            f"(rows={len(actual_ids)}, expected={len(expected_ids)}, first_mismatch_index={mismatch})."
        )

    allowed = set(OPTION_LETTERS)
    for row_index, row in enumerate(rows, start=1):
        prediction = str(row.get("Prediction", "")).strip().split()
        if (
            len(prediction) != 3
            or len(set(prediction)) != 3
            or any(len(token) != 1 or token not in allowed for token in prediction)
        ):
            raise ValueError(
                f"Invalid Prediction at row {row_index}: expected three distinct letters A-E."
            )
