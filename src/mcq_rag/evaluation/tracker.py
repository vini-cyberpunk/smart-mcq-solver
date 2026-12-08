"""Reproducible experiment tracking and Markdown comparison report generator."""

from __future__ import annotations

import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def collect_hardware_info() -> dict[str, Any]:
    """Collect host CPU, OS, and Python metadata without reading secrets."""
    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "cuda_available": cuda_available,
    }


class ExperimentRecord(BaseModel):
    """Single reproducible experiment artifact with full configuration and metrics."""

    experiment_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    dataset_version: str
    split_name: str
    num_questions: int
    embedding_model: str
    chunking_strategy: str
    retrieval_method: str
    reranker_model: str
    generation_model: str
    workflow_mode: str
    metrics: dict[str, float]
    execution_time_s: float
    hardware_info: dict[str, Any] = Field(default_factory=collect_hardware_info)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class ExperimentTracker:
    """Persists ExperimentRecords to artifacts/experiments and builds comparison reports."""

    def __init__(self, output_dir: Path = Path("artifacts/experiments")) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "experiments.jsonl"

    def log(self, record: ExperimentRecord) -> Path:
        """Append record to JSONL ledger and write individual JSON snapshot."""
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        individual = self.output_dir / f"{record.experiment_id}.json"
        individual.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return individual

    def load_all(self) -> list[ExperimentRecord]:
        if not self.log_path.exists():
            return []
        records: list[ExperimentRecord] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(ExperimentRecord.model_validate_json(line))
        return records

    def write_markdown_report(self, filename: str = "comparison_report.md") -> Path:
        """Render the latest record per experiment_id into a Markdown comparison table."""
        latest_by_id: dict[str, ExperimentRecord] = {}
        for rec in self.load_all():
            latest_by_id.pop(rec.experiment_id, None)
            latest_by_id[rec.experiment_id] = rec
        records = list(latest_by_id.values())
        out_path = self.output_dir / filename
        lines = [
            "# Experiment Comparison Report",
            "",
            f"Generated: {datetime.now(UTC).isoformat()}",
            "",
            "| Experiment ID | Split | Retrieval | Reranker | Generator | MAP@3 | Top-1 | Top-3 | Invalid % | Mean ms | Time (s) |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rec in records:
            m = rec.metrics
            lines.append(
                f"| `{rec.experiment_id}` | `{rec.split_name}` | `{rec.retrieval_method}` | "
                f"`{rec.reranker_model}` | `{rec.generation_model}` | "
                f"{m.get('map3', 0.0):.4f} | {m.get('top1_accuracy', 0.0):.4f} | "
                f"{m.get('top3_accuracy', 0.0):.4f} | {m.get('invalid_output_rate', 0.0) * 100:.1f}% | "
                f"{m.get('mean_latency_ms', 0.0):.1f} | {rec.execution_time_s:.2f} |"
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path
