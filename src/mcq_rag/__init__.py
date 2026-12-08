"""Evaluation-Driven Retrieval-Augmented Generation for Multiple-Choice QA."""

from mcq_rag.schemas import (
    Chunk,
    Document,
    MCQPrediction,
    MCQQuestion,
    OptionLetter,
    RetrievedChunk,
)

__version__ = "0.2.0"

__all__ = [
    "Chunk",
    "Document",
    "MCQPrediction",
    "MCQQuestion",
    "OptionLetter",
    "RetrievedChunk",
    "__version__",
]
