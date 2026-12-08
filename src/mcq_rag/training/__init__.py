"""Deep learning + RAG modules for fine-tuned multiple-choice entailment and ranking."""

from mcq_rag.training.dl_rag import (
    DeBERTaRAGMultipleChoiceNet,
    DeBERTaRAGScorer,
    RAGContextCache,
    salient_evidence_window,
    train_deberta_rag,
)

__all__ = [
    "DeBERTaRAGMultipleChoiceNet",
    "DeBERTaRAGScorer",
    "RAGContextCache",
    "salient_evidence_window",
    "train_deberta_rag",
]
