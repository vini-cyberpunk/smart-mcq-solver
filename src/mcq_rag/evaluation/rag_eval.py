"""Reference-free RAG groundedness, faithfulness, context relevance, and answer relevance metrics.

Assumptions & Limitations (documented explicitly vs LLM-as-judge frameworks such as RAGAS):
- Traditional RAGAS relies on external LLM judges, introducing judge-model bias, API cost,
  and non-determinism, and fails completely offline.
- These deterministic lexical/evidence evaluators measure surface grounding and citation
  consistency cheaply and reproducibly on CPU, but cannot detect subtle semantic negation
  or paraphrased entailment without an NLI/LLM judge. They complement—rather than replace—
  verified human qrels and answer accuracy.
"""

from __future__ import annotations

import numpy as np

from mcq_rag.schemas import MCQPrediction, MCQQuestion
from mcq_rag.utils.text import tokenize_lexical

_CONTENT_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "which",
        "what",
        "when",
        "where",
        "about",
        "into",
        "are",
        "was",
        "were",
        "have",
        "has",
        "can",
        "not",
        "only",
        "option",
        "correct",
        "answer",
        "statement",
        "retrieved",
        "context",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_lexical(text) if len(t) > 2 and t not in _CONTENT_STOPWORDS}


def evaluate_rag_groundedness(
    questions: list[MCQQuestion],
    predictions: list[MCQPrediction],
) -> dict[str, float]:
    """Compute deterministic faithfulness, context relevance, answer relevance, and citation integrity."""
    if len(questions) != len(predictions):
        raise ValueError("Questions and predictions length mismatch.")
    if not questions:
        raise ValueError("Cannot evaluate empty prediction set.")

    faithfulness_scores: list[float] = []
    context_rel_scores: list[float] = []
    answer_rel_scores: list[float] = []
    citation_grounding_scores: list[float] = []

    for q, pred in zip(questions, predictions, strict=True):
        context_text = " ".join(rc.chunk.text for rc in pred.retrieved_chunks)
        ctx_tokens = _content_tokens(context_text)
        q_tokens = _content_tokens(q.clean_prompt or q.prompt)

        # 1. Context relevance: fraction of salient question terms covered by assembled context
        ctx_rel = (len(q_tokens & ctx_tokens) / len(q_tokens)) if q_tokens else 0.0
        context_rel_scores.append(ctx_rel)

        # 2. Faithfulness: fraction of salient tokens in top-ranked option + rationale supported by context
        top_opt_text = q.options[pred.ranked_options[0]] if pred.ranked_options else ""
        claim_tokens = _content_tokens(f"{top_opt_text} {pred.rationale}")
        faith = (len(claim_tokens & ctx_tokens) / len(claim_tokens)) if claim_tokens else 0.0
        faithfulness_scores.append(faith)

        # 3. Answer relevance: overlap between question keywords and chosen top-1 option + rationale
        ans_rel = (len(q_tokens & claim_tokens) / len(q_tokens)) if q_tokens else 0.0
        answer_rel_scores.append(ans_rel)

        # 4. Citation groundedness: valid cited tags / total cited tags (0 if valid output cited nothing)
        if pred.cited_chunk_ids:
            citation_grounding_scores.append(pred.citation_validity)
        else:
            citation_grounding_scores.append(0.0)

    return {
        "faithfulness_lexical_support": round(float(np.mean(faithfulness_scores)), 4),
        "context_relevance_coverage": round(float(np.mean(context_rel_scores)), 4),
        "answer_relevance_overlap": round(float(np.mean(answer_rel_scores)), 4),
        "citation_groundedness": round(float(np.mean(citation_grounding_scores)), 4),
        "evidence_sufficiency_rate": round(
            float(np.mean([1.0 if p.evidence_sufficient else 0.0 for p in predictions])), 4
        ),
    }
