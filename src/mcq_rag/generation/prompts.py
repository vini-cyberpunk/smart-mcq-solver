"""Structured grounded prompts and closed-book / repair prompts for MCQ solving."""

from __future__ import annotations

from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion

SYSTEM_PROMPT = (
    "You are an expert scientific and factual multiple-choice question answering assistant. "
    "Evaluate every option carefully against the retrieved evidence, rank the three most likely "
    "options in descending order of confidence, and respond ONLY with valid JSON."
)


def _format_options_block(question: MCQQuestion) -> str:
    return "\n".join(f"{opt}. {question.options[opt]}" for opt in OPTION_LETTERS)


def build_grounded_mcq_prompt(
    question: MCQQuestion,
    context: str,
    allow_abstention: bool = True,
) -> list[dict[str, str]]:
    """Construct chat messages requiring grounded citations and strict JSON output."""
    prompt_text = question.clean_prompt or question.prompt
    abstention_rule = (
        "- Set `evidence_sufficient` to false if the provided chunks lack enough evidence to "
        "justify an answer, while still providing your best-supported candidate ranking if possible.\n"
        if allow_abstention
        else "- Always populate `ranked_options` with 3 distinct candidate letters from A-E using the "
        "evidence (and careful factual reasoning if chunks are only partial); set "
        "`evidence_sufficient` to false whenever chunk support alone is incomplete.\n"
    )
    user_content = (
        f"Retrieved Evidence:\n{context}\n\n"
        f"Question:\n{prompt_text}\n\n"
        f"Options:\n{_format_options_block(question)}\n\n"
        "Instructions:\n"
        "- Carefully compare EVERY option (A-E) against the retrieved evidence chunks ([C1], [C2], ...), "
        "checking exact physical/biological mechanisms, numbers/units, causal direction, and polarity "
        "words (e.g., always/usually, higher/lower, varies/constant, both/only, not).\n"
        "- Cite only chunk tags actually present above (e.g. \"C1\", \"C2\").\n"
        f"{abstention_rule}"
        "- Write `rationale` FIRST inside the JSON to verify which specific option matches the evidence "
        "and why the closest distractors fail, then rank your top-3 letters in `ranked_options`.\n"
        "- Return ONLY a single JSON object with keys in this order:\n"
        '  {"rationale": "step-by-step verification against [C1..Ck] and distractor elimination", '
        '"evidence_sufficient": true, "cited_chunk_ids": ["C1"], "ranked_options": ["X", "Y", "Z"]}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_closed_book_mcq_prompt(question: MCQQuestion) -> list[dict[str, str]]:
    """Construct context-free prompt for closed-book vs RAG ablation."""
    prompt_text = question.clean_prompt or question.prompt
    user_content = (
        f"Question:\n{prompt_text}\n\n"
        f"Options:\n{_format_options_block(question)}\n\n"
        "Return ONLY a single JSON object with keys:\n"
        '  {"ranked_options": ["X", "Y", "Z"], "evidence_sufficient": true, '
        '"cited_chunk_ids": [], "rationale": "brief explanation"}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_repair_prompt(
    question: MCQQuestion,
    context: str,
    invalid_output: str,
    error_reason: str,
) -> list[dict[str, str]]:
    """Construct a strict schema repair prompt when initial LLM output fails validation."""
    prompt_text = question.clean_prompt or question.prompt
    user_content = (
        f"Your previous response could not be parsed ({error_reason}).\n"
        f"Previous response: {invalid_output[:300]!r}\n\n"
        f"Retrieved Evidence:\n{context}\n\n"
        f"Question:\n{prompt_text}\n\n"
        f"Options:\n{_format_options_block(question)}\n\n"
        "Return ONLY valid JSON matching:\n"
        '{"ranked_options": ["A", "B", "C"], "evidence_sufficient": true, '
        '"cited_chunk_ids": ["C1"], "rationale": "concise reason"}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_pairwise_verify_prompt(
    question: MCQQuestion,
    context: str,
    opt_a: str,
    opt_b: str,
    *,
    challenge_first: bool = True,
) -> list[dict[str, str]]:
    """Construct a falsification-first head-to-head comparison of top-2 candidates."""
    prompt_text = question.clean_prompt or question.prompt
    first, second = (opt_b, opt_a) if challenge_first else (opt_a, opt_b)
    text_first = question.options[first]  # type: ignore[index]
    text_second = question.options[second]  # type: ignore[index]
    user_content = (
        f"Retrieved Evidence:\n{context}\n\n"
        f"Question:\n{prompt_text}\n\n"
        "Compare ONLY these two candidate options word-for-word against the retrieved evidence:\n"
        f"{first}. {text_first}\n"
        f"{second}. {text_second}\n\n"
        "Verification protocol:\n"
        "1. Check EVERY clause in both candidates against the retrieved passages for subtle contradictions "
        "(opposite polarity, swapped entities/mechanisms, fabricated qualifiers, wrong numbers/units).\n"
        "2. A single directly contradicted clause disqualifies an option even if the rest sounds plausible.\n"
        f'3. Pick strictly one winner: either "{first}" or "{second}". Set `confidence` to "high" ONLY when '
        "evidence clearly favors one option and/or directly contradicts the other.\n"
        "- Return ONLY a single JSON object:\n"
        f'  {{"reason": "clause-level check citing [C1..Ck]", "confidence": "high", "winner": "{first} or {second}"}}'
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
