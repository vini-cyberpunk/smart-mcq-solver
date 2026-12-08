"""Strict structured output parser and citation validator (no silent answer fabrication)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal

from mcq_rag.schemas import OPTION_LETTERS, OptionLetter

_VALID_SET: frozenset[str] = frozenset(OPTION_LETTERS)


@dataclass
class ParsedMCQOutput:
    """Validated parse result distinguishing JSON, strict fallback, and invalid responses."""

    ranked_options: list[OptionLetter] = field(default_factory=list)
    evidence_sufficient: bool = True
    cited_chunk_ids: list[str] = field(default_factory=list)
    rationale: str = ""
    is_valid: bool = False
    parse_method: Literal["json", "strict_fallback", "invalid"] = "invalid"
    error: str | None = None


def _dedupe_options(items: list[object]) -> list[OptionLetter]:
    ranked: list[OptionLetter] = []
    for item in items:
        token = str(item).strip().upper().rstrip(".")
        if token in _VALID_SET and token not in ranked:
            ranked.append(token)  # type: ignore[arg-type]
    return ranked[:3]


def _extract_json_block(text: str) -> str | None:
    stripped = text.strip()
    fence_matches = re.findall(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        stripped,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_matches:
        return str(fence_matches[-1])

    decoder = json.JSONDecoder()
    best_candidate: str | None = None
    idx = 0
    while idx < len(stripped):
        brace_pos = stripped.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(stripped, brace_pos)
            if isinstance(obj, dict):
                snippet = stripped[brace_pos:end_idx]
                best_candidate = snippet
                if "ranked_options" in obj:
                    return snippet
            idx = end_idx
        except json.JSONDecodeError:
            idx = brace_pos + 1
    return best_candidate


def parse_mcq_output(raw_text: str) -> ParsedMCQOutput:
    """Parse and strictly validate MCQ prediction output without inventing missing answers.

    Unlike legacy `re.findall(r'[ABCDE]', ...)`, this parser never mines letters from
    arbitrary English prose words and never silently fabricates `"A B C"` on failures.
    """
    if not raw_text or not raw_text.strip():
        return ParsedMCQOutput(is_valid=False, parse_method="invalid", error="empty_output")

    json_candidate = _extract_json_block(raw_text)
    if json_candidate is not None:
        try:
            payload = json.loads(json_candidate)
            if isinstance(payload, dict):
                raw_ranked = payload.get("ranked_options")
                if isinstance(raw_ranked, list):
                    ranked = _dedupe_options(raw_ranked)
                    if ranked:
                        cites = [
                            str(c).strip()
                            for c in (payload.get("cited_chunk_ids") or [])
                            if str(c).strip()
                        ]
                        ev_suff = bool(payload.get("evidence_sufficient", True))
                        rationale = str(payload.get("rationale") or "").strip()
                        return ParsedMCQOutput(
                            ranked_options=ranked,
                            evidence_sufficient=ev_suff,
                            cited_chunk_ids=cites,
                            rationale=rationale,
                            is_valid=True,
                            parse_method="json",
                        )
                    return ParsedMCQOutput(
                        is_valid=False,
                        parse_method="invalid",
                        error="json_missing_valid_ranked_options",
                    )
        except json.JSONDecodeError:
            pass

    # Strict fallback: only accept standalone option-list lines or explicit `Answer:` patterns,
    # never random letters inside prose words like "Based" or "Answer".
    cleaned = raw_text.strip().upper()
    strict_line = re.fullmatch(
        r"(?:ANSWER\s*:\s*)?([A-E])(?:[\s,]+([A-E]))?(?:[\s,]+([A-E]))?",
        cleaned,
    )
    if strict_line:
        ranked = _dedupe_options([g for g in strict_line.groups() if g is not None])
        if ranked:
            return ParsedMCQOutput(
                ranked_options=ranked,
                evidence_sufficient=True,
                is_valid=True,
                parse_method="strict_fallback",
            )

    explicit_answer = re.search(
        r"(?:^|\n)\s*(?:FINAL\s+)?ANSWER\s*:\s*([A-E](?:[\s,]+[A-E]){0,2})\s*(?:$|\n)",
        cleaned,
    )
    if explicit_answer:
        parts = re.findall(r"\b([A-E])\b", explicit_answer.group(1))
        ranked = _dedupe_options(list(parts))
        if ranked:
            return ParsedMCQOutput(
                ranked_options=ranked,
                evidence_sufficient=True,
                is_valid=True,
                parse_method="strict_fallback",
            )

    return ParsedMCQOutput(
        is_valid=False,
        parse_method="invalid",
        error="unparseable_structured_output",
    )


def format_top3(
    ranked_options: list[OptionLetter],
    backfill_for_submission: bool = False,
) -> str:
    """Format ranked options as space-separated string; optional backfill ONLY for submissions."""
    ordered: list[OptionLetter] = []
    for opt in ranked_options:
        if opt in _VALID_SET and opt not in ordered:
            ordered.append(opt)
    if backfill_for_submission:
        for opt in OPTION_LETTERS:
            if len(ordered) == 3:
                break
            if opt not in ordered:
                ordered.append(opt)
    return " ".join(ordered[:3])


def validate_citations(
    cited_chunk_ids: list[str],
    available_citations: set[str],
) -> tuple[list[str], float]:
    """Check which cited chunk tags/IDs exist in the context supplied to the LLM."""
    if not cited_chunk_ids:
        return [], 0.0
    normalized_avail = {c.upper(): c for c in available_citations}
    valid: list[str] = []
    for cite in cited_chunk_ids:
        norm = cite.strip().strip("[]").upper()
        if norm in normalized_avail and norm not in valid:
            valid.append(normalized_avail[norm])
    rate = len(valid) / len(cited_chunk_ids)
    return valid, rate


def parse_pairwise_verify_output(
    raw_text: str,
    opt_a: OptionLetter,
    opt_b: OptionLetter,
) -> tuple[OptionLetter | None, str]:
    """Parse head-to-head Top-2 verifier JSON response safely.

    Returns (winner, confidence). Only returns `opt_a` or `opt_b`; never invents choices.
    """
    if not raw_text or not raw_text.strip():
        return None, "low"
    json_candidate = _extract_json_block(raw_text)
    if json_candidate is None:
        return None, "low"
    try:
        payload = json.loads(json_candidate)
    except json.JSONDecodeError:
        return None, "low"
    if not isinstance(payload, dict):
        return None, "low"
    winner = str(payload.get("winner") or "").strip().upper().rstrip(".")
    confidence = str(payload.get("confidence") or "medium").strip().lower()
    if winner == opt_a:
        return opt_a, confidence
    if winner == opt_b:
        return opt_b, confidence
    return None, "low"
