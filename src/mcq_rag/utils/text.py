"""Text normalization, prompt wrapper stripping, and canonical MCQ clustering helpers."""

from __future__ import annotations

import re
from collections import Counter

from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion

PROMPT_PREFIX_PATTERNS: tuple[str, ...] = (
    r"^choose the correct answer:\s*",
    r"^determine the correct option:\s*",
    r"^identify the correct statement:\s*",
    r"^pick the best possible answer:\s*",
    r"^select the most accurate option:\s*",
    r"^which of the following is correct\?\s*",
)

PROMPT_SUFFIX_PATTERNS: tuple[str, ...] = (
    r"\s*among the listed options\.?$",
    r"\s*based on the given context\.?$",
    r"\s*carefully\.?$",
    r"\s*from the following choices\.?$",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "between",
        "by",
        "can",
        "could",
        "do",
        "does",
        "following",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "this",
        "to",
        "used",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
    }
)


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace without destroying case or punctuation."""
    return " ".join(text.strip().split())


def clean_wiki_text(text: str, lowercase: bool = False) -> str:
    """Clean Wikipedia article text while preserving proper-noun casing by default."""
    cleaned = text.replace("\xa0", " ").replace("\u200b", " ")
    cleaned = re.sub(r"\[\d+\]", " ", cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned.lower() if lowercase else cleaned


def strip_prompt_wrappers(text: str, lowercase: bool = False) -> str:
    """Recursively strip synthetic MCQ wrapper prefixes/suffixes while preserving question meaning."""
    cleaned = normalize_whitespace(text)
    changed = True
    while changed:
        changed = False
        for pattern in PROMPT_PREFIX_PATTERNS:
            updated = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
            if updated != cleaned:
                cleaned = updated
                changed = True
        for pattern in PROMPT_SUFFIX_PATTERNS:
            updated = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
            if updated != cleaned:
                cleaned = updated
                changed = True
    cleaned = normalize_whitespace(cleaned)
    return cleaned.lower() if lowercase else cleaned


def tokenize_lexical(text: str) -> list[str]:
    """Tokenize text for BM25 and Jaccard matching, keeping alphanumeric acronyms & ratios."""
    return re.findall(r"[a-z0-9]+(?:[-/:][a-z0-9]+)*", text.lower())


def canonical_signature_tokens(question: MCQQuestion) -> set[str]:
    """Compute canonical token set across stripped prompt and all five options."""
    stripped = strip_prompt_wrappers(question.prompt, lowercase=True)
    all_text = " ".join([stripped, *(question.options[opt].lower() for opt in OPTION_LETTERS)])
    return set(re.findall(r"[a-z0-9]+", all_text))


def build_search_query(question: MCQQuestion, mode: str = "option_contrast") -> str:
    """Build retrieval query from prompt alone or prompt + distinctive option keywords.

    Option-contrast mode extracts informative tokens that appear in 1-2 options rather than
    repeated boilerplate across all five choices, boosting entity recall without drowning out
    the core question intent.
    """
    base_query = strip_prompt_wrappers(question.prompt, lowercase=False)
    if mode == "prompt_only":
        return base_query

    option_token_sets = [
        set(t for t in tokenize_lexical(question.options[opt]) if t not in _STOPWORDS and len(t) > 1)
        for opt in OPTION_LETTERS
    ]
    doc_freq: Counter[str] = Counter()
    for token_set in option_token_sets:
        for tok in token_set:
            doc_freq[tok] += 1

    option_contrast_lists: list[list[str]] = []
    prompt_tokens = set(tokenize_lexical(base_query))
    for opt in OPTION_LETTERS:
        opts_tokens: list[str] = []
        seen_opt: set[str] = set()
        for tok in tokenize_lexical(question.options[opt]):
            if (
                tok not in _STOPWORDS
                and len(tok) > 1
                and tok not in prompt_tokens
                and doc_freq[tok] <= 2
                and tok not in seen_opt
            ):
                seen_opt.add(tok)
                opts_tokens.append(tok)
        # Prioritize tokens unique to a single option (doc_freq == 1) before shared ones
        opts_tokens.sort(key=lambda t: doc_freq[t])
        option_contrast_lists.append(opts_tokens)

    # Interleave across all five options A..E so options D and E are never starved
    contrast_terms: list[str] = []
    seen: set[str] = set()
    max_per_opt = max((len(lst) for lst in option_contrast_lists), default=0)
    for round_idx in range(max_per_opt):
        for lst in option_contrast_lists:
            if round_idx < len(lst):
                tok = lst[round_idx]
                if tok not in seen:
                    seen.add(tok)
                    contrast_terms.append(tok)
                    if len(contrast_terms) >= 15:
                        break
        if len(contrast_terms) >= 15:
            break

    if not contrast_terms:
        return base_query
    return f"{base_query} {' '.join(contrast_terms)}"


_QUESTION_SCAFFOLDING: frozenset[str] = _STOPWORDS | frozenset(
    {
        "according",
        "accurately",
        "adoption",
        "appearing",
        "based",
        "behind",
        "cause",
        "concept",
        "defined",
        "describe",
        "describes",
        "difference",
        "effect",
        "estimated",
        "explain",
        "fate",
        "formed",
        "impact",
        "main",
        "meaning",
        "most",
        "nature",
        "observed",
        "popular",
        "problem",
        "proposed",
        "purpose",
        "reason",
        "relationship",
        "role",
        "significance",
        "slightly",
        "solution",
        "statement",
        "term",
        "true",
        "view",
        "viewed",
    }
)


def extract_wiki_search_queries(
    prompt: str,
    max_terms: int = 6,
    extra_terms: list[str] | None = None,
) -> list[str]:
    """Generate focused entity/keyword search queries ahead of full-sentence fallback."""
    stripped = strip_prompt_wrappers(prompt, lowercase=False)
    # Extract alphanumeric/hyphenated content tokens, stripping question framing words
    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9.-]*", stripped)
    core_tokens = [
        tok.rstrip(".,;:?")
        for tok in raw_tokens
        if tok.lower().rstrip(".,;:?") not in _QUESTION_SCAFFOLDING and len(tok.rstrip(".,;:?")) > 1
    ]

    queries: list[str] = []
    if core_tokens:
        queries.append(" ".join(core_tokens[:max_terms]))
    if len(core_tokens) > 3:
        queries.append(" ".join(core_tokens[:3]))
    if extra_terms and core_tokens:
        merged: list[str] = []
        seen_l: set[str] = set()
        for t in [*core_tokens[:3], *extra_terms[:3]]:
            tl = t.lower()
            if tl not in seen_l:
                seen_l.add(tl)
                merged.append(t)
        extra_q = " ".join(merged)
        if extra_q and extra_q not in queries:
            queries.append(extra_q)
    # Keep stripped natural question as final fallback if needed
    if stripped and stripped not in queries:
        queries.append(stripped)
    return queries
