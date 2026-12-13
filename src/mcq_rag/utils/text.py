"""Text normalization, prompt wrapper stripping, and canonical MCQ clustering helpers."""

from __future__ import annotations

import re
import unicodedata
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


_LEXICAL_HYPHEN_MAP: dict[int, str] = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2043": "-",
    }
)
_LEXICAL_TOKEN_RE: re.Pattern[str] = re.compile(
    r"[^\W_]+(?:[-/:][^\W_]+)*|[√≈→−±×÷≤≥≠∞∂∇∑∫°☉ℏ]"
)


def tokenize_lexical(text: str) -> list[str]:
    """Tokenize text for BM25 and Jaccard matching, keeping Greek/math symbols and hyphens."""
    normalized = unicodedata.normalize("NFC", text).translate(_LEXICAL_HYPHEN_MAP).lower()
    return _LEXICAL_TOKEN_RE.findall(normalized)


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
        "accurate",
        "accurately",
        "adoption",
        "also",
        "appearing",
        "based",
        "behind",
        "cannot",
        "cause",
        "concept",
        "defined",
        "definition",
        "describe",
        "describes",
        "did",
        "difference",
        "distinction",
        "estimated",
        "example",
        "examples",
        "explain",
        "explanation",
        "fate",
        "formed",
        "impact",
        "known",
        "main",
        "many",
        "meaning",
        "most",
        "nature",
        "observed",
        "one",
        "other",
        "popular",
        "possible",
        "problem",
        "proposed",
        "purpose",
        "reason",
        "regards",
        "relationship",
        "role",
        "several",
        "significance",
        "slightly",
        "some",
        "specific",
        "statement",
        "statements",
        "term",
        "terms",
        "there",
        "true",
        "two",
        "using",
        "view",
        "viewed",
        "without",
    }
)


def extract_wiki_search_queries(
    prompt: str,
    max_terms: int = 24,
    extra_terms: list[str] | None = None,
) -> list[str]:
    """Generate focused entity/keyword search queries ahead of full-sentence fallback.

    Preserves full scientific phrases (including tail entities, quoted terms, and
    capitalized multi-word entity spans) alongside option-contrast queries.
    """
    stripped = strip_prompt_wrappers(prompt, lowercase=False)
    normalized = unicodedata.normalize("NFC", stripped).translate(_LEXICAL_HYPHEN_MAP)

    quoted_phrases: list[str] = []
    for match in re.findall(r'"([^"]{2,80})"', normalized):
        phrase = normalize_whitespace(match)
        if phrase:
            quoted_phrases.append(phrase)

    raw_tokens = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", normalized)
    core_tokens: list[str] = []
    for raw in raw_tokens:
        tok = raw.rstrip(".,;:?")
        tl = tok.lower()
        if (
            len(tok) > 1
            and tl not in _QUESTION_SCAFFOLDING
            and (not core_tokens or core_tokens[-1].lower() != tl)
        ):
            core_tokens.append(tok)

    entity_spans: list[str] = []
    for span_match in re.finditer(
        r"\b(?:[A-Z][^\W_.'-]+(?:-[^\W_.'-]+)*|[A-Z]{2,})(?:\s+(?:[A-Z][^\W_.'-]+(?:-[^\W_.'-]+)*|[A-Z]{2,}))+\b",
        normalized,
    ):
        words = [
            w for w in normalize_whitespace(span_match.group(0)).split() if w.lower() not in _QUESTION_SCAFFOLDING
        ]
        if len(words) >= 2:
            entity_spans.append(" ".join(words))

    queries: list[str] = []
    seen_queries_l: set[str] = set()

    def _add_query(q_str: str) -> None:
        cleaned_q = normalize_whitespace(q_str)
        if cleaned_q and cleaned_q.lower() not in seen_queries_l:
            seen_queries_l.add(cleaned_q.lower())
            queries.append(cleaned_q)

    if core_tokens:
        if len(core_tokens) <= max_terms:
            _add_query(" ".join(core_tokens))
        else:
            _add_query(" ".join(core_tokens[:max_terms]))
            _add_query(" ".join(core_tokens[-max_terms:]))

    for phrase in quoted_phrases:
        _add_query(f'"{phrase}"')
        if len(phrase.split()) >= 2:
            _add_query(phrase)

    for span in entity_spans[:2]:
        _add_query(span)

    if len(core_tokens) > 4:
        _add_query(" ".join(core_tokens[-4:]))
    if len(core_tokens) > 3:
        _add_query(" ".join(core_tokens[:4]))

    if extra_terms and core_tokens:
        clean_extra = [
            t
            for t in extra_terms
            if len(t) > 1 and not t.isdigit() and t.lower() not in _QUESTION_SCAFFOLDING
        ]
        if clean_extra:
            anchor = (
                core_tokens
                if len(core_tokens) <= 6
                else [*core_tokens[:3], *core_tokens[-3:]]
            )
            merged: list[str] = []
            seen_l: set[str] = set()
            for t in [*anchor, *clean_extra[:3]]:
                tl = t.lower()
                if tl not in seen_l:
                    seen_l.add(tl)
                    merged.append(t)
            _add_query(" ".join(merged))

    # Keep stripped natural question as final fallback if needed
    if stripped:
        _add_query(stripped)
    return queries
