"""Self-contained live Wikipedia hybrid RAG retriever for Free-CPU HF Spaces deployment."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from rank_bm25 import BM25Okapi

OPTION_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E")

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


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace while preserving case and scientific punctuation."""
    return " ".join(text.strip().split())


def strip_prompt_wrappers(text: str, lowercase: bool = False) -> str:
    """Recursively strip synthetic wrapper prefixes/suffixes."""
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


def clean_wiki_text(text: str) -> str:
    """Clean plain-text Wikipedia extracts while preserving casing."""
    cleaned = text.replace("\xa0", " ").replace("\u200b", " ")
    cleaned = re.sub(r"\[\d+\]", " ", cleaned)
    return normalize_whitespace(cleaned)


def tokenize_lexical(text: str) -> list[str]:
    """Tokenize text preserving normalized hyphens and Greek/math symbols."""
    normalized = unicodedata.normalize("NFC", text).translate(_LEXICAL_HYPHEN_MAP).lower()
    return _LEXICAL_TOKEN_RE.findall(normalized)


def build_option_contrast_terms(
    prompt: str,
    options: Mapping[str, str],
    *,
    max_terms: int = 12,
) -> list[str]:
    """Extract distinctive option keywords appearing in at most 2 of 5 choices."""
    clean_p = strip_prompt_wrappers(prompt, lowercase=False)
    prompt_tokens = set(tokenize_lexical(clean_p))
    option_token_sets = [
        {t for t in tokenize_lexical(str(options[opt])) if t not in _STOPWORDS and len(t) > 1}
        for opt in OPTION_LETTERS
    ]
    df: Counter[str] = Counter()
    for tset in option_token_sets:
        for tok in tset:
            df[tok] += 1

    per_opt: list[list[str]] = []
    for opt in OPTION_LETTERS:
        kept: list[str] = []
        seen_opt: set[str] = set()
        for tok in tokenize_lexical(str(options[opt])):
            if (
                tok not in _STOPWORDS
                and len(tok) > 1
                and tok not in prompt_tokens
                and df[tok] <= 2
                and tok not in seen_opt
            ):
                seen_opt.add(tok)
                kept.append(tok)
        kept.sort(key=lambda t: df[t])
        per_opt.append(kept)

    out: list[str] = []
    seen_all: set[str] = set()
    max_len = max((len(lst) for lst in per_opt), default=0)
    for round_idx in range(max_len):
        for lst in per_opt:
            if round_idx < len(lst):
                tok = lst[round_idx]
                if tok not in seen_all:
                    seen_all.add(tok)
                    out.append(tok)
                    if len(out) >= max_terms:
                        return out
    return out


def extract_wiki_search_queries(
    prompt: str,
    options: Mapping[str, str],
    *,
    max_terms: int = 24,
) -> list[str]:
    """Generate non-truncating scientific entity search queries for MediaWiki."""
    stripped = strip_prompt_wrappers(prompt, lowercase=False)
    normalized = unicodedata.normalize("NFC", stripped).translate(_LEXICAL_HYPHEN_MAP)
    quoted = [normalize_whitespace(m) for m in re.findall(r'"([^"]{2,80})"', normalized) if m.strip()]

    core_tokens: list[str] = []
    for raw in re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", normalized):
        tok = raw.rstrip(".,;:?")
        tl = tok.lower()
        if (
            len(tok) > 1
            and tl not in _QUESTION_SCAFFOLDING
            and (not core_tokens or core_tokens[-1].lower() != tl)
        ):
            core_tokens.append(tok)

    entity_spans: list[str] = []
    for m in re.finditer(
        r"\b(?:[A-Z][^\W_.'-]+(?:-[^\W_.'-]+)*|[A-Z]{2,})(?:\s+(?:[A-Z][^\W_.'-]+(?:-[^\W_.'-]+)*|[A-Z]{2,}))+\b",
        normalized,
    ):
        words = [
            w for w in normalize_whitespace(m.group(0)).split() if w.lower() not in _QUESTION_SCAFFOLDING
        ]
        if len(words) >= 2:
            entity_spans.append(" ".join(words))

    queries: list[str] = []
    seen_q: set[str] = set()

    def _add(q_str: str) -> None:
        cq = normalize_whitespace(q_str)
        if cq and cq.lower() not in seen_q:
            seen_q.add(cq.lower())
            queries.append(cq)

    if core_tokens:
        if len(core_tokens) <= max_terms:
            _add(" ".join(core_tokens))
        else:
            _add(" ".join(core_tokens[:max_terms]))
            _add(" ".join(core_tokens[-max_terms:]))

    for phrase in quoted:
        _add(f'"{phrase}"')
        if len(phrase.split()) >= 2:
            _add(phrase)

    for span in entity_spans[:2]:
        _add(span)

    if len(core_tokens) > 4:
        _add(" ".join(core_tokens[-4:]))

    extra = [
        t for t in build_option_contrast_terms(prompt, options, max_terms=6)
        if not t.isdigit() and t.lower() not in _QUESTION_SCAFFOLDING
    ]
    if extra and core_tokens:
        anchor = core_tokens if len(core_tokens) <= 6 else [*core_tokens[:3], *core_tokens[-3:]]
        merged: list[str] = []
        seen_t: set[str] = set()
        for t in [*anchor, *extra[:3]]:
            if t.lower() not in seen_t:
                seen_t.add(t.lower())
                merged.append(t)
        _add(" ".join(merged))

    if stripped:
        _add(stripped)
    return queries


def compute_option_idf_weights(
    options: Mapping[str, str],
) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    """Compute intra-question unigram and bigram IDF weights across options A..E."""
    opt_tokens = [tokenize_lexical(str(options[opt])) for opt in OPTION_LETTERS]
    df_uni: Counter[str] = Counter()
    df_bi: Counter[tuple[str, str]] = Counter()
    for toks in opt_tokens:
        for t in set(toks):
            df_uni[t] += 1
        for bg in set(zip(toks, toks[1:], strict=False)):
            df_bi[bg] += 1
    n_opts = float(len(OPTION_LETTERS))
    uni_w = {t: math.log((n_opts + 1.0) / (cnt + 0.5)) for t, cnt in df_uni.items()}
    bi_w = {bg: math.log((n_opts + 1.0) / (cnt + 0.5)) for bg, cnt in df_bi.items()}
    return uni_w, bi_w


def chunk_article_words(
    doc_id: str,
    title: str,
    url: str,
    text: str,
    *,
    chunk_words: int = 200,
    overlap_words: int = 40,
) -> list[dict[str, Any]]:
    """Split Wikipedia extract into overlapping word-bounded chunks preserving provenance."""
    words = text.split()
    if not words:
        return []
    step = max(20, chunk_words - overlap_words)
    chunks: list[dict[str, Any]] = []
    idx = 0
    pos = 0
    while pos < len(words):
        end = min(len(words), pos + chunk_words)
        snippet = " ".join(words[pos:end]).strip()
        if snippet:
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_c{idx:04d}",
                    "doc_id": doc_id,
                    "title": title,
                    "url": url,
                    "text": snippet,
                }
            )
            idx += 1
        if end >= len(words):
            break
        pos += step
    return chunks


class WikipediaRetriever:
    """CPU-lightweight MediaWiki retriever ranked with BM25Okapi + lexical IDF salience."""

    API_URL = "https://en.wikipedia.org/w/api.php"

    def __init__(
        self,
        *,
        user_agent: str = "smart-mcq-solver/0.5 (https://huggingface.co/spaces/vini-cyberpunk/smart-mcq-solver)",
        timeout_seconds: float = 12.0,
        max_retries: int = 2,
        results_limit: int = 5,
        chunk_words: int = 200,
        overlap_words: int = 40,
        max_chunks_per_doc: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.results_limit = results_limit
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.max_chunks_per_doc = max_chunks_per_doc
        self._has_custom_transport = transport is not None
        self._client = httpx.Client(
            headers={"User-Agent": user_agent},
            timeout=timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def _get_json(self, params: Mapping[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.get(self.API_URL, params=dict(params))
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                return data
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = 0.05 if self._has_custom_transport else min(4.0, 0.5 * (2**attempt))
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def search_titles(self, query: str, limit: int = 5) -> list[str]:
        """Search English Wikipedia titles via MediaWiki Action API."""
        payload = self._get_json(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            }
        )
        hits = payload.get("query", {}).get("search", [])
        return [str(hit["title"]) for hit in hits if hit.get("title")]

    def fetch_articles(self, titles: Sequence[str]) -> list[dict[str, str]]:
        """Fetch clean full extracts and canonical URLs for resolved Wikipedia titles."""
        articles: list[dict[str, str]] = []
        seen_titles: set[str] = set()
        for title in titles:
            payload = self._get_json(
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "inprop": "url",
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                }
            )
            pages = payload.get("query", {}).get("pages", {})
            for pid, page in pages.items():
                if str(pid).startswith("-") or "missing" in page:
                    continue
                resolved_title = str(page.get("title") or title).strip()
                if resolved_title.lower() in seen_titles:
                    continue
                cleaned = clean_wiki_text(str(page.get("extract") or ""))
                if not cleaned:
                    continue
                seen_titles.add(resolved_title.lower())
                pageid = str(page.get("pageid") or pid)
                url = str(
                    page.get("fullurl")
                    or f"https://en.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}"
                )
                articles.append(
                    {
                        "doc_id": f"wiki_{pageid}",
                        "title": resolved_title,
                        "url": url,
                        "text": cleaned,
                    }
                )
        return articles

    def retrieve(
        self,
        prompt: str,
        options: Mapping[str, str],
        *,
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run multi-query Wikipedia fetch -> chunking -> BM25 + IDF salience ranking."""
        t0 = time.perf_counter()
        queries = extract_wiki_search_queries(prompt, options)
        titles: list[str] = []
        errors: list[str] = []

        for q_str in queries[:3]:
            try:
                hits = self.search_titles(q_str, limit=4)
                for title in hits:
                    if title not in titles:
                        titles.append(title)
                if len(titles) >= self.results_limit:
                    break
            except Exception as exc:
                errors.append(f"search({q_str[:40]}): {exc}")

        selected_titles = titles[: self.results_limit]
        articles: list[dict[str, str]] = []
        if selected_titles:
            try:
                articles = self.fetch_articles(selected_titles)
            except Exception as exc:
                errors.append(f"fetch: {exc}")

        all_chunks: list[dict[str, Any]] = []
        for art in articles:
            all_chunks.extend(
                chunk_article_words(
                    art["doc_id"],
                    art["title"],
                    art["url"],
                    art["text"],
                    chunk_words=self.chunk_words,
                    overlap_words=self.overlap_words,
                )
            )

        if not all_chunks:
            return [], {
                "queries": queries[:3],
                "titles": [],
                "num_articles": 0,
                "num_chunks_pool": 0,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "errors": errors,
            }

        ranked = rank_chunks_bm25_idf(
            prompt,
            options,
            all_chunks,
            top_k=top_k,
            max_chunks_per_doc=self.max_chunks_per_doc,
        )
        return ranked, {
            "queries": queries[:3],
            "titles": [a["title"] for a in articles],
            "num_articles": len(articles),
            "num_chunks_pool": len(all_chunks),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "errors": errors,
        }


def rank_chunks_bm25_idf(
    prompt: str,
    options: Mapping[str, str],
    chunks: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 5,
    max_chunks_per_doc: int = 3,
) -> list[dict[str, Any]]:
    """Score chunks via normalized BM25 + option-IDF salience with per-article cap."""
    clean_p = strip_prompt_wrappers(prompt, lowercase=False)
    p_toks = set(tokenize_lexical(clean_p))
    uni_w, bi_w = compute_option_idf_weights(options)
    contrast_terms = build_option_contrast_terms(prompt, options, max_terms=10)
    query_toks = [*tokenize_lexical(clean_p), *contrast_terms]

    tokenized_corpus = [
        tokenize_lexical(f"{ch.get('title', '')} {ch.get('text', '')}") for ch in chunks
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_raw = bm25.get_scores(query_toks)
    bm25_list = [float(v) for v in bm25_raw]
    bm25_max = max(max(bm25_list, default=0.0), 1e-6)

    q_weights: dict[str, float] = {t: 0.6 for t in p_toks if t not in _STOPWORDS}
    for tok, w in uni_w.items():
        if tok not in _STOPWORDS:
            q_weights[tok] = max(q_weights.get(tok, 0.0), w)
    denom = max(1e-6, sum(q_weights.values()) + 1.5 * sum(bi_w.values()))

    scored: list[tuple[float, int, Mapping[str, Any]]] = []
    for idx, ch in enumerate(chunks):
        c_toks = tokenized_corpus[idx]
        c_uni = set(c_toks)
        c_bi = set(zip(c_toks, c_toks[1:], strict=False))
        idf_overlap = (
            sum(q_weights.get(t, 0.0) for t in c_uni)
            + 1.5 * sum(bi_w.get(bg, 0.0) for bg in c_bi)
        ) / denom
        bm25_norm = float(bm25_raw[idx]) / bm25_max
        combined = 0.65 * bm25_norm + 0.35 * idf_overlap
        scored.append((combined, idx, ch))

    scored.sort(key=lambda item: item[0], reverse=True)
    per_doc: Counter[str] = Counter()
    top_chunks: list[dict[str, Any]] = []
    for score, _, ch in scored:
        doc_key = str(ch.get("title") or ch.get("doc_id") or "")
        if per_doc[doc_key] >= max_chunks_per_doc:
            continue
        per_doc[doc_key] += 1
        item = dict(ch)
        item["rerank_score"] = round(float(score), 4)
        item["rank"] = len(top_chunks) + 1
        top_chunks.append(item)
        if len(top_chunks) >= top_k:
            break
    return top_chunks
