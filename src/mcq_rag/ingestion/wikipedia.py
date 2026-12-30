"""Restart-safe Wikipedia ingestion client preserving metadata, provenance, and caching."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

from mcq_rag.config.settings import WikipediaConfig
from mcq_rag.schemas import Document, MCQQuestion
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import (
    build_search_query,
    clean_wiki_text,
    extract_wiki_search_queries,
    strip_prompt_wrappers,
    tokenize_lexical,
)

logger = get_logger(__name__)

WIKIPEDIA_API_TEMPLATE = "https://{lang}.wikipedia.org/w/api.php"


class WikipediaIngestor:
    """Fetches and caches Wikipedia articles with retry/backoff and full source metadata."""

    def __init__(
        self,
        config: WikipediaConfig,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self.api_url = WIKIPEDIA_API_TEMPLATE.format(lang=config.language)
        self._has_custom_transport = transport is not None
        self._client = httpx.Client(
            headers={"User-Agent": config.user_agent},
            timeout=config.timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> WikipediaIngestor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request_json(self, params: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = self._client.get(self.api_url, params=params)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                payload: dict[str, Any] = resp.json()
                return payload
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    retry_after = (
                        exc.response.headers.get("Retry-After")
                        if isinstance(exc, httpx.HTTPStatusError)
                        else None
                    )
                    if retry_after and retry_after.strip().isdigit():
                        sleep_s = min(30.0, float(retry_after.strip()) + 0.5)
                    elif (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code == 429
                        and not self._has_custom_transport
                    ):
                        sleep_s = min(30.0, 2.5 * (2**attempt))
                    elif self._has_custom_transport:
                        sleep_s = min(1.0, 0.05 * (2**attempt))
                    else:
                        sleep_s = min(8.0, 0.5 * (2**attempt))
                    logger.warning(
                        "Wikipedia API attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1,
                        self.config.max_retries + 1,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
        assert last_exc is not None
        raise last_exc

    def search_titles(self, query: str, limit: int | None = None) -> list[str]:
        """Search Wikipedia page titles for a query string."""
        k = limit or self.config.results_limit
        payload = self._request_json(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": k,
                "format": "json",
            }
        )
        hits = payload.get("query", {}).get("search", [])
        return [str(hit["title"]) for hit in hits if hit.get("title")]

    def fetch_pages_by_titles(self, titles: list[str]) -> list[Document]:
        """Fetch full plain-text extracts and canonical URLs for each Wikipedia title.

        Note: MediaWiki `prop=extracts` caps `exlimit` at 1 for full-article requests,
        so full extracts must be requested one title at a time rather than pipe-batched.
        """
        if not titles:
            self._last_redirects: dict[str, str] = {}
            return []
        docs: list[Document] = []
        redirects_map: dict[str, str] = {}
        for title in titles:
            payload = self._request_json(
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
            query_block = payload.get("query", {})
            for redir in query_block.get("redirects", []):
                src_t = str(redir.get("from") or "").strip()
                dst_t = str(redir.get("to") or "").strip()
                if src_t and dst_t:
                    redirects_map[src_t] = dst_t
            pages = query_block.get("pages", {})
            for page_id_str, page in pages.items():
                if page_id_str.startswith("-") or "missing" in page:
                    continue
                raw_text = str(page.get("extract") or "").strip()
                cleaned = clean_wiki_text(raw_text, lowercase=False)
                if not cleaned:
                    continue
                resolved_title = str(page.get("title") or title).strip()
                pageid = page.get("pageid", page_id_str)
                doc_id = f"wiki_{pageid}" if pageid else _hash_doc_id(resolved_title)
                url = str(
                    page.get("fullurl")
                    or f"https://{self.config.language}.wikipedia.org/wiki/{resolved_title.replace(' ', '_')}"
                )
                docs.append(
                    Document(
                        doc_id=doc_id,
                        title=resolved_title,
                        url=url,
                        source="wikipedia",
                        text=cleaned,
                    )
                )
        self._last_redirects = redirects_map
        return docs

    def ingest_questions(
        self,
        questions: Iterable[MCQQuestion],
        cache_path: Path | None = None,
        *,
        expand_existing: bool = False,
    ) -> tuple[list[Document], list[str]]:
        """Ingest Wikipedia articles for questions with restart-safe JSONL caching.

        Cache records map normalized query strings to retrieved title lists and document payloads
        so an interrupted run resumes from the exact point where it stopped.
        """
        resolved_cache = cache_path or self.config.cache_path
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)

        docs_by_id: dict[str, Document] = {}
        query_cache: dict[str, list[str]] = {}
        if resolved_cache.exists():
            with resolved_cache.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    entry_type = entry.get("type")
                    if entry_type == "doc":
                        doc = Document.model_validate(entry["document"])
                        docs_by_id[doc.doc_id] = doc
                    elif entry_type == "query":
                        query_cache[entry["query"]] = list(entry["doc_ids"])

        title_to_doc_id = {d.title: d.doc_id for d in docs_by_id.values()}
        missed_queries: list[str] = []
        seen_questions: set[str] = set()

        with resolved_cache.open("a", encoding="utf-8") as cache_fh:
            for q in questions:
                prompt_text = q.clean_prompt or strip_prompt_wrappers(q.prompt)
                contrast_str = build_search_query(q, mode="option_contrast")
                base_set = set(tokenize_lexical(prompt_text))
                extra_terms = [
                    t for t in tokenize_lexical(contrast_str) if t not in base_set and not t.isdigit()
                ]
                search_candidates = extract_wiki_search_queries(
                    prompt_text,
                    extra_terms=extra_terms[:6],
                )
                primary_q = prompt_text.strip()
                if primary_q in seen_questions:
                    continue
                seen_questions.add(primary_q)

                existing_ids = list(query_cache.get(primary_q, []))
                if primary_q in query_cache and (
                    not expand_existing or len(existing_ids) >= self.config.results_limit
                ):
                    for did in existing_ids:
                        if did in docs_by_id and primary_q not in docs_by_id[did].origin_queries:
                            docs_by_id[did].origin_queries.append(primary_q)
                    if not existing_ids:
                        missed_queries.append(primary_q)
                    continue

                collected_titles: list[str] = [
                    docs_by_id[did].title for did in existing_ids if did in docs_by_id
                ]
                try:
                    # Search focused entity/quoted/tail queries first ahead of full-sentence fallback
                    ordered_cands = search_candidates
                    per_q_limit = (
                        max(2, min(4, self.config.results_limit // 2))
                        if len(ordered_cands) >= 2
                        else self.config.results_limit
                    )
                    for candidate_q in ordered_cands:
                        hits = self.search_titles(candidate_q, limit=per_q_limit)
                        for t in hits:
                            if t not in collected_titles:
                                collected_titles.append(t)
                        if self.config.request_delay_seconds > 0:
                            time.sleep(self.config.request_delay_seconds)
                        if len(collected_titles) >= self.config.results_limit + 2:
                            break

                    selected_titles = collected_titles[: self.config.results_limit]
                    missing_titles = [t for t in selected_titles if t not in title_to_doc_id]
                    new_docs = self.fetch_pages_by_titles(missing_titles)
                    for doc in new_docs:
                        doc.origin_queries.append(primary_q)
                        docs_by_id[doc.doc_id] = doc
                        title_to_doc_id[doc.title] = doc.doc_id
                        cache_fh.write(
                            json.dumps({"type": "doc", "document": doc.model_dump()}) + "\n"
                        )
                    # Also bind requested title (handles redirects resolved by MediaWiki)
                    for src_t, dst_t in getattr(self, "_last_redirects", {}).items():
                        if src_t not in title_to_doc_id and dst_t in title_to_doc_id:
                            title_to_doc_id[src_t] = title_to_doc_id[dst_t]
                    for req_t in missing_titles:
                        if req_t not in title_to_doc_id:
                            for doc in new_docs:
                                if doc.title.lower().replace("–", "-") == req_t.lower().replace("–", "-"):
                                    title_to_doc_id[req_t] = doc.doc_id
                                    break

                    matched_doc_ids = [
                        title_to_doc_id[t] for t in selected_titles if t in title_to_doc_id
                    ]
                    for did in matched_doc_ids:
                        if primary_q not in docs_by_id[did].origin_queries:
                            docs_by_id[did].origin_queries.append(primary_q)
                    if not matched_doc_ids:
                        missed_queries.append(primary_q)

                    query_cache[primary_q] = matched_doc_ids
                    cache_fh.write(
                        json.dumps({"type": "query", "query": primary_q, "doc_ids": matched_doc_ids})
                        + "\n"
                    )
                    cache_fh.flush()
                    if self.config.request_delay_seconds > 0:
                        time.sleep(self.config.request_delay_seconds)
                except Exception as exc:
                    logger.error("Failed ingesting query %r: %s", primary_q, exc)
                    missed_queries.append(primary_q)

        return list(docs_by_id.values()), missed_queries


def _hash_doc_id(title: str) -> str:
    return f"doc_{hashlib.sha1(title.encode('utf-8')).hexdigest()[:12]}"


def save_documents_jsonl(documents: list[Document], path: Path) -> None:
    """Persist documents as human-inspectable JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for doc in documents:
            fh.write(doc.model_dump_json() + "\n")


def load_documents_jsonl(path: Path) -> list[Document]:
    """Load documents from JSONL."""
    if not path.exists():
        raise FileNotFoundError(f"Documents file not found: {path}")
    docs: list[Document] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(Document.model_validate_json(line))
    return docs
