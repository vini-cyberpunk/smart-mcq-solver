"""Document chunking strategies with provenance preservation and token/word budget controls."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path

from mcq_rag.config.settings import ChunkingConfig
from mcq_rag.schemas import Chunk, Document
from mcq_rag.utils.text import normalize_whitespace

_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "sr.",
    "jr.",
    "vs.",
    "etc.",
    "fig.",
    "eq.",
    "no.",
    "al.",
    "u.s.",
    "u.k.",
    "approx.",
)


def _mask_dot(match: re.Match[str]) -> str:
    return match.group(0).replace(".", "<DOT>")


def split_sentences(text: str) -> list[str]:
    """Abbreviation-aware sentence splitter avoiding naive breaks on e.g., Dr., or decimals."""
    protected = text
    for abbr in _ABBREVIATIONS:
        pattern = re.compile(re.escape(abbr), flags=re.IGNORECASE)
        if pattern.search(protected):
            protected = pattern.sub(_mask_dot, protected)

    # Protect single-letter initials like "J. R. Oppenheimer" and decimal numbers like "1.5"
    protected = re.sub(r"\b([A-Za-z])\.(?=\s+[A-Za-z])", r"\1<DOT>", protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)

    raw_parts = re.split(r"(?<=[.!?])\s+", protected.strip())
    sentences: list[str] = []
    for part in raw_parts:
        restored = normalize_whitespace(part.replace("<DOT>", "."))
        if restored:
            sentences.append(restored)
    return sentences


def _cap_words_split(text: str, max_words: int, overlap_words: int = 20) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap_words)
    parts: list[str] = []
    for start in range(0, len(words), step):
        slice_words = words[start : start + max_words]
        if slice_words:
            parts.append(" ".join(slice_words))
        if start + max_words >= len(words):
            break
    return parts


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""

    strategy_name: str

    @abstractmethod
    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single Document into provenance-preserving Chunks."""

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Split a list of Documents into Chunks."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


class LegacySentenceChunker(BaseChunker):
    """Baseline parity chunker matching the original fixed 3-sentence non-overlapping split."""

    strategy_name = "legacy_sentence"

    def __init__(self, sentences_per_chunk: int = 3) -> None:
        self.sentences_per_chunk = sentences_per_chunk

    def chunk_document(self, doc: Document) -> list[Chunk]:
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", doc.text.strip()) if s.strip()
        ]
        chunks: list[Chunk] = []
        for idx, start in enumerate(range(0, len(sentences), self.sentences_per_chunk)):
            text = " ".join(sentences[start : start + self.sentences_per_chunk])
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_c{idx:04d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    url=doc.url,
                    source=doc.source,
                    chunk_index=idx,
                    text=text,
                    word_count=len(text.split()),
                )
            )
        return chunks


class SentenceWindowChunker(BaseChunker):
    """Overlapping sentence-window chunker with max-word clamping for encoder token limits."""

    strategy_name = "sentence_window"

    def __init__(
        self,
        sentences_per_chunk: int = 4,
        sentence_overlap: int = 1,
        max_words: int = 220,
    ) -> None:
        self.sentences_per_chunk = sentences_per_chunk
        self.sentence_overlap = min(sentence_overlap, max(0, sentences_per_chunk - 1))
        self.max_words = max_words

    def chunk_document(self, doc: Document) -> list[Chunk]:
        sentences = split_sentences(doc.text)
        if not sentences:
            return []
        step = max(1, self.sentences_per_chunk - self.sentence_overlap)
        chunks: list[Chunk] = []
        c_idx = 0
        for start in range(0, len(sentences), step):
            window = sentences[start : start + self.sentences_per_chunk]
            window_text = " ".join(window)
            for piece in _cap_words_split(window_text, max_words=self.max_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}_c{c_idx:04d}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        url=doc.url,
                        source=doc.source,
                        chunk_index=c_idx,
                        text=piece,
                        word_count=len(piece.split()),
                    )
                )
                c_idx += 1
            if start + self.sentences_per_chunk >= len(sentences):
                break
        return chunks


class RecursiveTokenChunker(BaseChunker):
    """Word-budgeted recursive text splitter with paragraph/sentence awareness and overlap."""

    strategy_name = "recursive_token"

    def __init__(self, chunk_words: int = 160, overlap_words: int = 32) -> None:
        self.chunk_words = chunk_words
        self.overlap_words = min(overlap_words, max(0, chunk_words // 2))

    def chunk_document(self, doc: Document) -> list[Chunk]:
        sentences = split_sentences(doc.text)
        if not sentences:
            return []

        chunks: list[Chunk] = []
        current_sents: list[str] = []
        current_words = 0
        c_idx = 0

        def _flush(sents: list[str]) -> None:
            nonlocal c_idx
            text = " ".join(sents).strip()
            if not text:
                return
            for piece in _cap_words_split(text, max_words=self.chunk_words, overlap_words=self.overlap_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}_c{c_idx:04d}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        url=doc.url,
                        source=doc.source,
                        chunk_index=c_idx,
                        text=piece,
                        word_count=len(piece.split()),
                    )
                )
                c_idx += 1

        for sent in sentences:
            sent_words = len(sent.split())
            if current_sents and (current_words + sent_words > self.chunk_words):
                _flush(current_sents)
                # Retain tail sentences fitting within overlap_words; guarantee at least 1 boundary sentence
                overlap_sents: list[str] = []
                overlap_count = 0
                for prev in reversed(current_sents):
                    pw = len(prev.split())
                    if overlap_count + pw <= self.overlap_words:
                        overlap_sents.insert(0, prev)
                        overlap_count += pw
                    else:
                        break
                if not overlap_sents and self.overlap_words > 0 and len(current_sents) > 1:
                    last_words = current_sents[-1].split()
                    if len(last_words) <= max(self.overlap_words * 2, self.chunk_words // 2):
                        overlap_sents = [current_sents[-1]]
                        overlap_count = len(last_words)
                    else:
                        tail = " ".join(last_words[-self.overlap_words :])
                        overlap_sents = [tail]
                        overlap_count = len(tail.split())
                current_sents = overlap_sents
                current_words = overlap_count
            current_sents.append(sent)
            current_words += sent_words

        if current_sents:
            _flush(current_sents)
        return chunks


class ParentChildChunker(BaseChunker):
    """Hierarchical chunker indexing concise child chunks linked to broader parent windows."""

    strategy_name = "parent_child"

    def __init__(
        self,
        parent_words: int = 320,
        child_words: int = 100,
        child_overlap_words: int = 20,
    ) -> None:
        self.parent_chunker = RecursiveTokenChunker(
            chunk_words=parent_words,
            overlap_words=min(96, parent_words // 4),
        )
        self.child_chunker = RecursiveTokenChunker(
            chunk_words=child_words,
            overlap_words=child_overlap_words,
        )

    def chunk_document(self, doc: Document) -> list[Chunk]:
        parents = self.parent_chunker.chunk_document(doc)
        children: list[Chunk] = []
        c_idx = 0
        for p_idx, parent in enumerate(parents):
            parent_id = f"{doc.doc_id}_p{p_idx:04d}"
            temp_doc = Document(
                doc_id=doc.doc_id,
                title=doc.title,
                url=doc.url,
                source=doc.source,
                text=parent.text,
            )
            sub_chunks = self.child_chunker.chunk_document(temp_doc)
            for sub in sub_chunks:
                children.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}_c{c_idx:04d}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        url=doc.url,
                        source=doc.source,
                        chunk_index=c_idx,
                        text=sub.text,
                        parent_id=parent_id,
                        parent_text=parent.text,
                        word_count=sub.word_count,
                    )
                )
                c_idx += 1
        return children


def build_chunker(config: ChunkingConfig) -> BaseChunker:
    """Instantiate configured chunker strategy."""
    if config.strategy == "legacy_sentence":
        return LegacySentenceChunker(sentences_per_chunk=config.sentences_per_chunk)
    if config.strategy == "sentence_window":
        return SentenceWindowChunker(
            sentences_per_chunk=config.sentences_per_chunk,
            sentence_overlap=config.sentence_overlap,
            max_words=config.max_words,
        )
    if config.strategy == "recursive_token":
        return RecursiveTokenChunker(
            chunk_words=config.chunk_words,
            overlap_words=config.overlap_words,
        )
    if config.strategy == "parent_child":
        return ParentChildChunker(
            parent_words=config.parent_words,
            child_words=config.chunk_words,
            child_overlap_words=config.overlap_words,
        )
    raise ValueError(f"Unsupported chunking strategy: {config.strategy}")


def save_chunks_jsonl(chunks: list[Chunk], path: Path) -> None:
    """Persist chunks as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")


def load_chunks_jsonl(path: Path) -> list[Chunk]:
    """Load chunks from JSONL."""
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(Chunk.model_validate_json(line))
    return chunks
