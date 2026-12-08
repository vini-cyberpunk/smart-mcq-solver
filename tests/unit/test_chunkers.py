"""Unit tests for chunking strategies and metadata preservation."""

from __future__ import annotations

from mcq_rag.chunking.chunkers import (
    LegacySentenceChunker,
    ParentChildChunker,
    RecursiveTokenChunker,
    SentenceWindowChunker,
    split_sentences,
)
from mcq_rag.schemas import Document


def test_abbreviation_aware_sentence_splitting() -> None:
    text = (
        "Dr. J. R. Oppenheimer studied e.g. quantum electrodynamics at 1.5 MeV. "
        "This became foundational in U.S. physics."
    )
    sents = split_sentences(text)
    assert len(sents) == 2
    assert sents[0].startswith("Dr. J. R. Oppenheimer")
    assert sents[1] == "This became foundational in U.S. physics."


def test_chunkers_preserve_metadata_and_parent_links() -> None:
    doc = Document(
        doc_id="wiki_42",
        title="Quantum Mechanics",
        url="https://en.wikipedia.org/wiki/Quantum_mechanics",
        text=" ".join(f"Sentence number {i} discusses wavefunctions and operators." for i in range(30)),
    )

    legacy = LegacySentenceChunker(sentences_per_chunk=3).chunk_document(doc)
    assert len(legacy) == 10
    assert all(c.doc_id == "wiki_42" and c.title == "Quantum Mechanics" for c in legacy)

    windowed = SentenceWindowChunker(sentences_per_chunk=4, sentence_overlap=1, max_words=35).chunk_document(doc)
    assert len(windowed) > 0
    assert all(c.word_count <= 35 for c in windowed)

    recursive = RecursiveTokenChunker(chunk_words=40, overlap_words=10).chunk_document(doc)
    assert len(recursive) >= 4
    assert all(c.word_count <= 40 for c in recursive)

    pc = ParentChildChunker(parent_words=90, child_words=30, child_overlap_words=8).chunk_document(doc)
    assert len(pc) > 0
    assert all(c.parent_id is not None and c.parent_text is not None for c in pc)

    # Boundary sentence exceeding overlap_words still carries forward to prevent broken definitions
    boundary_doc = Document(
        doc_id="wiki_99",
        title="Coherence",
        url="https://en.wikipedia.org/wiki/Coherence",
        text=(
            "First introductory sentence. "
            "Second long defining sentence contains twenty distinct tokens explaining the diameter of the coherence area Ac cleanly here. "
            "Ac is the relevant type of coherence for interferometry."
        ),
    )
    b_chunks = RecursiveTokenChunker(chunk_words=24, overlap_words=8).chunk_document(boundary_doc)
    assert len(b_chunks) >= 2
    assert any("Ac" in c.text and "interference" not in c.text and "diameter" in c.text for c in b_chunks)
