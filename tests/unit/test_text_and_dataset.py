"""Unit tests for prompt wrapper normalization, canonical clustering, and grouped splits."""

from __future__ import annotations

from sklearn.model_selection import StratifiedGroupKFold

from mcq_rag.ingestion.dataset import (
    assign_canonical_clusters,
    assign_grouped_folds,
    select_canonical_representatives,
)
from mcq_rag.schemas import MCQQuestion
from mcq_rag.utils.text import (
    build_search_query,
    extract_wiki_search_queries,
    strip_prompt_wrappers,
    tokenize_lexical,
)


def test_strip_prompt_wrappers_handles_all_prefixes_and_suffixes() -> None:
    raw = (
        "Pick the best possible answer: Which of the following is correct? "
        "What is the Peierls bracket? among the listed options."
    )
    assert strip_prompt_wrappers(raw) == "What is the Peierls bracket?"


def test_build_search_query_extracts_contrast_terms() -> None:
    q = MCQQuestion(
        question_id="1",
        prompt="Determine the correct option: What describes light-matter energy shifts? carefully.",
        options={
            "A": "Blueshifting in dense plasma",
            "B": "Redshifting via expansion",
            "C": "Reddening from dust",
            "D": "Whitening of spectra",
            "E": "Yellowing of glass",
        },
    )
    query = build_search_query(q, mode="option_contrast")
    assert "Determine the correct option" not in query
    assert "reddening" in query.lower()
    assert "dust" in query.lower()

    # Round-robin fairness: long options A/B must not starve distinctive terms from D/E
    q_long = MCQQuestion(
        question_id="2",
        prompt="What is coherence?",
        options={
            "A": "alphaone alphatwo alphathree alphafour alphafive alphasix alphaseven alphaeight",
            "B": "betaone betatwo betathree betafour betafive betasix betaseven betaeight",
            "C": "Spatial wave",
            "D": "Temporal wave",
            "E": "Diameter coherence-area Ac",
        },
    )
    balanced = build_search_query(q_long, mode="option_contrast").lower()
    assert "coherence-area" in balanced
    assert "diameter" in balanced
    assert "ac" in balanced


def test_extract_wiki_search_queries_adds_keyword_fallback() -> None:
    queries = extract_wiki_search_queries(
        "What is Martin Heidegger's view on the relationship between time and human existence?"
    )
    assert len(queries) >= 2
    assert "Martin" in queries[0]
    assert "Heidegger" in queries[0]
    assert queries[-1].startswith("What is Martin Heidegger")


def test_extract_wiki_search_queries_preserves_tail_entities_and_quotes() -> None:
    c021_prompt = (
        "Which of the following statements accurately describes the blocking temperature "
        "of an antiferromagnetic layer in a spin valve?"
    )
    queries = extract_wiki_search_queries(c021_prompt, extra_terms=["aligned", "loses"])
    assert "spin" in queries[0].lower() and "valve" in queries[0].lower()
    assert "statements" not in queries[0].lower()
    assert any("spin valve" in q.lower() for q in queries)

    c063_prompt = (
        "What is the estimated redshift of CEERS-93316, a candidate high-redshift galaxy "
        "observed by the James Webb Space Telescope?"
    )
    jwst_queries = extract_wiki_search_queries(c063_prompt)
    assert "James" in jwst_queries[0] and "Telescope" in jwst_queries[0]
    assert "James Webb Space Telescope" in jwst_queries

    c017_prompt = 'Who proposed the concept of "maximal acceleration"?'
    quoted_queries = extract_wiki_search_queries(c017_prompt)
    assert '"maximal acceleration"' in quoted_queries

    # Even with tight explicit max_terms=6, tail entity terms remain covered
    tight_queries = extract_wiki_search_queries(c021_prompt, max_terms=6)
    assert any("valve" in q.lower() for q in tight_queries)


def test_tokenize_lexical_normalizes_hyphens_and_preserves_greek_math() -> None:
    # U+2010..U+2012 and U+2043 normalize to ASCII hyphen without splitting exponents
    c054_tokens = tokenize_lexical("d = 3.1\u00b710\u201112 m/V in AT\u2010cut quartz\u2012x and y\u2043z")
    assert "10-12" in c054_tokens
    assert "m/v" in c054_tokens
    assert "at-cut" in c054_tokens
    assert "quartz-x" in c054_tokens
    assert "y-z" in c054_tokens

    # Greek letters (including combining hat on rho) and math/physics symbols are preserved
    sci_tokens = tokenize_lexical("Operator \u03c1\u0302, \u03bc, |\u03a8\u27e9, TGF-\u03b2, {i} \u2192 {j}, 5\u221a100 \u2248 2.512")
    for expected in ("\u03c1", "\u03bc", "\u03c8", "tgf-\u03b2", "\u2192", "\u221a", "\u2248"):
        assert expected in sci_tokens


def test_canonical_clustering_and_grouped_folds_prevent_leakage() -> None:
    base_opts = {
        "A": "Option alpha explanation",
        "B": "Option beta explanation",
        "C": "Option gamma explanation",
        "D": "Option delta explanation",
        "E": "Option epsilon explanation",
    }
    questions = [
        MCQQuestion(question_id="1", prompt="What is photon momentum?", options=base_opts, answer="A"),
        MCQQuestion(
            question_id="2",
            prompt="Pick the best possible answer: What is photon momentum? carefully.",
            options=base_opts,
            answer="A",
        ),
        MCQQuestion(
            question_id="3",
            prompt="Which of the following is correct? What is the photon momentum?",
            options=base_opts,
            answer="A",
        ),
        MCQQuestion(
            question_id="4",
            prompt="What is mitochondrial ATP synthesis?",
            options={k: f"Cellular respiration step {k}" for k in "ABCDE"},
            answer="B",
        ),
        MCQQuestion(
            question_id="5",
            prompt="What is plate tectonics?",
            options={k: f"Geological lithosphere plate {k}" for k in "ABCDE"},
            answer="C",
        ),
        MCQQuestion(
            question_id="6",
            prompt="What is quantum tunneling?",
            options={k: f"Wavefunction barrier transmission {k}" for k in "ABCDE"},
            answer="D",
        ),
    ]
    clustered, summary = assign_canonical_clusters(questions, jaccard_threshold=0.70)
    assert summary["canonical_clusters"] == 4
    assert summary["mixed_label_clusters"] == 0
    assert clustered[0].canonical_id == clustered[1].canonical_id == clustered[2].canonical_id

    reps = select_canonical_representatives(clustered)
    assert len(reps) == 4
    assert reps[0].prompt == "What is photon momentum?"

    folds = assign_grouped_folds(clustered, n_splits=2, seed=42)
    assert len(set(folds.values())) == 2
    labels = [q.answer for q in clustered]
    groups = [q.canonical_id for q in clustered]
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    for train_idx, val_idx in splitter.split(clustered, labels, groups):
        assert not ({groups[i] for i in train_idx} & {groups[i] for i in val_idx})


def test_normalization_is_casefolded_wrapper_stripping_and_canonical_groups() -> None:
    options = {letter: f"Option {letter} statement" for letter in "ABCDE"}
    questions = [
        MCQQuestion(
            question_id="a",
            prompt="What is photon momentum?",
            options=options,
            answer="A",
        ),
        MCQQuestion(
            question_id="b",
            prompt="PICK THE BEST POSSIBLE ANSWER: WHAT IS PHOTON MOMENTUM? CAREFULLY.",
            options=options,
            answer="A",
        ),
    ]
    assert strip_prompt_wrappers(questions[0].prompt, lowercase=True) == strip_prompt_wrappers(
        questions[1].prompt, lowercase=True
    )
    clustered, audit = assign_canonical_clusters(questions)
    assert audit["unique_stripped_prompts"] == 1
    assert audit["canonical_clusters"] == 1
    assert audit["mixed_label_clusters"] == 0
    assert clustered[0].canonical_id == clustered[1].canonical_id
