"""Free-CPU Hugging Face Spaces Streamlit app: Live Wikipedia RAG + CoMatch INT8 + Gemma-4 Q4_0."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

try:
    from .model_engine import (
        DEFAULT_COMATCH_TEMPERATURE,
        DEFAULT_COMATCH_WEIGHT,
        DEFAULT_GEMMA4_TEMPERATURE,
        DEFAULT_GEMMA4_WEIGHT,
        combine_v34c_predictions,
        load_comatch_encoder_cpu,
        load_gemma4_gguf_cpu,
        score_comatch_cpu,
        score_gemma4_gguf_cpu,
    )
    from .rag_engine import OPTION_LETTERS, WikipediaRetriever, rank_chunks_bm25_idf
except ImportError:
    from model_engine import (
        DEFAULT_COMATCH_TEMPERATURE,
        DEFAULT_COMATCH_WEIGHT,
        DEFAULT_GEMMA4_TEMPERATURE,
        DEFAULT_GEMMA4_WEIGHT,
        combine_v34c_predictions,
        load_comatch_encoder_cpu,
        load_gemma4_gguf_cpu,
        score_comatch_cpu,
        score_gemma4_gguf_cpu,
    )
    from rag_engine import OPTION_LETTERS, WikipediaRetriever, rank_chunks_bm25_idf

# Respect CPU thread budget cleanly inside 2-vCPU Spaces containers
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

PRESET_EXAMPLES: dict[str, dict[str, Any]] = {
    "Condensed Matter — Spin Valve Blocking Temperature": {
        "prompt": (
            "Which of the following statements accurately describes the blocking temperature "
            "of an antiferromagnetic layer in a spin valve?"
        ),
        "options": {
            "A": (
                "The blocking temperature of an antiferromagnetic layer in a spin valve is the temperature "
                "at which the magnetization of the ferromagnetic layer becomes aligned with the magnetic "
                "field. The blocking temperature is typically higher than the Néel temperature."
            ),
            "B": (
                'The blocking temperature of an antiferromagnetic layer in a spin valve is the temperature '
                'below which the layer loses its ability to "pin" the magnetization direction of an '
                'adjacent ferromagnetic layer. The blocking temperature is typically higher than the '
                'Néel temperature.'
            ),
            "C": (
                "The blocking temperature of an antiferromagnetic layer in a spin valve is the temperature "
                "at which the ferromagnetic layer becomes completely demagnetized. The blocking "
                "temperature is typically higher than the Néel temperature."
            ),
            "D": (
                "The blocking temperature of an antiferromagnetic layer in a spin valve is the temperature "
                "at or above which the layer ceases to prevent the orientation of an adjacent "
                "ferromagnetic layer. The blocking temperature is typically lower than the Néel "
                "temperature."
            ),
            "E": (
                'The blocking temperature of an antiferromagnetic layer in a spin valve is the temperature '
                'at which the ferromagnetic layer loses its ability to "pin" the magnetization direction '
                'of an adjacent antiferromagnetic layer. The blocking temperature is typically higher than '
                'the Néel temperature.'
            ),
        },
    },
    "Mathematical Physics — Peierls Bracket": {
        "prompt": "What is the Peierls bracket in canonical quantization?",
        "options": {
            "A": "The Peierls bracket is a mathematical symbol used to represent the Poisson algebra in the canonical quantization method.",
            "B": "The Peierls bracket is a mathematical tool used to generate the Hamiltonian in the canonical quantization method.",
            "C": "The Peierls bracket is a Poisson bracket derived from the action in the canonical quantization method that converts the quotient algebra into a Poisson algebra.",
            "D": "The Peierls bracket is a mathematical symbol used to represent the quotient algebra in the canonical quantization method.",
            "E": "The Peierls bracket is a mathematical tool used to generate the Euler-Lagrange equations in the canonical quantization method.",
        },
    },
    "Statistical Physics — Ultraviolet Catastrophe": {
        "prompt": 'What is the "ultraviolet catastrophe"?',
        "options": {
            "A": "It is a phenomenon that occurs only in multi-mode vibration.",
            "B": "It is the misbehavior of a formula for higher frequencies.",
            "C": "It is the standing wave of a string in harmonic resonance.",
            "D": "It is a flaw in classical physics that results in the misallocation of energy.",
            "E": "It is a disproven theory about the distribution of electromagnetic radiation.",
        },
    },
    "Custom Question": {
        "prompt": "",
        "options": {letter: "" for letter in OPTION_LETTERS},
    },
}


@st.cache_resource(show_spinner=False)
def _cached_comatch_encoder() -> Any:
    return load_comatch_encoder_cpu(quantize_int8=True)


@st.cache_resource(show_spinner=False)
def _cached_gemma4_gguf() -> Any:
    return load_gemma4_gguf_cpu(n_ctx=2048, n_threads=2)


def _load_preset_into_state(preset_name: str) -> None:
    preset = PRESET_EXAMPLES[preset_name]
    st.session_state["q_prompt"] = preset["prompt"]
    for letter in OPTION_LETTERS:
        st.session_state[f"opt_{letter}"] = preset["options"][letter]


def main() -> None:
    st.set_page_config(
        page_title="Smart MCQ Solver — Pure-Local RAG + 2-Family Ensemble",
        page_icon="🔬",
        layout="wide",
    )

    st.title("Smart MCQ Solver: Hybrid Wikipedia RAG + Pure-Local Ensemble")
    st.caption(
        "Free-CPU deployment of CoMatch DeBERTa-v3-large (INT8) + frozen Gemma-4-E4B-it (GGUF Q4_0) "
        "grounded over live Wikipedia search with calibrated Top-3 MAP@3 ranking."
    )

    if "q_prompt" not in st.session_state:
        first_key = next(iter(PRESET_EXAMPLES))
        st.session_state["selected_preset"] = first_key
        _load_preset_into_state(first_key)

    with st.sidebar:
        st.header("Inference Profile")
        mode = st.radio(
            "Model Mode",
            options=[
                "2-Family Ensemble (v34c: DeBERTa-lg INT8 + Gemma-4 Q4_0)",
                "Fast Encoder Only (CoMatch DeBERTa-lg INT8)",
            ],
            index=0,
        )
        use_gemma4 = mode.startswith("2-Family")
        use_cyclic_tta = st.checkbox(
            "2x Cyclic TTA on Gemma-4 (shifts 0, 2)",
            value=False,
            disabled=not use_gemma4,
            help="Averages two cyclic option permutations to remove slot bias (doubles decoder latency on 2 vCPU).",
        )
        top_k_chunks = st.slider("Wikipedia evidence chunks", min_value=3, max_value=5, value=5)

        st.divider()
        st.subheader("Nested OOF Calibration (v34c)")
        st.markdown(
            f"- `CoMatch DeBERTa-lg`: `T={DEFAULT_COMATCH_TEMPERATURE:.4f}`, `w={DEFAULT_COMATCH_WEIGHT:.3f}`\n"
            f"- `Gemma-4-E4B-it Q4_0`: `T={DEFAULT_GEMMA4_TEMPERATURE:.4f}`, `w={DEFAULT_GEMMA4_WEIGHT:.3f}`\n"
            "- Nested OOF MAP@3: `0.9733` (`99.0%` Top-3 Recall)"
        )

    preset_choice = st.selectbox(
        "Load Canonical STEM Example or Write Custom MCQ",
        options=list(PRESET_EXAMPLES.keys()),
        key="selected_preset",
        on_change=lambda: _load_preset_into_state(st.session_state["selected_preset"]),
    )
    del preset_choice

    prompt_text = st.text_area("Question Stem", key="q_prompt", height=90)
    col_left, col_right = st.columns(2)
    options_input: dict[str, str] = {}
    for idx, letter in enumerate(OPTION_LETTERS):
        target_col = col_left if idx < 3 else col_right
        with target_col:
            options_input[letter] = st.text_area(f"Option {letter}", key=f"opt_{letter}", height=80)

    with st.expander("Optional Manual Reference Passage (overrides live Wikipedia search if provided)"):
        manual_ctx = st.text_area("Paste reference text (optional)", value="", height=110)

    solve_clicked = st.button("Retrieve Evidence & Solve Top-3", type="primary", use_container_width=True)
    if not solve_clicked:
        return

    if not prompt_text.strip() or any(not options_input[k].strip() for k in OPTION_LETTERS):
        st.error("Please provide a non-empty question stem and all five options (A–E).")
        return

    with st.status("Running Hybrid RAG & Pure-Local Inference...", expanded=True) as status:
        if manual_ctx.strip():
            manual_chunk = [
                {
                    "chunk_id": "manual_0",
                    "doc_id": "manual",
                    "title": "User Reference Context",
                    "url": "",
                    "text": manual_ctx.strip(),
                }
            ]
            chunks = rank_chunks_bm25_idf(prompt_text, options_input, manual_chunk, top_k=1)
            rag_meta: dict[str, Any] = {
                "queries": ["manual reference"],
                "titles": ["User Reference Context"],
                "num_articles": 1,
                "num_chunks_pool": 1,
                "elapsed_s": 0.0,
                "errors": [],
            }
        else:
            st.write("Querying English Wikipedia + ranking chunks via BM25 + option-IDF...")
            retriever = WikipediaRetriever(max_chunks_per_doc=3)
            try:
                chunks, rag_meta = retriever.retrieve(prompt_text, options_input, top_k=top_k_chunks)
            finally:
                retriever.close()

        st.write("Loading / scoring CoMatch DeBERTa-v3-large (Dynamic INT8)...")
        comatch_bundle = _cached_comatch_encoder()
        comatch_logits, t_comatch = score_comatch_cpu(comatch_bundle, prompt_text, options_input, chunks)

        gemma_logits = None
        t_gemma = 0.0
        if use_gemma4:
            st.write("Loading / scoring Gemma-4-E4B-it (GGUF Q4_0, single-token [A..E] logits)...")
            gemma_llm = _cached_gemma4_gguf()
            shifts = (0, 2) if use_cyclic_tta else (0,)
            gemma_logits, t_gemma = score_gemma4_gguf_cpu(
                gemma_llm,
                prompt_text,
                options_input,
                chunks,
                tta_shifts=shifts,
            )

        result = combine_v34c_predictions(
            comatch_logits,
            options_input,
            gemma4_logits=gemma_logits,
        )
        status.update(
            label=f"Complete — Top-3 Prediction: {result['top3_string']}",
            state="complete",
            expanded=False,
        )

    st.subheader(f"Top-3 Ranked Prediction (MAP@3 Output): `{result['top3_string']}`")

    m_cols = st.columns(4)
    m_cols[0].metric("Top-1 Choice", f"Option {result['ranked'][0]['letter']}", f"{100.0 * result['ranked'][0]['probability']:.1f}%")
    m_cols[1].metric("Wikipedia RAG", f"{len(chunks)} chunks", f"{rag_meta['elapsed_s']:.2f}s")
    m_cols[2].metric("CoMatch INT8", f"{t_comatch:.2f}s", "34.9% blend" if use_gemma4 else "100% standalone")
    m_cols[3].metric(
        "Gemma-4 Q4_0",
        f"{t_gemma:.2f}s" if use_gemma4 else "Skipped",
        "65.1% blend" if use_gemma4 else "Fast mode",
    )

    if rag_meta.get("errors") and not chunks:
        st.warning(f"Wikipedia retrieval encountered an error and scored zero-context fallback: {rag_meta['errors']}")

    st.markdown("### Ranked Candidates & Calibrated Confidence")
    for item in result["ranked"][:3]:
        prob_pct = 100.0 * item["probability"]
        st.markdown(f"**Rank #{item['rank']} — Option {item['letter']}** (`{prob_pct:.1f}%`)")
        st.progress(min(1.0, max(0.0, float(item["probability"]))))
        st.write(item["text"])

    st.markdown("### Per-Family Probability Breakdown")
    breakdown_rows = []
    for letter in OPTION_LETTERS:
        row: dict[str, Any] = {
            "Option": letter,
            "CoMatch DeBERTa-lg (%)": round(100.0 * result["comatch_probs"][letter], 2),
        }
        if result["gemma4_probs"] is not None:
            row["Gemma-4-E4B-it (%)"] = round(100.0 * result["gemma4_probs"][letter], 2)
        row["Final Calibrated (%)"] = round(100.0 * result["ensemble_probs"][letter], 2)
        breakdown_rows.append(row)
    st.dataframe(pd.DataFrame(breakdown_rows), use_container_width=True, hide_index=True)

    st.markdown("### Retrieved Wikipedia Evidence (`[C1..C5]`)")
    st.caption(f"Search queries issued: {', '.join(rag_meta.get('queries', []))}")
    if not chunks:
        st.info("No Wikipedia passages retrieved for this query.")
    else:
        for ch in chunks:
            score_tag = f" | score={ch['rerank_score']:.3f}" if "rerank_score" in ch else ""
            header = f"[C{ch.get('rank', '?')}] {ch.get('title', 'Wikipedia')}{score_tag}"
            with st.expander(header, expanded=(ch.get("rank") == 1)):
                if ch.get("url"):
                    st.markdown(f"Source: [{ch['url']}]({ch['url']})")
                st.write(ch.get("text", ""))


if __name__ == "__main__":
    main()
