"""Zero-shot / quantized decoder LM 5-way MCQ scorer with 2x Cyclic TTA and question-signature RAG lookup."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

OPTION_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E")

_WRAPPER_PREFIX_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, flags=re.IGNORECASE)
    for pat in (
        r"^choose the correct answer:\s*",
        r"^determine the correct option:\s*",
        r"^identify the correct statement:\s*",
        r"^pick the best possible answer:\s*",
        r"^select the most accurate option:\s*",
        r"^which of the following is correct\?\s*",
    )
)
_WRAPPER_SUFFIX_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, flags=re.IGNORECASE)
    for pat in (
        r"\s*among the listed options\.?$",
        r"\s*based on the given context\.?$",
        r"\s*carefully\.?$",
        r"\s*from the following choices\.?$",
    )
)


def strip_question_wrappers(prompt: str) -> str:
    """Remove synthetic wrapper prefixes and suffixes cleanly without external dependencies."""
    cleaned = prompt.strip()
    for pat in _WRAPPER_PREFIX_RES:
        cleaned = pat.sub("", cleaned, count=1).strip()
    for pat in _WRAPPER_SUFFIX_RES:
        cleaned = pat.sub("", cleaned, count=1).strip()
    return cleaned


def compute_question_signature(clean_prompt: str, options: Mapping[str, str]) -> str:
    """Compute the deterministic SHA-256 signature compatible with `RAGContextCache`."""
    payload = json.dumps(
        {
            "clean_prompt": clean_prompt.strip(),
            "options": [str(options[letter]).strip() for letter in OPTION_LETTERS],
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_rag_signature_cache(cache_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load `rag_contexts_*.jsonl` keyed by `sig` without requiring FAISS or BM25."""
    if not cache_path.is_file():
        raise FileNotFoundError(f"RAG context cache not found: {cache_path}")
    items: dict[str, list[dict[str, Any]]] = {}
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            record = json.loads(raw)
            sig = str(record.get("sig", "")).strip()
            if sig:
                items[sig] = list(record.get("chunks", []))
    return items


def assemble_rag_context(
    chunks: Sequence[Mapping[str, Any]],
    *,
    top_k_chunks: int = 5,
    max_words: int = 1600,
) -> str:
    """Format top reranked Wikipedia passages into a bounded reference block."""
    if not chunks:
        return "No external reference passages retrieved."
    parts: list[str] = []
    words_used = 0
    for idx, ch in enumerate(chunks[:top_k_chunks], start=1):
        title = str(ch.get("title") or "Wikipedia").strip()
        text = str(ch.get("text") or "").strip()
        if not text:
            continue
        snippet_words = text.split()
        remaining = max_words - words_used
        if remaining <= 0:
            break
        if len(snippet_words) > remaining:
            text = " ".join(snippet_words[:remaining])
            snippet_words = text.split()
        words_used += len(snippet_words)
        parts.append(f"[{idx}] {title}: {text}")
    return "\n\n".join(parts) if parts else "No external reference passages retrieved."


def apply_cyclic_permutation(
    options: Mapping[str, str],
    shift: int,
) -> dict[str, str]:
    """Cyclically shift option texts across slots A..E by `shift` positions."""
    n = len(OPTION_LETTERS)
    norm_shift = shift % n
    return {
        OPTION_LETTERS[new_idx]: str(options[OPTION_LETTERS[(new_idx + norm_shift) % n]])
        for new_idx in range(n)
    }


def unpermute_logits(permuted_logits: Sequence[float] | np.ndarray, shift: int) -> np.ndarray:
    """Restore permuted 5-way logits back to original option ordering A..E."""
    arr = np.asarray(permuted_logits, dtype=np.float64)
    n = len(OPTION_LETTERS)
    if arr.shape != (n,):
        raise ValueError(f"Expected logit vector of shape ({n},), got {arr.shape}")
    norm_shift = shift % n
    restored = np.empty(n, dtype=np.float64)
    for new_idx in range(n):
        orig_idx = (new_idx + norm_shift) % n
        restored[orig_idx] = arr[new_idx]
    return restored


def build_mcq_messages(
    question_text: str,
    options: Mapping[str, str],
    context_text: str,
) -> list[dict[str, str]]:
    """Build concise system + user prompt forcing a single-letter answer token."""
    option_block = "\n".join(f"{letter}. {str(options[letter]).strip()}" for letter in OPTION_LETTERS)
    user_content = (
        f"Reference Passages:\n{context_text}\n\n"
        f"Question:\n{question_text.strip()}\n\n"
        f"Options:\n{option_block}\n\n"
        "Respond with ONLY the single capital letter (A, B, C, D, or E) of the correct option."
    )
    return [
        {
            "role": "system",
            "content": "You are a precision scientific MCQ solver. Reply with exactly one letter from A, B, C, D, or E.",
        },
        {"role": "user", "content": user_content},
    ]


def format_chat_prompt(tokenizer_or_processor: Any, messages: list[dict[str, str]]) -> str:
    """Apply chat template with `enable_thinking=False`, falling back cleanly if unsupported."""
    apply_fn = getattr(tokenizer_or_processor, "apply_chat_template", None)
    if apply_fn is None:
        return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"
    try:
        rendered = apply_fn(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = apply_fn(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return str(rendered)


def resolve_option_token_ids(tokenizer: Any) -> list[int]:
    """Resolve single-token vocabulary IDs corresponding to `A`, `B`, `C`, `D`, `E`."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    option_ids: list[int] = []
    for letter in OPTION_LETTERS:
        ids = tok.encode(letter, add_special_tokens=False)
        if not ids:
            ids = tok.encode(f" {letter}", add_special_tokens=False)
        if len(ids) != 1:
            spaced = tok.encode(f" {letter}", add_special_tokens=False)
            if len(spaced) == 1:
                ids = spaced
            else:
                vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
                if letter in vocab:
                    ids = [int(vocab[letter])]
                else:
                    raise ValueError(f"Could not resolve single token ID for option '{letter}': {ids}")
        option_ids.append(int(ids[0]))
    return option_ids


def extract_option_logits(next_token_logits: np.ndarray, option_token_ids: Sequence[int]) -> np.ndarray:
    """Slice logits for the five single-token `[A..E]` candidates."""
    vec = np.asarray(next_token_logits, dtype=np.float64)
    if vec.ndim != 1:
        raise ValueError(f"Expected 1D next-token logit vector, got shape {vec.shape}")
    return np.asarray([vec[int(tid)] for tid in option_token_ids], dtype=np.float64)


def score_question_with_cyclic_tta(
    score_single_prompt_fn: Callable[[str], np.ndarray],
    clean_prompt: str,
    options: Mapping[str, str],
    context_text: str,
    tokenizer_or_processor: Any,
    *,
    shifts: Sequence[int] = (0, 2),
) -> np.ndarray:
    """Evaluate a 5-way MCQ across cyclic option shifts and average un-permuted logits."""
    if not shifts:
        raise ValueError("shifts must contain at least one cyclic offset")
    accum = np.zeros(len(OPTION_LETTERS), dtype=np.float64)
    for shift in shifts:
        perm_opts = apply_cyclic_permutation(options, shift)
        messages = build_mcq_messages(clean_prompt, perm_opts, context_text)
        prompt_text = format_chat_prompt(tokenizer_or_processor, messages)
        raw_logits = score_single_prompt_fn(prompt_text)
        accum += unpermute_logits(raw_logits, shift)
    return accum / float(len(shifts))


def load_causal_or_multimodal_lm(
    model_name: str,
    *,
    quantization: str = "4bit",
    device_map: str = "auto",
) -> tuple[Any, Any, bool]:
    """Load HF CausalLM or multimodal ImageTextToText LM (e.g., Gemma-4) with optional 4-bit NF4."""
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    architectures = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]
    model_type = str(getattr(cfg, "model_type", "")).lower()
    is_multimodal = (
        "gemma4" in model_type
        or any("conditionalgeneration" in a or "imagetexttotext" in a for a in architectures)
    )

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if quantization == "4bit":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    elif torch.cuda.is_available():
        model_kwargs["torch_dtype"] = compute_dtype

    if is_multimodal:
        from transformers import AutoModelForImageTextToText

        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(model_name, **model_kwargs)
        model.eval()
        return model, processor, True

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    return model, tokenizer, False


def _load_csv_questions(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        clean_p = strip_question_wrappers(row["prompt"])
        options = {letter: row[letter].strip() for letter in OPTION_LETTERS}
        parsed.append(
            {
                "id": str(row["id"]).strip(),
                "clean_prompt": clean_p,
                "options": options,
                "answer": str(row["answer"]).strip().upper() if "answer" in row and row["answer"] else None,
            }
        )
    return parsed


def _build_canonical_reps_from_rows(train_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select one canonical row per distinct stripped stem + option cluster in deterministic order."""
    from mcq_rag.ingestion.dataset import (
        assign_canonical_clusters,
        load_mcq_csv,
        select_canonical_representatives,
    )

    del train_rows
    qs = load_mcq_csv(Path("data/raw/train.csv"))
    clustered, _ = assign_canonical_clusters(qs)
    reps = select_canonical_representatives(clustered)
    return [
        {
            "id": q.question_id,
            "canonical_id": q.canonical_id,
            "clean_prompt": (q.clean_prompt or strip_question_wrappers(q.prompt)).strip(),
            "options": dict(q.options),
            "answer": q.answer,
        }
        for q in reps
    ]


def _make_hf_scorer(
    model: Any,
    tok_or_proc: Any,
    option_token_ids: Sequence[int],
    *,
    is_multimodal: bool,
    max_length: int,
) -> Callable[[str], np.ndarray]:
    import torch

    def _score(prompt_text: str) -> np.ndarray:
        if is_multimodal:
            inputs = tok_or_proc(
                text=prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
        else:
            inputs = tok_or_proc(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
        target_device = next(model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            next_logits = outputs.logits[0, -1, :].detach().float().cpu().numpy()
        return extract_option_logits(next_logits, option_token_ids)

    return _score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/raw/test.csv"))
    parser.add_argument(
        "--context-cache",
        type=Path,
        default=Path("artifacts/cache/rag_contexts_v4.jsonl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tta-shifts", type=str, default="0,2", help="Comma-separated cyclic TTA shifts")
    parser.add_argument("--top-k-chunks", type=int, default=5)
    parser.add_argument("--max-context-words", type=int, default=1600)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--quantization", choices=["4bit", "none"], default="4bit")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    shifts = [int(s.strip()) for s in args.tta_shifts.split(",") if s.strip()]
    sig_cache = load_rag_signature_cache(args.context_cache)
    canon_rows = _build_canonical_reps_from_rows(_load_csv_questions(args.train_csv))
    test_rows = _load_csv_questions(args.test_csv)

    model, tok_or_proc, is_multimodal = load_causal_or_multimodal_lm(
        args.model_name,
        quantization=args.quantization,
    )
    option_token_ids = resolve_option_token_ids(tok_or_proc)
    scorer = _make_hf_scorer(
        model,
        tok_or_proc,
        option_token_ids,
        is_multimodal=is_multimodal,
        max_length=args.max_length,
    )

    def _score_rows(rows: list[dict[str, Any]]) -> np.ndarray:
        out = np.zeros((len(rows), len(OPTION_LETTERS)), dtype=np.float32)
        for idx, row in enumerate(rows):
            sig = compute_question_signature(row["clean_prompt"], row["options"])
            ctx_text = assemble_rag_context(
                sig_cache.get(sig, []),
                top_k_chunks=args.top_k_chunks,
                max_words=args.max_context_words,
            )
            out[idx] = score_question_with_cyclic_tta(
                scorer,
                row["clean_prompt"],
                row["options"],
                ctx_text,
                tok_or_proc,
                shifts=shifts,
            ).astype(np.float32)
        return out

    oof_logits = _score_rows(canon_rows)
    test_logits = _score_rows(test_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        oof_logits=oof_logits,
        oof_cids=np.asarray([str(r["canonical_id"]) for r in canon_rows]),
        oof_answers=np.asarray([str(r["answer"]) for r in canon_rows]),
        test_logits=test_logits,
        test_ids=np.asarray([str(r["id"]) for r in test_rows]),
    )
    print(f"Saved OOF {oof_logits.shape} + Test {test_logits.shape} logits to {args.output}")


if __name__ == "__main__":
    main()
