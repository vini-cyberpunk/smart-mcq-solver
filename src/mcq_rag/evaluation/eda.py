"""Reusable, deterministic EDA helpers for the MCQ-RAG dataset."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from mcq_rag.ingestion.dataset import (
    assign_canonical_clusters,
    select_canonical_representatives,
)
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.utils.text import (
    PROMPT_PREFIX_PATTERNS,
    PROMPT_SUFFIX_PATTERNS,
    canonical_signature_tokens,
    strip_prompt_wrappers,
    tokenize_lexical,
)

DEFAULT_RAW_DATA_CANDIDATES: tuple[Path, ...] = (
    Path("/kaggle/working/repo/data/raw"),
    Path("data/raw"),
    Path("../data/raw"),
    Path("../../data/raw"),
)


def resolve_raw_data_dir(candidates: Sequence[Path] | None = None) -> Path:
    """Auto-detect the directory containing raw train.csv and test.csv."""
    search_paths = tuple(candidates) if candidates is not None else DEFAULT_RAW_DATA_CANDIDATES
    for candidate in search_paths:
        if (candidate / "train.csv").is_file() and (candidate / "test.csv").is_file():
            return candidate
    searched = ", ".join(str(p) for p in search_paths)
    raise FileNotFoundError(f"Could not locate train.csv and test.csv in any of: {searched}")


def load_raw_splits(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Load raw train.csv and test.csv from an auto-detected or explicit directory."""
    resolved = data_dir if data_dir is not None else resolve_raw_data_dir()
    train_df = pd.read_csv(resolved / "train.csv")
    test_df = pd.read_csv(resolved / "test.csv")
    return train_df, test_df, resolved


def _percentile_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def compute_basic_eda_stats(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Compute schema, missingness, unique prompt counts, and word/token length stats."""
    train_stripped = [strip_prompt_wrappers(str(p), lowercase=False) for p in train_df["prompt"]]
    test_stripped = [strip_prompt_wrappers(str(p), lowercase=False) for p in test_df["prompt"]]

    train_prompt_words = np.array([len(p.split()) for p in train_stripped], dtype=np.int64)
    test_prompt_words = np.array([len(p.split()) for p in test_stripped], dtype=np.int64)

    train_opt_words = np.array(
        [len(str(row[opt]).split()) for _, row in train_df.iterrows() for opt in OPTION_LETTERS],
        dtype=np.int64,
    )
    test_opt_words = np.array(
        [len(str(row[opt]).split()) for _, row in test_df.iterrows() for opt in OPTION_LETTERS],
        dtype=np.int64,
    )

    train_hyps = [
        f"{p} {str(row[opt]).strip()}"
        for p, (_, row) in zip(train_stripped, train_df.iterrows(), strict=True)
        for opt in OPTION_LETTERS
    ]
    test_hyps = [
        f"{p} {str(row[opt]).strip()}"
        for p, (_, row) in zip(test_stripped, test_df.iterrows(), strict=True)
        for opt in OPTION_LETTERS
    ]
    train_hyp_words = np.array([len(h.split()) for h in train_hyps], dtype=np.int64)
    test_hyp_words = np.array([len(h.split()) for h in test_hyps], dtype=np.int64)

    tok_lengths: dict[str, Any] = {}
    if tokenizer is not None:
        train_tok = np.array(
            [len(ids) for ids in tokenizer(train_hyps, truncation=False, padding=False)["input_ids"]],
            dtype=np.int64,
        )
        test_tok = np.array(
            [len(ids) for ids in tokenizer(test_hyps, truncation=False, padding=False)["input_ids"]],
            dtype=np.int64,
        )
        tok_lengths = {
            "train_hyp_tokens": train_tok,
            "test_hyp_tokens": test_tok,
            "train_hyp_token_summary": _percentile_summary(train_tok),
            "test_hyp_token_summary": _percentile_summary(test_tok),
        }

    return {
        "train_shape": train_df.shape,
        "test_shape": test_df.shape,
        "train_columns": list(train_df.columns),
        "test_columns": list(test_df.columns),
        "train_missing": {str(k): int(v) for k, v in train_df.isnull().sum().items()},
        "test_missing": {str(k): int(v) for k, v in test_df.isnull().sum().items()},
        "train_raw_unique_prompts": int(train_df["prompt"].nunique()),
        "train_stripped_unique_prompts": len({p.lower() for p in train_stripped}),
        "test_raw_unique_prompts": int(test_df["prompt"].nunique()),
        "test_stripped_unique_prompts": len({p.lower() for p in test_stripped}),
        "train_prompt_words": train_prompt_words,
        "test_prompt_words": test_prompt_words,
        "train_opt_words": train_opt_words,
        "test_opt_words": test_opt_words,
        "train_hyp_words": train_hyp_words,
        "test_hyp_words": test_hyp_words,
        "train_prompt_word_summary": _percentile_summary(train_prompt_words),
        "test_prompt_word_summary": _percentile_summary(test_prompt_words),
        "train_hyp_word_summary": _percentile_summary(train_hyp_words),
        "test_hyp_word_summary": _percentile_summary(test_hyp_words),
        **tok_lengths,
    }


def audit_prompt_wrappers(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, Any]:
    """Measure synthetic prefix/suffix frequencies and check for unseen wrappers in test.csv."""
    rows: list[dict[str, Any]] = []
    train_prompts = [str(p).strip() for p in train_df["prompt"]]
    test_prompts = [str(p).strip() for p in test_df["prompt"]]

    for kind, patterns in (("prefix", PROMPT_PREFIX_PATTERNS), ("suffix", PROMPT_SUFFIX_PATTERNS)):
        for pat in patterns:
            rx = re.compile(pat, flags=re.IGNORECASE)
            tr_cnt = sum(1 for p in train_prompts if rx.search(p))
            te_cnt = sum(1 for p in test_prompts if rx.search(p))
            rows.append(
                {
                    "kind": kind,
                    "pattern": pat,
                    "label": pat.replace(r"\s*", "").replace("^", "").replace("$", "").replace(r"\?", "?").replace(r"\.?", ""),
                    "train_count": tr_cnt,
                    "train_pct": round(100.0 * tr_cnt / max(1, len(train_prompts)), 2),
                    "test_count": te_cnt,
                    "test_pct": round(100.0 * te_cnt / max(1, len(test_prompts)), 2),
                }
            )

    train_stripped = [strip_prompt_wrappers(p, lowercase=False) for p in train_prompts]
    test_stripped = [strip_prompt_wrappers(p, lowercase=False) for p in test_prompts]

    colon_prefix_rx = re.compile(r"^[A-Za-z][A-Za-z\s]{2,45}:\s+")
    train_residual_colons = [p for p in train_stripped if colon_prefix_rx.match(p)]
    test_residual_colons = [p for p in test_stripped if colon_prefix_rx.match(p)]

    return {
        "wrapper_table": pd.DataFrame(rows),
        "train_modified_count": sum(
            1 for raw, clean in zip(train_prompts, train_stripped, strict=True) if raw != clean
        ),
        "test_modified_count": sum(
            1 for raw, clean in zip(test_prompts, test_stripped, strict=True) if raw != clean
        ),
        "train_residual_colon_count": len(train_residual_colons),
        "test_residual_colon_count": len(test_residual_colons),
        "test_residual_samples": test_residual_colons[:5],
    }


def audit_clusters_and_overlap(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    jaccard_threshold: float = 0.70,
) -> dict[str, Any]:
    """Analyze canonical cluster sizes, train-test Jaccard overlap, and option slot permutations."""
    train_qs = [MCQQuestion.from_record(row.to_dict(), idx=i) for i, (_, row) in enumerate(train_df.iterrows())]
    test_qs = [MCQQuestion.from_record(row.to_dict(), idx=i) for i, (_, row) in enumerate(test_df.iterrows())]

    clustered_train, cluster_summary = assign_canonical_clusters(
        train_qs, jaccard_threshold=jaccard_threshold
    )
    cluster_counts = Counter(q.canonical_id for q in clustered_train if q.canonical_id is not None)
    cluster_sizes = np.array(list(cluster_counts.values()), dtype=np.int64)

    train_sigs = [canonical_signature_tokens(q) for q in train_qs]
    test_sigs = [canonical_signature_tokens(q) for q in test_qs]

    train_opt_tuples = [tuple(q.options[o].strip().lower() for o in OPTION_LETTERS) for q in train_qs]
    train_opt_sets: dict[frozenset[str], list[tuple[str, ...]]] = {}
    for opt_tup in train_opt_tuples:
        train_opt_sets.setdefault(frozenset(opt_tup), []).append(opt_tup)

    best_jaccards: list[float] = []
    slot_statuses: list[str] = []
    for t_q, t_sig in zip(test_qs, test_sigs, strict=True):
        best_j = 0.0
        for tr_sig in train_sigs:
            u = len(t_sig | tr_sig)
            if u > 0:
                j = len(t_sig & tr_sig) / u
                if j > best_j:
                    best_j = j
        best_jaccards.append(best_j)

        t_tup = tuple(t_q.options[o].strip().lower() for o in OPTION_LETTERS)
        t_set = frozenset(t_tup)
        if t_set in train_opt_sets:
            if any(t_tup == tr_tup for tr_tup in train_opt_sets[t_set]):
                slot_statuses.append("same_order")
            else:
                slot_statuses.append("permuted_slots")
        else:
            slot_statuses.append("synonym_perturbed")

    status_counts = Counter(slot_statuses)
    exact_opt_count = status_counts["same_order"] + status_counts["permuted_slots"]

    return {
        "cluster_summary": cluster_summary,
        "num_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "cluster_size_dist": dict(sorted(Counter(cluster_sizes.tolist()).items())),
        "test_best_jaccards": np.array(best_jaccards, dtype=np.float64),
        "exact_option_set_count": exact_opt_count,
        "synonym_perturbed_count": status_counts["synonym_perturbed"],
        "slot_status_counts": dict(status_counts),
    }


def audit_label_skew_and_length(train_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate A-E label skew via chi-square test and compare option word lengths."""
    counts = train_df["answer"].astype(str).str.strip().str.upper().value_counts()
    ordered_counts = [int(counts.get(opt, 0)) for opt in OPTION_LETTERS]
    chi2_stat, p_val = chisquare(ordered_counts)

    correct_lens: list[int] = []
    distractor_mean_lens: list[float] = []
    longest_is_correct = 0
    for _, row in train_df.iterrows():
        ans = str(row["answer"]).strip().upper()
        lens: dict[str, int] = {str(opt): len(str(row[opt]).split()) for opt in OPTION_LETTERS}
        c_len = lens[ans]
        d_lens = [lens[opt] for opt in OPTION_LETTERS if opt != ans]
        correct_lens.append(c_len)
        distractor_mean_lens.append(float(np.mean(d_lens)))
        if c_len == max(lens.values()):
            longest_is_correct += 1

    return {
        "label_counts": dict(zip(OPTION_LETTERS, ordered_counts, strict=True)),
        "chi2_stat": float(chi2_stat),
        "chi2_pvalue": float(p_val),
        "correct_word_lengths": np.array(correct_lens, dtype=np.float64),
        "distractor_mean_word_lengths": np.array(distractor_mean_lens, dtype=np.float64),
        "longest_option_accuracy": round(longest_is_correct / max(1, len(train_df)), 4),
    }


def analyze_near_duplicate_options(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute intra-question min word-diff and max Jaccard across closest option pairs."""
    train_min_diffs: list[int] = []
    train_max_jaccards: list[float] = []

    for _, row in train_df.iterrows():
        ans = str(row["answer"]).strip().upper()
        toks: dict[str, set[str]] = {
            str(opt): set(tokenize_lexical(str(row[opt]))) for opt in OPTION_LETTERS
        }
        c_toks = toks[ans]
        diffs: list[int] = []
        jacs: list[float] = []
        for opt in OPTION_LETTERS:
            if opt == ans:
                continue
            d_toks = toks[opt]
            diffs.append(len(c_toks ^ d_toks))
            u = len(c_toks | d_toks)
            jacs.append(len(c_toks & d_toks) / u if u > 0 else 0.0)
        train_min_diffs.append(min(diffs))
        train_max_jaccards.append(max(jacs))

    test_top1_diffs: list[int] = []
    test_top2_diffs: list[int] = []
    test_top1_jacs: list[float] = []
    test_top2_jacs: list[float] = []

    for _, row in test_df.iterrows():
        toks_list = [set(tokenize_lexical(str(row[opt]))) for opt in OPTION_LETTERS]
        pair_diffs: list[int] = []
        pair_jacs: list[float] = []
        for i in range(len(OPTION_LETTERS)):
            for j in range(i + 1, len(OPTION_LETTERS)):
                ti, tj = toks_list[i], toks_list[j]
                pair_diffs.append(len(ti ^ tj))
                u = len(ti | tj)
                pair_jacs.append(len(ti & tj) / u if u > 0 else 0.0)
        pair_diffs.sort()
        pair_jacs.sort(reverse=True)
        test_top1_diffs.append(pair_diffs[0])
        test_top2_diffs.append(pair_diffs[1])
        test_top1_jacs.append(pair_jacs[0])
        test_top2_jacs.append(pair_jacs[1])

    tr_diff_arr = np.array(train_min_diffs, dtype=np.int64)
    tr_jac_arr = np.array(train_max_jaccards, dtype=np.float64)
    te1_diff_arr = np.array(test_top1_diffs, dtype=np.int64)
    te2_diff_arr = np.array(test_top2_diffs, dtype=np.int64)

    return {
        "train_min_word_diff": tr_diff_arr,
        "train_max_jaccard": tr_jac_arr,
        "train_pct_le_5_words": round(100.0 * float(np.mean(tr_diff_arr <= 5)), 2),
        "train_pct_2_to_5_words": round(
            100.0 * float(np.mean((tr_diff_arr >= 2) & (tr_diff_arr <= 5))), 2
        ),
        "test_top1_min_word_diff": te1_diff_arr,
        "test_top2_min_word_diff": te2_diff_arr,
        "test_top1_max_jaccard": np.array(test_top1_jacs, dtype=np.float64),
        "test_top2_max_jaccard": np.array(test_top2_jacs, dtype=np.float64),
        "test_top1_pct_le_5_words": round(100.0 * float(np.mean(te1_diff_arr <= 5)), 2),
    }


def audit_unicode_and_unk_artifacts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Audit whitespace, HTML/option-prefix artifacts, non-ASCII chars, and DeBERTa [UNK] triggers."""
    text_cols = ["prompt", *OPTION_LETTERS]

    def _scan_split(df: pd.DataFrame) -> dict[str, Any]:
        ws_issues = 0
        control_ws = 0
        html_hits = 0
        opt_prefix_hits = 0
        non_breaking_hyphens = 0
        non_ascii_counts: Counter[str] = Counter()
        unk_field_count = 0
        unk_samples: list[dict[str, Any]] = []
        unk_id = getattr(tokenizer, "unk_token_id", None) if tokenizer is not None else None

        for _, row in df.iterrows():
            for col in text_cols:
                val = str(row[col])
                if val != " ".join(val.strip().split()):
                    ws_issues += 1
                if "\n" in val or "\r" in val or "\t" in val:
                    control_ws += 1
                if re.search(r"<[a-zA-Z/][^>]*>|&[a-z]+;", val):
                    html_hits += 1
                if col in OPTION_LETTERS and re.match(
                    r"^\s*(?:[A-Ea-e][.)]|\([A-Ea-e]\)|\d+[.)])\s+", val
                ):
                    opt_prefix_hits += 1
                non_breaking_hyphens += val.count("\u2011")
                for ch in val:
                    if ord(ch) >= 128:
                        non_ascii_counts[ch] += 1
                if tokenizer is not None and unk_id is not None:
                    ids = tokenizer.encode(val, add_special_tokens=False)
                    if unk_id in ids:
                        unk_field_count += 1
                        if len(unk_samples) < 5:
                            unk_samples.append({"id": str(row.get("id", "")), "col": col, "text": val})

        return {
            "whitespace_issues": ws_issues,
            "newline_or_tab_fields": control_ws,
            "html_artifact_fields": html_hits,
            "option_prefix_fields": opt_prefix_hits,
            "u2011_non_breaking_hyphen_count": non_breaking_hyphens,
            "distinct_non_ascii_chars": len(non_ascii_counts),
            "top_non_ascii": {f"U+{ord(k):04X}": v for k, v in non_ascii_counts.most_common(10)},
            "tokenizer_unk_field_count": unk_field_count,
            "tokenizer_unk_samples": unk_samples,
        }

    return {
        "train": _scan_split(train_df),
        "test": _scan_split(test_df),
    }


def audit_duplicates_and_cluster_imbalance(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    jaccard_threshold: float = 0.70,
) -> dict[str, Any]:
    """Audit raw vs clean duplicates, cluster-vs-row label skew, and test cluster coverage."""
    train_qs = [
        MCQQuestion.from_record(row.to_dict(), idx=i)
        for i, (_, row) in enumerate(train_df.iterrows())
    ]
    test_qs = [
        MCQQuestion.from_record(row.to_dict(), idx=i)
        for i, (_, row) in enumerate(test_df.iterrows())
    ]

    clustered_tr, cluster_summary = assign_canonical_clusters(
        train_qs, jaccard_threshold=jaccard_threshold
    )
    reps = select_canonical_representatives(clustered_tr)

    by_cid: dict[str, list[MCQQuestion]] = defaultdict(list)
    for q in clustered_tr:
        assert q.canonical_id is not None
        by_cid[q.canonical_id].append(q)

    def _clean_key(q: MCQQuestion) -> tuple[str, ...]:
        return (
            strip_prompt_wrappers(q.prompt, lowercase=True),
            *(q.options[o].strip().lower() for o in OPTION_LETTERS),
        )

    train_unique_clean_realizations = len({_clean_key(q) for q in train_qs})
    test_unique_clean_realizations = len({_clean_key(q) for q in test_qs})

    row_counts = Counter(q.answer for q in clustered_tr if q.answer is not None)
    cluster_counts = Counter(q.answer for q in reps if q.answer is not None)
    row_ordered = [int(row_counts.get(o, 0)) for o in OPTION_LETTERS]
    cluster_ordered = [int(cluster_counts.get(o, 0)) for o in OPTION_LETTERS]

    row_chi2, row_p = chisquare(row_ordered)
    cluster_chi2, cluster_p = chisquare(cluster_ordered)

    mean_size_by_answer: dict[str, float] = {}
    for opt in OPTION_LETTERS:
        sizes = [len(by_cid[q.canonical_id]) for q in reps if q.answer == opt and q.canonical_id]
        mean_size_by_answer[opt] = round(float(np.mean(sizes)), 2) if sizes else 0.0

    # Test coverage over train canonical clusters
    rep_sigs = [(q.canonical_id or "", canonical_signature_tokens(q)) for q in reps]
    test_cluster_hits: Counter[str] = Counter()
    test_min_best_j = 1.0
    for tq in test_qs:
        tsig = canonical_signature_tokens(tq)
        best_cid = ""
        best_j = -1.0
        for cid, rsig in rep_sigs:
            u = len(tsig | rsig)
            jac = len(tsig & rsig) / u if u > 0 else 0.0
            if jac > best_j:
                best_j = jac
                best_cid = cid
        test_cluster_hits[best_cid] += 1
        test_min_best_j = min(test_min_best_j, best_j)

    within_multi_prompt = sum(
        1
        for qs in by_cid.values()
        if len({strip_prompt_wrappers(q.prompt, lowercase=True) for q in qs}) > 1
    )
    within_multi_opts = sum(
        1
        for qs in by_cid.values()
        if len({tuple(q.options[o].strip() for o in OPTION_LETTERS) for q in qs}) > 1
    )

    return {
        "train_exact_row_duplicates": int(train_df.duplicated(subset=["prompt", *OPTION_LETTERS]).sum()),
        "test_exact_row_duplicates": int(test_df.duplicated(subset=["prompt", *OPTION_LETTERS]).sum()),
        "train_unique_clean_realizations": train_unique_clean_realizations,
        "test_unique_clean_realizations": test_unique_clean_realizations,
        "cluster_summary": cluster_summary,
        "within_cluster_multi_prompt_count": within_multi_prompt,
        "within_cluster_multi_option_count": within_multi_opts,
        "row_label_counts": dict(zip(OPTION_LETTERS, row_ordered, strict=True)),
        "row_label_chi2": float(row_chi2),
        "row_label_pvalue": float(row_p),
        "cluster_label_counts": dict(zip(OPTION_LETTERS, cluster_ordered, strict=True)),
        "cluster_label_chi2": float(cluster_chi2),
        "cluster_label_pvalue": float(cluster_p),
        "mean_cluster_size_by_answer": mean_size_by_answer,
        "test_covered_train_clusters": len(test_cluster_hits),
        "test_min_best_jaccard_to_canonical": round(float(test_min_best_j), 4),
        "test_rows_per_cluster_dist": dict(sorted(Counter(test_cluster_hits.values()).items())),
    }


def audit_surface_and_synonym_shifts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Quantify wrapper-rate shift, trailing period inconsistencies, and within-cluster word swaps."""
    prefix_rxs = [re.compile(p, flags=re.IGNORECASE) for p in PROMPT_PREFIX_PATTERNS]
    suffix_rxs = [re.compile(p, flags=re.IGNORECASE) for p in PROMPT_SUFFIX_PATTERNS]

    def _wrapper_breakdown(df: pd.DataFrame) -> dict[str, float]:
        n = max(1, len(df))
        has_p = 0
        has_s = 0
        both = 0
        unwrapped = 0
        for raw_p in df["prompt"]:
            txt = str(raw_p).strip()
            p_hit = any(rx.search(txt) for rx in prefix_rxs)
            s_hit = any(rx.search(txt) for rx in suffix_rxs)
            if p_hit:
                has_p += 1
            if s_hit:
                has_s += 1
            if p_hit and s_hit:
                both += 1
            if not p_hit and not s_hit:
                unwrapped += 1
        return {
            "total": float(len(df)),
            "has_prefix": float(has_p),
            "has_suffix": float(has_s),
            "both_prefix_and_suffix": float(both),
            "unwrapped": float(unwrapped),
            "wrapped_pct": round(100.0 * (len(df) - unwrapped) / n, 2),
        }

    train_qs = [
        MCQQuestion.from_record(row.to_dict(), idx=i)
        for i, (_, row) in enumerate(train_df.iterrows())
    ]
    clustered_tr, _ = assign_canonical_clusters(train_qs)
    by_cid: dict[str, list[MCQQuestion]] = defaultdict(list)
    for q in clustered_tr:
        assert q.canonical_id is not None
        by_cid[q.canonical_id].append(q)

    swap_pairs: Counter[tuple[str, str]] = Counter()
    for qs in by_cid.values():
        base = qs[0]
        base_fields = [
            strip_prompt_wrappers(base.prompt, lowercase=False),
            *(base.options[o] for o in OPTION_LETTERS),
        ]
        for q in qs[1:]:
            cur_fields = [
                strip_prompt_wrappers(q.prompt, lowercase=False),
                *(q.options[o] for o in OPTION_LETTERS),
            ]
            for a, b in zip(base_fields, cur_fields, strict=True):
                if a == b:
                    continue
                wa, wb = a.split(), b.split()
                if len(wa) == len(wb):
                    for tok_a, tok_b in zip(wa, wb, strict=True):
                        if tok_a != tok_b:
                            pair = (tok_a.strip(".,?:;").lower(), tok_b.strip(".,?:;").lower())
                            swap_pairs[pair] += 1

    def _mixed_period_count(df: pd.DataFrame) -> int:
        return sum(
            1
            for _, row in df.iterrows()
            if 0 < sum(str(row[o]).strip().endswith(".") for o in OPTION_LETTERS) < 5
        )

    return {
        "train_wrapper_breakdown": _wrapper_breakdown(train_df),
        "test_wrapper_breakdown": _wrapper_breakdown(test_df),
        "train_mixed_trailing_period_questions": _mixed_period_count(train_df),
        "test_mixed_trailing_period_questions": _mixed_period_count(test_df),
        "top_within_cluster_word_swaps": [
            {"from": a, "to": b, "count": cnt} for (a, b), cnt in swap_pairs.most_common(15)
        ],
    }
