"""Unsupervised canonical paraphrase consensus across equivalent MCQ variants."""

from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

from mcq_rag.ingestion.dataset import assign_canonical_clusters
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion, OptionLetter

_CONTRAST_TOKENS = frozenset(
    {
        "not",
        "no",
        "non",
        "never",
        "neither",
        "both",
        "only",
        "all",
        "some",
        "similar",
        "dissimilar",
        "same",
        "different",
        "increases",
        "increase",
        "decreases",
        "decrease",
        "reduces",
        "reduce",
        "enhances",
        "enhance",
        "eliminates",
        "eliminate",
        "active",
        "passive",
        "independent",
        "dependent",
    }
)


def _polarity_aware_similarity(src_txt: str, ref_txt: str) -> float:
    if src_txt == ref_txt:
        return 2.0
    char_sim = SequenceMatcher(None, src_txt, ref_txt).ratio()
    tok_s = set(re.findall(r"[a-z0-9]+", src_txt))
    tok_r = set(re.findall(r"[a-z0-9]+", ref_txt))
    union = tok_s | tok_r
    tok_sim = (len(tok_s & tok_r) / len(union)) if union else 0.0
    contrast_diff = len((tok_s & _CONTRAST_TOKENS) ^ (tok_r & _CONTRAST_TOKENS))
    return char_sim + 0.5 * tok_sim - 0.6 * contrast_diff


def _align_option_letters(
    source_q: MCQQuestion,
    reference_q: MCQQuestion,
    min_ratio: float = 0.55,
) -> dict[OptionLetter, OptionLetter]:
    """Map source option letters A..E onto reference option letters via optimal bipartite matching."""
    n = len(OPTION_LETTERS)
    sim_matrix = np.zeros((n, n), dtype=np.float64)
    for i, src_opt in enumerate(OPTION_LETTERS):
        src_txt = source_q.options[src_opt].strip().lower()
        for j, ref_opt in enumerate(OPTION_LETTERS):
            ref_txt = reference_q.options[ref_opt].strip().lower()
            sim = _polarity_aware_similarity(src_txt, ref_txt)
            # Tiny deterministic tie-breaker preserving identical letter position under ties
            sim_matrix[i, j] = sim + (1e-4 if src_opt == ref_opt else 0.0)

    row_ind, col_ind = linear_sum_assignment(-sim_matrix)
    best_match = {
        OPTION_LETTERS[i]: OPTION_LETTERS[j]
        for i, j in zip(row_ind.tolist(), col_ind.tolist(), strict=True)
    }
    avg_sim = float(np.mean([sim_matrix[i, j] for i, j in zip(row_ind, col_ind, strict=True)]))
    if avg_sim < min_ratio:
        return {opt: opt for opt in OPTION_LETTERS}
    return best_match


def apply_canonical_cluster_consensus(
    questions: list[MCQQuestion],
    top3_by_qid: dict[str, str],
    *,
    top1_only: bool = True,
) -> tuple[dict[str, str], dict[str, int]]:
    """Aggregate paraphrase predictions inside each canonical cluster without ground-truth labels.

    Assigns clusters via unsupervised token similarity over the batch itself, deduplicates identical
    `(clean_prompt, options)` repeats so one wording never dominates by frequency alone, aligns
    options via polarity-aware bipartite matching, and updates only unambiguous Top-1 minority
    outliers when `top1_only=True` (preserving each variant's calibrated Rank-2/Rank-3 ordering).
    """
    if not questions:
        return dict(top3_by_qid), {"clusters": 0, "rows_updated": 0}

    clustered, _ = assign_canonical_clusters([q.model_copy(deep=True) for q in questions])
    by_cluster: dict[str, list[MCQQuestion]] = defaultdict(list)
    for q in clustered:
        by_cluster[q.canonical_id or q.question_id].append(q)

    updated = dict(top3_by_qid)
    rows_updated = 0
    valid_set = set(OPTION_LETTERS)

    def _valid_tokens(raw: str) -> list[OptionLetter]:
        out: list[OptionLetter] = []
        for tok in raw.split():
            if tok in valid_set:
                out.append(tok)
        return out

    for members in by_cluster.values():
        if len(members) < 2:
            continue
        unique_realizations: dict[tuple[str, tuple[str, ...]], MCQQuestion] = {}
        for m in members:
            sig = (
                (m.clean_prompt or m.prompt).strip().lower(),
                tuple(m.options[o].strip().lower() for o in OPTION_LETTERS),
            )
            if sig not in unique_realizations:
                unique_realizations[sig] = m

        distinct = list(unique_realizations.values())
        if len(distinct) < 2:
            continue

        ref_q = distinct[0]
        ref_top1_counts: dict[OptionLetter, int] = defaultdict(int)
        ref_rrf_scores: dict[OptionLetter, float] = {o: 0.0 for o in OPTION_LETTERS}

        for member in distinct:
            pred_str = top3_by_qid.get(member.question_id, "")
            toks = _valid_tokens(pred_str)
            if not toks:
                continue
            fwd_map = _align_option_letters(member, ref_q)
            ref_top1_counts[fwd_map[toks[0]]] += 1
            for rank, opt in enumerate(toks):
                ref_opt = fwd_map[opt]
                ref_rrf_scores[ref_opt] += 1.0 / (rank + 1.0)

        if not ref_top1_counts:
            continue

        total_votes = sum(ref_top1_counts.values())
        max_votes = max(ref_top1_counts.values())
        top_winners = [o for o, c in ref_top1_counts.items() if c == max_votes]
        has_strict_majority = len(top_winners) == 1 and max_votes >= 2 and max_votes > (total_votes / 2.0)

        for member in members:
            pred_str = top3_by_qid.get(member.question_id, "")
            orig_toks = _valid_tokens(pred_str)
            if len(orig_toks) < 3:
                continue
            fwd_map = _align_option_letters(member, ref_q)
            rev_map: dict[OptionLetter, OptionLetter] = {v: k for k, v in fwd_map.items()}

            if top1_only:
                if not has_strict_majority:
                    continue
                winner_member = rev_map[top_winners[0]]
                if orig_toks[0] == winner_member:
                    continue
                promoted = [winner_member] + [o for o in orig_toks if o != winner_member]
                for o in OPTION_LETTERS:
                    if o not in promoted:
                        promoted.append(o)
                    if len(promoted) == 3:
                        break
                new_str = " ".join(promoted[:3])
            else:
                local_scores: dict[OptionLetter, float] = {
                    opt: ref_rrf_scores[fwd_map[opt]] for opt in OPTION_LETTERS
                }
                if len(top_winners) == 1:
                    local_scores[rev_map[top_winners[0]]] += 10.0
                else:
                    local_scores[orig_toks[0]] += 10.0
                ranked = sorted(
                    OPTION_LETTERS,
                    key=lambda o: (
                        -local_scores[o],
                        orig_toks.index(o) if o in orig_toks else 99,
                        o,
                    ),
                )[:3]
                new_str = " ".join(ranked)

            if new_str != pred_str:
                updated[member.question_id] = new_str
                rows_updated += 1

    return updated, {"clusters": len(by_cluster), "rows_updated": rows_updated}
