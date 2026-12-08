"""Dataset loading, canonical duplicate clustering, and leak-free grouped splits."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold

from mcq_rag.schemas import MCQQuestion
from mcq_rag.utils.logging import get_logger
from mcq_rag.utils.text import canonical_signature_tokens, strip_prompt_wrappers

logger = get_logger(__name__)


def load_mcq_csv(path: Path) -> list[MCQQuestion]:
    """Load and validate MCQ rows from a CSV file without modifying source files."""
    if not path.exists():
        raise FileNotFoundError(f"MCQ dataset not found: {path}")
    questions: list[MCQQuestion] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            q = MCQQuestion.from_record(row, idx=idx)
            q.clean_prompt = strip_prompt_wrappers(q.prompt, lowercase=False)
            questions.append(q)
    return questions


def _union_find_clusters(num_items: int, edges: list[tuple[int, int]]) -> list[int]:
    parent = list(range(num_items))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    return [find(i) for i in range(num_items)]


def assign_canonical_clusters(
    questions: list[MCQQuestion],
    jaccard_threshold: float = 0.70,
) -> tuple[list[MCQQuestion], dict[str, Any]]:
    """Group synthetically augmented variants into canonical question clusters.

    Rows sharing exact stripped lowercased prompts are grouped first, then near-duplicate
    synonym-perturbed variants are merged if their (prompt + options) token Jaccard
    similarity reaches `jaccard_threshold`.
    """
    if not questions:
        raise ValueError("Cannot cluster an empty question list.")

    by_stripped: dict[str, list[int]] = defaultdict(list)
    for idx, q in enumerate(questions):
        key = strip_prompt_wrappers(q.prompt, lowercase=True)
        by_stripped[key].append(idx)

    strip_keys = list(by_stripped.keys())
    rep_tokens = [canonical_signature_tokens(questions[by_stripped[k][0]]) for k in strip_keys]

    edges: list[tuple[int, int]] = []
    for i in range(len(strip_keys)):
        ti = rep_tokens[i]
        for j in range(i + 1, len(strip_keys)):
            tj = rep_tokens[j]
            union_len = len(ti | tj)
            if union_len > 0 and (len(ti & tj) / union_len) >= jaccard_threshold:
                edges.append((i, j))

    roots = _union_find_clusters(len(strip_keys), edges)
    grouped_indices: dict[int, list[int]] = defaultdict(list)
    for key_idx, root in enumerate(roots):
        grouped_indices[root].extend(by_stripped[strip_keys[key_idx]])

    def _sort_key(indices: list[int]) -> tuple[int, str]:
        first_id = questions[indices[0]].question_id
        return (0, f"{int(first_id):09d}") if first_id.isdigit() else (1, first_id)

    sorted_clusters = sorted(grouped_indices.values(), key=_sort_key)

    clustered = [q.model_copy() for q in questions]
    cluster_sizes: list[int] = []
    mixed_label_clusters = 0
    cluster_token_reps: list[set[str]] = []

    for c_idx, member_indices in enumerate(sorted_clusters):
        cid = f"C{c_idx:03d}"
        labels: set[str] = set()
        for m_idx in member_indices:
            clustered[m_idx].canonical_id = cid
            ans = clustered[m_idx].answer
            if ans is not None:
                labels.add(ans)
        if len(labels) > 1:
            mixed_label_clusters += 1
        cluster_sizes.append(len(member_indices))
        cluster_token_reps.append(canonical_signature_tokens(clustered[member_indices[0]]))

    max_inter_jaccard = 0.0
    for i in range(len(cluster_token_reps)):
        for j in range(i + 1, len(cluster_token_reps)):
            ti, tj = cluster_token_reps[i], cluster_token_reps[j]
            u = len(ti | tj)
            if u > 0:
                max_inter_jaccard = max(max_inter_jaccard, len(ti & tj) / u)

    sorted_sizes = sorted(cluster_sizes)
    summary = {
        "raw_rows": len(questions),
        "unique_raw_prompts": len({q.prompt for q in questions}),
        "unique_stripped_prompts": len(strip_keys),
        "canonical_clusters": len(sorted_clusters),
        "min_cluster_size": min(cluster_sizes),
        "median_cluster_size": sorted_sizes[len(sorted_sizes) // 2],
        "max_cluster_size": max(cluster_sizes),
        "mixed_label_clusters": mixed_label_clusters,
        "max_inter_cluster_jaccard": round(max_inter_jaccard, 4),
    }
    return clustered, summary


def select_canonical_representatives(questions: list[MCQQuestion]) -> list[MCQQuestion]:
    """Select one deterministic representative per canonical_id (preferring unwrapped prompt)."""
    by_cluster: dict[str, list[MCQQuestion]] = defaultdict(list)
    for q in questions:
        cid = q.canonical_id or q.question_id
        by_cluster[cid].append(q)

    reps: list[MCQQuestion] = []
    for cid in sorted(by_cluster):
        members = by_cluster[cid]
        # Prefer rows whose raw prompt equals its wrapper-stripped prompt
        unwrapped = [m for m in members if m.prompt.strip() == (m.clean_prompt or "").strip()]
        chosen = unwrapped[0] if unwrapped else members[0]
        reps.append(chosen.model_copy())
    return reps


def assign_grouped_folds(
    questions: list[MCQQuestion],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Assign each canonical_id to a deterministic StratifiedGroupKFold fold."""
    labeled = [q for q in questions if q.answer is not None and q.canonical_id is not None]
    if not labeled:
        raise ValueError("Questions must have answers and canonical_id assigned before splitting.")

    y = [q.answer for q in labeled]
    groups = [q.canonical_id for q in labeled]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    cid_to_fold: dict[str, int] = {}
    for fold, (_, val_idx) in enumerate(sgkf.split(labeled, y, groups)):
        for idx in val_idx:
            cid = labeled[idx].canonical_id
            assert cid is not None
            cid_to_fold[cid] = fold
    return cid_to_fold


def write_processed_splits(
    train_questions: list[MCQQuestion],
    test_questions: list[MCQQuestion] | None,
    output_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full dataset audit, cluster train questions, and write leak-free splits to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    clustered_train, train_audit = assign_canonical_clusters(train_questions)
    cid_to_fold = assign_grouped_folds(clustered_train, n_splits=n_splits, seed=seed)
    canonical_reps = select_canonical_representatives(clustered_train)

    # Fold 0 -> test_dev, Fold 1 -> val, Folds 2..(n_splits-1) -> train
    def _fold_to_split(fold: int) -> str:
        if fold == 0:
            return "test_dev"
        if fold == 1:
            return "val"
        return "train"

    canonical_records: list[dict[str, Any]] = []
    cluster_counts = Counter(q.canonical_id for q in clustered_train)
    for rep in canonical_reps:
        assert rep.canonical_id is not None
        fold = cid_to_fold[rep.canonical_id]
        canonical_records.append(
            {
                "canonical_id": rep.canonical_id,
                "question_id": rep.question_id,
                "prompt": rep.prompt,
                "clean_prompt": rep.clean_prompt,
                "A": rep.options["A"],
                "B": rep.options["B"],
                "C": rep.options["C"],
                "D": rep.options["D"],
                "E": rep.options["E"],
                "answer": rep.answer,
                "cluster_size": cluster_counts[rep.canonical_id],
                "fold": fold,
                "split": _fold_to_split(fold),
            }
        )

    canonical_path = output_dir / "canonical_questions.jsonl"
    with canonical_path.open("w", encoding="utf-8") as fh:
        for rec in canonical_records:
            fh.write(json.dumps(rec) + "\n")

    # Export grouped full CSVs (all augmented rows) & canonical CSVs
    split_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in clustered_train:
        assert q.canonical_id is not None
        fold = cid_to_fold[q.canonical_id]
        split_name = _fold_to_split(fold)
        split_rows[split_name].append(
            {
                "id": q.question_id,
                "canonical_id": q.canonical_id,
                "fold": fold,
                "prompt": q.prompt,
                "clean_prompt": q.clean_prompt,
                "A": q.options["A"],
                "B": q.options["B"],
                "C": q.options["C"],
                "D": q.options["D"],
                "E": q.options["E"],
                "answer": q.answer,
            }
        )

    fieldnames = [
        "id",
        "canonical_id",
        "fold",
        "prompt",
        "clean_prompt",
        "A",
        "B",
        "C",
        "D",
        "E",
        "answer",
    ]
    split_counts: dict[str, int] = {}
    for split_name, rows in split_rows.items():
        out_csv = output_dir / f"{split_name}_grouped.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        split_counts[split_name] = len(rows)

    test_audit: dict[str, Any] = {}
    if test_questions:
        rep_tokens = [(r.canonical_id, canonical_signature_tokens(r)) for r in canonical_reps]
        min_best_jaccard = 1.0
        matched_clusters: set[str] = set()
        for tq in test_questions:
            tt = canonical_signature_tokens(tq)
            best_cid = ""
            best_jac = -1.0
            for cid, rt in rep_tokens:
                u = len(tt | rt)
                jac = (len(tt & rt) / u) if u else 0.0
                if jac > best_jac:
                    best_jac = jac
                    best_cid = cid or ""
            min_best_jaccard = min(min_best_jaccard, best_jac)
            if best_jac >= 0.70:
                matched_clusters.add(best_cid)
        test_audit = {
            "test_rows": len(test_questions),
            "unique_raw_test_prompts": len({q.prompt for q in test_questions}),
            "unique_stripped_test_prompts": len(
                {strip_prompt_wrappers(q.prompt, lowercase=True) for q in test_questions}
            ),
            "matched_train_canonical_clusters": len(matched_clusters),
            "min_best_jaccard_to_train": round(min_best_jaccard, 4),
        }

    audit_report = {
        "seed": seed,
        "n_splits": n_splits,
        "train_audit": train_audit,
        "test_audit": test_audit,
        "grouped_full_split_rows": split_counts,
        "canonical_split_counts": dict(Counter(r["split"] for r in canonical_records)),
    }
    audit_path = output_dir / "audit_summary.json"
    audit_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    logger.info("Wrote canonical splits and audit summary to %s", output_dir)
    return audit_report


def load_canonical_questions(path: Path) -> list[tuple[MCQQuestion, int, str]]:
    """Load canonical questions along with (fold, split) metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Canonical questions file not found: {path}")
    loaded: list[tuple[MCQQuestion, int, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["id"] = rec["question_id"]
            q = MCQQuestion.from_record(rec)
            loaded.append((q, int(rec["fold"]), str(rec["split"])))
    return loaded
