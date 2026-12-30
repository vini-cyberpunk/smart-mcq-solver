"""Strictly nested 5-fold calibration (L-BFGS-B) and constrained log-linear simplex ensembling."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from mcq_rag.ingestion.dataset import (
    assign_canonical_clusters,
    assign_grouped_folds,
    load_mcq_csv,
    select_canonical_representatives,
)
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.submission import load_expected_submission_ids
from mcq_rag.training.cv_pipeline import write_validated_submission, z_normalize_logits

DEFAULT_FAMILIES: tuple[str, ...] = (
    "deberta_lg",
    "gemma4_e4b",
    "qwen3_14b",
    "phi4_14b",
)

PRESET_FAMILIES: dict[str, tuple[str, ...]] = {
    "2family": ("deberta_lg", "gemma4_e4b"),
    "3family": ("deberta_lg", "qwen3_14b", "phi4_14b"),
    "4family": DEFAULT_FAMILIES,
}


def compute_multiclass_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute NLL, Top-1 accuracy, Top-3 recall, and MAP@3 for 5-way logits."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if arr.ndim != 2 or arr.shape[1] != len(OPTION_LETTERS):
        raise ValueError(f"Expected logits shape (N, 5), got {arr.shape}")
    if y.shape != (arr.shape[0],):
        raise ValueError(f"Labels shape {y.shape} does not match logits rows {arr.shape[0]}")

    lsm = log_softmax(arr, axis=1)
    nll = float(-np.mean(lsm[np.arange(len(y)), y]))
    order = np.argsort(-arr, axis=1)
    top1 = float(np.mean(order[:, 0] == y))
    top3_hits = 0
    map3_sum = 0.0
    for i, yi in enumerate(y):
        top3 = list(order[i, :3])
        if yi in top3:
            top3_hits += 1
            map3_sum += 1.0 / float(top3.index(yi) + 1)
    n = float(len(y))
    return {
        "num_samples": n,
        "nll": nll,
        "top1": top1,
        "top3_recall": float(top3_hits) / n,
        "map3": map3_sum / n,
    }


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    log_temp_bounds: tuple[float, float] = (-3.0, 4.0),
) -> tuple[float, float]:
    """Fit scalar temperature T > 0 via L-BFGS-B with exact analytical gradient in float64."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if arr.shape[0] == 0:
        raise ValueError("Cannot fit temperature on empty sample array.")

    n_rows = arr.shape[0]
    one_hot = np.zeros_like(arr, dtype=np.float64)
    one_hot[np.arange(n_rows), y] = 1.0

    def _nll_and_grad(log_temp: np.ndarray) -> tuple[float, np.ndarray]:
        t = float(np.exp(log_temp[0]))
        scaled = arr / t
        lsm = log_softmax(scaled, axis=1)
        nll = float(-np.mean(lsm[np.arange(n_rows), y]))
        probs = np.exp(lsm)
        grad = float(np.sum((one_hot - probs) * scaled) / float(n_rows))
        return nll, np.array([grad], dtype=np.float64)

    res = minimize(
        _nll_and_grad,
        x0=np.array([0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[log_temp_bounds],
    )
    t_opt = float(np.exp(res.x[0]))
    cal_nll = float(res.fun)
    return t_opt, cal_nll


def optimize_log_linear_weights(
    log_probs_stack: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Optimize simplex weights w (w >= 0, sum(w) == 1) minimizing log-linear mixture NLL."""
    stack = np.asarray(log_probs_stack, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if stack.ndim != 3:
        raise ValueError(f"Expected log_probs_stack shape (M, N, 5), got {stack.shape}")
    m_models, n_rows, _ = stack.shape
    if m_models == 1:
        return np.array([1.0], dtype=np.float64)

    def _loss(weights: np.ndarray) -> float:
        mixed = np.tensordot(weights, stack, axes=(0, 0))
        lsm = log_softmax(mixed, axis=1)
        return float(-np.mean(lsm[np.arange(n_rows), y]))

    init_w = np.full(m_models, 1.0 / float(m_models), dtype=np.float64)
    res = minimize(
        _loss,
        x0=init_w,
        bounds=[(0.0, 1.0)] * m_models,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        method="SLSQP",
    )
    weights = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    total = float(np.sum(weights))
    if total <= 0.0:
        return init_w
    return weights / total


def pairwise_top1_agreement(logits_by_model: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute pairwise Top-1 prediction agreement across candidate models."""
    preds = {name: np.argmax(arr, axis=1) for name, arr in logits_by_model.items()}
    names = list(preds.keys())
    matrix: dict[str, dict[str, float]] = {}
    for a in names:
        matrix[a] = {b: float(np.mean(preds[a] == preds[b])) for b in names}
    return matrix


def _normalize_if_requested(arr: np.ndarray, *, enabled: bool) -> np.ndarray:
    raw = np.asarray(arr, dtype=np.float64)
    if not enabled:
        return raw
    return np.asarray(z_normalize_logits(raw), dtype=np.float64)


def run_nested_5fold_ensemble(
    oof_by_model: Mapping[str, np.ndarray],
    test_by_model: Mapping[str, np.ndarray],
    labels: np.ndarray,
    fold_ids: np.ndarray,
    *,
    z_normalize: bool = True,
) -> dict[str, Any]:
    """Perform leak-free nested 5-fold calibration + log-linear simplex ensembling."""
    model_names = list(oof_by_model.keys())
    if not model_names:
        raise ValueError("oof_by_model must contain at least one model")
    y = np.asarray(labels, dtype=int)
    folds = np.asarray(fold_ids, dtype=int)
    unique_folds = sorted(int(f) for f in np.unique(folds))
    if len(unique_folds) < 2:
        raise ValueError("Nested CV requires at least 2 distinct folds.")

    norm_oof = {
        name: _normalize_if_requested(oof_by_model[name], enabled=z_normalize)
        for name in model_names
    }
    norm_test = {
        name: _normalize_if_requested(test_by_model[name], enabled=z_normalize)
        for name in model_names
    }

    n_train = len(y)
    n_test = next(iter(norm_test.values())).shape[0]
    nested_oof_logits = np.zeros((n_train, len(OPTION_LETTERS)), dtype=np.float64)
    ensemble_test_logits = np.zeros((n_test, len(OPTION_LETTERS)), dtype=np.float64)
    fold_weights: list[list[float]] = []
    fold_temps: list[list[float]] = []
    fold_reports: list[dict[str, Any]] = []

    for f in unique_folds:
        tr_mask = folds != f
        va_mask = folds == f
        tr_lps: list[np.ndarray] = []
        va_lps: list[np.ndarray] = []
        ts_lps: list[np.ndarray] = []
        temps_f: list[float] = []

        for name in model_names:
            t_opt, _ = fit_temperature(norm_oof[name][tr_mask], y[tr_mask])
            temps_f.append(t_opt)
            tr_lps.append(log_softmax(norm_oof[name][tr_mask] / t_opt, axis=1))
            va_lps.append(log_softmax(norm_oof[name][va_mask] / t_opt, axis=1))
            ts_lps.append(log_softmax(norm_test[name] / t_opt, axis=1))

        tr_stack = np.stack(tr_lps, axis=0)
        va_stack = np.stack(va_lps, axis=0)
        ts_stack = np.stack(ts_lps, axis=0)

        w_f = optimize_log_linear_weights(tr_stack, y[tr_mask])
        va_mix = np.tensordot(w_f, va_stack, axes=(0, 0))
        ts_mix = np.tensordot(w_f, ts_stack, axes=(0, 0))

        nested_oof_logits[va_mask] = va_mix
        ensemble_test_logits += ts_mix / float(len(unique_folds))
        fold_weights.append([float(v) for v in w_f])
        fold_temps.append(temps_f)
        fold_reports.append(
            {
                "fold": f,
                "val_metrics": compute_multiclass_metrics(va_mix, y[va_mask]),
                "weights": {m: round(float(w_f[i]), 6) for i, m in enumerate(model_names)},
                "temperatures": {m: round(float(temps_f[i]), 6) for i, m in enumerate(model_names)},
            }
        )

    overall = compute_multiclass_metrics(nested_oof_logits, y)
    weights_arr = np.asarray(fold_weights, dtype=np.float64)
    temps_arr = np.asarray(fold_temps, dtype=np.float64)
    return {
        "model_names": model_names,
        "z_normalize": z_normalize,
        "overall": overall,
        "mean_weights": {m: float(weights_arr[:, i].mean()) for i, m in enumerate(model_names)},
        "std_weights": {m: float(weights_arr[:, i].std()) for i, m in enumerate(model_names)},
        "mean_temperatures": {m: float(temps_arr[:, i].mean()) for i, m in enumerate(model_names)},
        "fold_weights": weights_arr,
        "fold_temps": temps_arr,
        "folds": fold_reports,
        "oof_logits": nested_oof_logits,
        "test_logits": ensemble_test_logits,
    }


def load_v4_model_logits(
    v4_dir: Path,
    rep_questions: Sequence[MCQQuestion],
) -> dict[str, dict[str, np.ndarray]]:
    """Load canonical (200, 5) OOF and (500, 5) test arrays for all saved v4 models."""
    rep_qids = [q.question_id for q in rep_questions]
    loaded: dict[str, dict[str, np.ndarray]] = {}

    def _load_comatch(key: str, subdir: str) -> None:
        base = v4_dir / "artifacts" / "models" / subdir
        oo_path = base / "oof_logits.npz"
        tm_path = base / "test_logits_mean.npz"
        if not (oo_path.is_file() and tm_path.is_file()):
            return
        oo = np.load(oo_path)
        tm = np.load(tm_path)
        qid_to_idx = {str(x): i for i, x in enumerate(oo["ids"])}
        idx = [qid_to_idx[qid] for qid in rep_qids]
        entry: dict[str, np.ndarray] = {
            "oof": np.asarray(oo["logits"][idx], dtype=np.float64),
            "test": np.asarray(tm["logits"], dtype=np.float64),
        }
        zs_path = base / "zeroshot_train.npz"
        if zs_path.is_file():
            zs = np.load(zs_path)
            entry["zeroshot_oof"] = np.asarray(zs["logits"][idx], dtype=np.float64)
        loaded[key] = entry

    _load_comatch("deberta_base", "comatch_deberta_v3_base_v4")
    _load_comatch("deberta_lg", "comatch_deberta_v3_large_v4")

    for key, subdir in [("qwen25_7b", "qwen25_7b_v4"), ("qwen25_14b", "qwen25_14b_v4")]:
        oof_p = v4_dir / "artifacts" / "models" / subdir / "canonical_oof_logits.npz"
        tst_p = v4_dir / "artifacts" / "models" / subdir / "test_logits.npz"
        if oof_p.is_file() and tst_p.is_file():
            oof_npz = np.load(oof_p)
            tst_npz = np.load(tst_p)
            for npz, label in ((oof_npz, "oof"), (tst_npz, "test")):
                for id_key in ("ids", "qids"):
                    if id_key in npz and label == "oof":
                        actual_ids = [str(x) for x in npz[id_key]]
                        if len(actual_ids) != len(rep_qids) or actual_ids != [str(x) for x in rep_qids]:
                            raise ValueError(f"OOF ID mismatch for model '{key}' in {oof_p}")
            oof_arr = np.asarray(oof_npz["logits"], dtype=np.float64)
            if oof_arr.shape[0] != len(rep_qids):
                raise ValueError(f"OOF row count mismatch for model '{key}': {oof_arr.shape[0]} != {len(rep_qids)}")
            loaded[key] = {
                "oof": oof_arr,
                "test": np.asarray(tst_npz["logits"], dtype=np.float64),
            }

    for key, fname, oof_k in [
        ("qwen25_7b_qlora", "qwen25_7b_qlora_v4_logits.npz", "canon_logits"),
        ("phi4_14b", "phi4_14b_v4_logits.npz", "canon_logits"),
        ("gemma4_e4b", "gemma4_e4b_v4_logits.npz", "oof_logits"),
        ("qwen3_14b", "qwen3_14b_v4_logits.npz", "oof_logits"),
    ]:
        p = v4_dir / fname
        if p.is_file():
            d = np.load(p)
            for id_key in ("ids", "qids"):
                if id_key in d:
                    actual_ids = [str(x) for x in d[id_key]]
                    if len(actual_ids) != len(rep_qids) or actual_ids != [str(x) for x in rep_qids]:
                        raise ValueError(f"OOF ID mismatch for model '{key}' in {p}")
            oof_arr = np.asarray(d[oof_k], dtype=np.float64)
            if oof_arr.shape[0] != len(rep_qids):
                raise ValueError(f"OOF row count mismatch for model '{key}': {oof_arr.shape[0]} != {len(rep_qids)}")
            loaded[key] = {
                "oof": oof_arr,
                "test": np.asarray(d["test_logits"], dtype=np.float64),
            }

    return loaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-dir", type=Path, default=Path("artifacts/experiments/v4_logits"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/raw/test.csv"))
    parser.add_argument("--sample-sub", type=Path, default=Path("data/raw/sample_submission.csv"))
    parser.add_argument("--preset", choices=list(PRESET_FAMILIES.keys()), default="4family")
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated override of model keys inside v4_dir",
    )
    parser.add_argument("--no-z-norm", action="store_true", help="Disable per-row logit z-normalization")
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train_qs = load_mcq_csv(args.train_csv)
    test_qs = load_mcq_csv(args.test_csv)
    clustered, _ = assign_canonical_clusters(train_qs)
    reps = select_canonical_representatives(clustered)
    fold_map = assign_grouped_folds(clustered, n_splits=5, seed=42)

    labels = np.asarray([OPTION_LETTERS.index(q.answer) for q in reps if q.answer is not None], dtype=int)
    fold_ids = np.asarray([fold_map[str(q.canonical_id)] for q in reps], dtype=int)

    all_models = load_v4_model_logits(args.v4_dir, reps)
    selected = (
        tuple(m.strip() for m in args.models.split(",") if m.strip())
        if args.models
        else PRESET_FAMILIES[args.preset]
    )
    missing = [m for m in selected if m not in all_models]
    if missing:
        raise KeyError(f"Requested models not found in {args.v4_dir}: {missing}")

    use_z = not args.no_z_norm
    oof_sel = {m: all_models[m]["oof"] for m in selected}
    tst_sel = {m: all_models[m]["test"] for m in selected}

    standalone: dict[str, dict[str, float]] = {}
    for m in selected:
        norm_arr = _normalize_if_requested(oof_sel[m], enabled=use_z)
        raw_m = compute_multiclass_metrics(norm_arr, labels)
        t_all, cal_nll = fit_temperature(norm_arr, labels)
        standalone[m] = {
            "raw_nll": raw_m["nll"],
            "temperature": t_all,
            "calibrated_nll": cal_nll,
            "top1": raw_m["top1"],
            "top3_recall": raw_m["top3_recall"],
            "map3": raw_m["map3"],
        }

    agreement = pairwise_top1_agreement({m: _normalize_if_requested(oof_sel[m], enabled=use_z) for m in selected})
    nested = run_nested_5fold_ensemble(oof_sel, tst_sel, labels, fold_ids, z_normalize=use_z)

    summary = {
        "selected_models": list(selected),
        "z_normalize": use_z,
        "standalone": standalone,
        "pairwise_agreement": agreement,
        "nested_overall": nested["overall"],
        "mean_weights": nested["mean_weights"],
        "std_weights": nested["std_weights"],
        "mean_temperatures": nested["mean_temperatures"],
        "folds": nested["folds"],
    }
    print(json.dumps(summary, indent=2))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.output_csv is not None:
        expected_ids = load_expected_submission_ids(args.sample_sub) if args.sample_sub.is_file() else None
        write_validated_submission(
            [q.question_id for q in test_qs],
            nested["test_logits"],
            args.output_csv,
            expected_ids=expected_ids,
        )
        print(f"Wrote validated submission CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
