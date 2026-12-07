"""Reproducible non-RAG baselines (Majority, TF-IDF Cosine, TF-IDF+LR leaked vs grouped, BiLSTM)."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from mcq_rag.evaluation.metrics import compute_mcq_metrics
from mcq_rag.ingestion.dataset import assign_canonical_clusters
from mcq_rag.schemas import OPTION_LETTERS, MCQPrediction, MCQQuestion, OptionLetter
from mcq_rag.utils.seeding import set_global_seed
from mcq_rag.utils.text import strip_prompt_wrappers

LABEL_TO_IDX: dict[OptionLetter, int] = {opt: idx for idx, opt in enumerate(OPTION_LETTERS)}
IDX_TO_LABEL: dict[int, OptionLetter] = {idx: opt for idx, opt in enumerate(OPTION_LETTERS)}


def _combined_text(q: MCQQuestion) -> str:
    clean_p = strip_prompt_wrappers(q.prompt, lowercase=True)
    return " ".join([clean_p, *(q.options[opt].lower() for opt in OPTION_LETTERS)])


def evaluate_majority_baseline(
    train_questions: list[MCQQuestion],
    eval_questions: list[MCQQuestion],
) -> tuple[list[MCQPrediction], dict[str, float]]:
    """Predict global top-3 option frequency order learned from training answers."""
    t0 = time.perf_counter()
    counts = Counter(q.answer for q in train_questions if q.answer is not None)
    ranked_all = [opt for opt, _ in counts.most_common()]
    for opt in OPTION_LETTERS:
        if opt not in ranked_all:
            ranked_all.append(opt)
    top3: list[OptionLetter] = ranked_all[:3]
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(eval_questions))

    preds = [
        MCQPrediction(
            question_id=q.question_id,
            ranked_options=list(top3),
            formatted_top3=" ".join(top3),
            parse_method="scorer",
            latency_ms=round(lat_ms, 4),
        )
        for q in eval_questions
    ]
    return preds, compute_mcq_metrics(eval_questions, preds)


def evaluate_tfidf_cosine_baseline(
    eval_questions: list[MCQQuestion],
) -> tuple[list[MCQPrediction], dict[str, float]]:
    """Unsupervised TF-IDF cosine similarity between stripped prompt and each option A-E."""
    t0 = time.perf_counter()
    corpus = [_combined_text(q) for q in eval_questions]
    vect = TfidfVectorizer(stop_words="english")
    vect.fit(corpus)

    prompts = [strip_prompt_wrappers(q.prompt, lowercase=True) for q in eval_questions]
    p_mat = vect.transform(prompts)
    opt_mats = [vect.transform([q.options[opt].lower() for q in eval_questions]) for opt in OPTION_LETTERS]

    sims = np.column_stack([cosine_similarity(p_mat, om).diagonal() for om in opt_mats])
    order = np.argsort(-sims, axis=1, kind="stable")[:, :3]
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_q_ms = total_ms / max(1, len(eval_questions))

    preds: list[MCQPrediction] = []
    for q, row_idx in zip(eval_questions, order.tolist(), strict=True):
        top3 = [OPTION_LETTERS[i] for i in row_idx]
        preds.append(
            MCQPrediction(
                question_id=q.question_id,
                ranked_options=top3,
                formatted_top3=" ".join(top3),
                parse_method="scorer",
                latency_ms=round(per_q_ms, 4),
            )
        )
    return preds, compute_mcq_metrics(eval_questions, preds)


def evaluate_tfidf_logreg_cv(
    questions: list[MCQQuestion],
    n_splits: int = 5,
    seed: int = 42,
    grouped: bool = True,
) -> dict[str, float]:
    """Run 5-fold CV for TF-IDF + LogisticRegression under grouped (leak-free) vs leaked splits."""
    if grouped and any(q.canonical_id is None for q in questions):
        questions, _ = assign_canonical_clusters(questions)
    labeled = [q for q in questions if q.answer is not None]
    texts = [_combined_text(q) for q in labeled]
    y = np.array([LABEL_TO_IDX[q.answer] for q in labeled if q.answer is not None])
    groups = [q.canonical_id or q.question_id for q in labeled]

    if grouped:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(texts, y, groups))
    else:
        splitter_un = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter_un.split(texts, y))

    oof_preds: list[MCQPrediction] = []
    oof_questions: list[MCQQuestion] = []
    t0 = time.perf_counter()

    for train_idx, val_idx in splits:
        tr_texts = [texts[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        vect = TfidfVectorizer(max_df=0.99, sublinear_tf=True)
        X_tr = vect.fit_transform(tr_texts)
        X_val = vect.transform(val_texts)
        clf = LogisticRegression(C=1.5, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y[train_idx])
        probs = clf.predict_proba(X_val)
        order = np.argsort(-probs, axis=1, kind="stable")[:, :3]
        for local_i, orig_i in enumerate(val_idx):
            q = labeled[orig_i]
            top3 = [OPTION_LETTERS[int(clf.classes_[c_idx])] for c_idx in order[local_i]]
            oof_questions.append(q)
            oof_preds.append(
                MCQPrediction(
                    question_id=q.question_id,
                    ranked_options=top3,
                    formatted_top3=" ".join(top3),
                    parse_method="scorer",
                    latency_ms=0.1,
                )
            )

    total_s = time.perf_counter() - t0
    metrics = compute_mcq_metrics(oof_questions, oof_preds)
    metrics["total_cv_seconds"] = round(total_s, 3)
    return metrics


def _grouped_cv_splits(
    questions: list[MCQQuestion],
    n_splits: int,
    seed: int,
) -> tuple[list[MCQQuestion], list[tuple[np.ndarray, np.ndarray]]]:
    """Canonicalize raw inputs before making deterministic stratified group folds."""
    canonicalized, _ = assign_canonical_clusters(questions)
    labeled = [q for q in canonicalized if q.answer is not None]
    if not labeled:
        raise ValueError("At least one labeled question is required.")
    labels = np.array([LABEL_TO_IDX[q.answer] for q in labeled if q.answer is not None])
    groups = [q.canonical_id or q.question_id for q in labeled]
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(labeled)), labels, groups))
    return labeled, splits


def evaluate_tfidf_cosine_cv(
    questions: list[MCQQuestion],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate prompt-to-option TF-IDF similarity with vocabularies fit on each training fold."""
    labeled, splits = _grouped_cv_splits(questions, n_splits, seed)
    oof_questions: list[MCQQuestion] = []
    oof_predictions: list[MCQPrediction] = []
    started = time.perf_counter()

    for train_idx, val_idx in splits:
        train_texts = [
            text
            for idx in train_idx
            for text in (
                strip_prompt_wrappers(labeled[idx].prompt, lowercase=True),
                *(labeled[idx].options[opt].lower() for opt in OPTION_LETTERS),
            )
        ]
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        vectorizer.fit(train_texts)
        for idx in val_idx:
            question = labeled[idx]
            prompt_vec = vectorizer.transform(
                [strip_prompt_wrappers(question.prompt, lowercase=True)]
            )
            option_vecs = vectorizer.transform(
                [question.options[opt].lower() for opt in OPTION_LETTERS]
            )
            scores = cosine_similarity(prompt_vec, option_vecs).ravel()
            ranked = np.argsort(-scores, kind="stable")[:3]
            letters = [OPTION_LETTERS[int(i)] for i in ranked]
            oof_questions.append(question)
            oof_predictions.append(
                MCQPrediction(
                    question_id=question.question_id,
                    ranked_options=letters,
                    formatted_top3=" ".join(letters),
                    parse_method="scorer",
                )
            )

    metrics = compute_mcq_metrics(oof_questions, oof_predictions)
    metrics["total_cv_seconds"] = round(time.perf_counter() - started, 3)
    return metrics


def evaluate_majority_cv(
    questions: list[MCQQuestion],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate the answer-frequency prior out of fold, never fitting on validation labels."""
    labeled, splits = _grouped_cv_splits(questions, n_splits, seed)
    oof_questions: list[MCQQuestion] = []
    oof_predictions: list[MCQPrediction] = []
    started = time.perf_counter()

    for train_idx, val_idx in splits:
        counts = Counter(labeled[idx].answer for idx in train_idx)
        ranked = [opt for opt, _ in counts.most_common()]
        ranked.extend(opt for opt in OPTION_LETTERS if opt not in ranked)
        top3 = ranked[:3]
        for idx in val_idx:
            question = labeled[idx]
            oof_questions.append(question)
            oof_predictions.append(
                MCQPrediction(
                    question_id=question.question_id,
                    ranked_options=top3,
                    formatted_top3=" ".join(top3),
                    parse_method="scorer",
                )
            )

    metrics = compute_mcq_metrics(oof_questions, oof_predictions)
    metrics["total_cv_seconds"] = round(time.perf_counter() - started, 3)
    return metrics


class _BiLSTMClassifier(nn.Module):
    """Clean vectorized PyTorch BiLSTM classifier replacing slow cell-by-cell Python loop."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_classes: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).unsqueeze(-1).float()
        emb = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(emb)
        summed = (out * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        logits: torch.Tensor = self.head(self.dropout(pooled))
        return logits


def _encode_sequences(texts: list[str], vocab: dict[str, int], max_len: int = 192) -> torch.Tensor:
    encoded: list[list[int]] = []
    for text in texts:
        ids = [vocab.get(tok, 1) for tok in text.split()[:max_len]]
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        encoded.append(ids)
    return torch.tensor(encoded, dtype=torch.long)


def evaluate_bilstm_cv(
    questions: list[MCQQuestion],
    n_splits: int = 5,
    seed: int = 42,
    grouped: bool = True,
    epochs: int = 8,
    max_len: int = 192,
) -> dict[str, float]:
    """Evaluate BiLSTM sequence classifier on grouped vs leaked CV splits (CPU-compatible)."""
    set_global_seed(seed)
    if grouped and any(q.canonical_id is None for q in questions):
        questions, _ = assign_canonical_clusters(questions)
    labeled = [q for q in questions if q.answer is not None]
    texts = [
        " <SEP> ".join([strip_prompt_wrappers(q.prompt, lowercase=True), *(q.options[o].lower() for o in OPTION_LETTERS)])
        for q in labeled
    ]
    y = np.array([LABEL_TO_IDX[q.answer] for q in labeled if q.answer is not None])
    groups = [q.canonical_id or q.question_id for q in labeled]

    if grouped:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(texts, y, groups))
    else:
        splitter_un = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter_un.split(texts, y))

    oof_preds: list[MCQPrediction] = []
    oof_questions: list[MCQQuestion] = []
    t0 = time.perf_counter()

    for train_idx, val_idx in splits:
        tr_texts = [texts[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2}
        for txt in tr_texts:
            for tok in txt.split():
                if tok not in vocab:
                    vocab[tok] = len(vocab)

        X_tr = _encode_sequences(tr_texts, vocab, max_len=max_len)
        X_val = _encode_sequences(val_texts, vocab, max_len=max_len)
        y_tr = torch.tensor(y[train_idx], dtype=torch.long)

        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)
        model = _BiLSTMClassifier(vocab_size=len(vocab))
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(X_val)
            top3_idx = torch.topk(logits, k=3, dim=1).indices.tolist()

        for local_i, orig_i in enumerate(val_idx):
            q = labeled[orig_i]
            top3 = [IDX_TO_LABEL[i] for i in top3_idx[local_i]]
            oof_questions.append(q)
            oof_preds.append(
                MCQPrediction(
                    question_id=q.question_id,
                    ranked_options=top3,
                    formatted_top3=" ".join(top3),
                    parse_method="scorer",
                    latency_ms=0.5,
                )
            )

    total_s = time.perf_counter() - t0
    metrics = compute_mcq_metrics(oof_questions, oof_preds)
    metrics["total_cv_seconds"] = round(total_s, 3)
    return metrics
