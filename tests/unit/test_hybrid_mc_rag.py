"""Offline unit tests for hybrid dual-family Cross-Encoder + meta-ranker CV pipeline."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import mcq_rag.training.hybrid_mc_rag as hybrid_mod
from mcq_rag.ingestion.dataset import assign_canonical_clusters, assign_grouped_folds
from mcq_rag.preprocessing import MCQPreprocessingPipeline, PreprocessingConfig
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.submission import validate_submission_rows
from mcq_rag.training.cv_pipeline import compute_oof_metrics, logits_to_top3_strings
from mcq_rag.training.dl_rag import RAGContextCache, question_signature
from mcq_rag.training.hybrid_mc_rag import (
    HybridTrainingConfig,
    RawContextIndex,
    RegularizedEvidenceMCNet,
    extract_statistical_evidence_features,
    fit_oof_meta_ranker,
    idf_salient_window,
    load_hybrid_delta_checkpoint,
    predict_hybrid_logits,
    run_hybrid_5fold_cv,
    select_idf_evidence_pairs,
)


class _TinyEncoder(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(2)])


class _DummyNLIBackbone(nn.Module):
    def __init__(self, hidden_size: int = 16, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_labels=3,
            label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.encoder = _TinyEncoder(hidden_size)
        self.classifier = nn.Linear(hidden_size, 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = True,
    ) -> SimpleNamespace:
        del attention_mask, output_hidden_states
        h = self.embed(input_ids).mean(dim=1)
        for layer in self.encoder.layer:
            h = torch.tanh(layer(h))
        logits = self.classifier(h)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(h.unsqueeze(1).expand(-1, input_ids.shape[1], -1),),
        )


class _DummyRelBackbone(nn.Module):
    def __init__(self, hidden_size: int = 16, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            num_labels=1,
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.encoder = _TinyEncoder(hidden_size)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = True,
    ) -> SimpleNamespace:
        del attention_mask, output_hidden_states
        h = self.embed(input_ids).mean(dim=1)
        for layer in self.encoder.layer:
            h = torch.tanh(layer(h))
        logits = self.classifier(h)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(h.unsqueeze(1).expand(-1, input_ids.shape[1], -1),),
        )


def _build_offline_tokenizer(words: list[str]) -> PreTrainedTokenizerFast:
    vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_obj.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


def test_raw_context_index_survives_cleaning_and_slot_permutation(tmp_path: Path) -> None:
    q = MCQQuestion.from_record(
        {
            "id": "101",
            "prompt": "Choose the correct answer: What is d = 1.9\u00b710\u201112 m/V?",
            "A": "1.9\u00b710\u201112 m/V",
            "B": "3.1\u00b710\u201112 m/V",
            "C": "4.2\u00b710\u201112 m/V",
            "D": "5.8\u00b710\u201112 m/V",
            "E": "7.0\u00b710\u201112 m/V",
            "answer": "B",
        }
    )
    cache_path = tmp_path / "cache.jsonl"
    cache_path.write_text(
        json.dumps(
            {
                "sig": question_signature(q),
                "chunks": [{"chunk_id": "c1", "title": "Electro", "text": "Value is 3.1e-12.", "rerank_score": 8.0}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cache = RAGContextCache(cache_path)

    # Bind raw cache hits BEFORE preprocessing
    raw_idx = RawContextIndex.from_questions([q], cache)
    assert len(raw_idx.chunks_by_qid["101"]) == 1

    # After preprocessing (wrapper strip + U+2011 fix + slot permute), direct cache lookup misses
    pipe = MCQPreprocessingPipeline(PreprocessingConfig(seed=7))
    batch = pipe.fit_transform_train([q])
    cleaned_q = batch.questions[0]
    assert cache.get(cleaned_q) is None
    # RawContextIndex still retrieves the exact cached chunk by immutable question_id
    assert raw_idx.chunks_by_qid[cleaned_q.question_id][0]["title"] == "Electro"


def test_idf_salient_window_and_pair_order_for_nli_vs_relevance() -> None:
    filler = " ".join(["background"] * 50)
    common_text = "insulators have density of states"
    target_text = "metals have non zero density at fermi"
    full_text = f"{common_text} {filler} {target_text} {filler}"

    q = MCQQuestion(
        question_id="34",
        prompt="What is electronic entropy?",
        options={
            "A": "Insulators have zero density.",
            "B": "Metals have non zero density.",
            "C": "Insulators have zero energy.",
            "D": "Solids have zero mass.",
            "E": "Liquids have some volume.",
        },
        answer="B",
    )
    # Unigram "zero" appears in 4 options, "density" in 3 options, yet bigram ("non", "zero") is rare!
    win = idf_salient_window(
        full_text,
        {"insulators": 0.5, "density": 0.6, "metals": 1.8, "non": 1.8, "zero": 0.4},
        {("non", "zero"): 1.8, ("zero", "density"): 1.2},
        max_words=15,
    )
    assert "non zero" in win

    chunks = [{"chunk_id": "c1", "title": "Entropy", "text": full_text, "rerank_score": 7.5}]
    nli_pairs, rr_mat = select_idf_evidence_pairs(q, chunks, top_k_chunks=2, max_window_words=15, is_nli=True)
    rel_pairs, _ = select_idf_evidence_pairs(q, chunks, top_k_chunks=2, max_window_words=15, is_nli=False)

    assert len(nli_pairs) == 10
    assert len(rr_mat) == 5 and len(rr_mat[0]) == 2
    # Clean hypothesis (no [Focus:] pollution); Option B starts at index 2 (top_k_chunks=2)
    assert "[Focus:" not in nli_pairs[2][1]
    assert nli_pairs[2][1] == "What is electronic entropy? Metals have non zero density."
    # NLI puts premise first; Relevance cross-encoder puts query (hypothesis) first
    assert "Entropy:" in nli_pairs[2][0]
    assert rel_pairs[2] == (nli_pairs[2][1], nli_pairs[2][0])


def test_regularized_evidence_mc_net_nli_and_relevance_backward() -> None:
    for backbone in (_DummyNLIBackbone(hidden_size=16), _DummyRelBackbone(hidden_size=16)):
        net = RegularizedEvidenceMCNet(backbone, hidden_size=16, interaction_dim=8, num_heads=2)
        trainable, total = net.freeze_backbone_except_last_n(keep_last_n=1)
        assert 0 < trainable < total
        ids = torch.randint(0, 64, (15, 10))
        mask = torch.ones_like(ids)
        rr = torch.tensor([[9.0, 5.0, 1.0]] * 5, dtype=torch.float32)
        logits = net(ids, mask, rerank_scores=rr, num_options=5, chunks_per_option=3)
        assert logits.shape == (5,)
        loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([2]))
        loss.backward()
        assert net.rr_gate.grad is not None
        assert net.score_scale.grad is not None


def test_statistical_features_and_meta_ranker_are_permutation_equivariant() -> None:
    q = MCQQuestion(
        question_id="1",
        prompt="What is radiosity?",
        options={
            "A": "Flux per unit volume.",
            "B": "Flux per unit mass.",
            "C": "Flux per unit area.",
            "D": "Energy per unit time.",
            "E": "Charge per unit length.",
        },
        answer="C",
    )
    chunks = [
        {"chunk_id": "c1", "title": "Radiosity", "text": "Radiosity is flux leaving per unit area.", "rerank_score": 9.0}
    ]
    feats_orig = extract_statistical_evidence_features(q, chunks, top_k_chunks=3)
    # Option C ("per unit area") must lead on IDF bigram/unigram & span match
    assert int(np.argmax(feats_orig[:, 1])) == 2

    # Permute options A<->C and check equivariance
    q_perm = q.model_copy(
        update={
            "options": {
                "A": q.options["C"],
                "B": q.options["B"],
                "C": q.options["A"],
                "D": q.options["D"],
                "E": q.options["E"],
            },
            "answer": "A",
        }
    )
    feats_perm = extract_statistical_evidence_features(q_perm, chunks, top_k_chunks=3)
    np.testing.assert_allclose(feats_perm[0], feats_orig[2], atol=1e-6)
    np.testing.assert_allclose(feats_perm[2], feats_orig[0], atol=1e-6)

    # Test fit_oof_meta_ranker determinism & equivariance
    rng = np.random.default_rng(123)
    n_q = 15
    qs = [
        q.model_copy(update={"question_id": str(i), "canonical_id": f"C{i:03d}"})
        for i in range(n_q)
    ]
    cid_to_fold = {f"C{i:03d}": i % 3 for i in range(n_q)}
    f1 = rng.normal(size=(n_q, 5)).astype(np.float32)
    f1[:, 2] += 4.5
    f2 = rng.normal(size=(n_q, 5)).astype(np.float32)
    f2[:, 2] += 2.5
    meta = fit_oof_meta_ranker(
        qs,
        cid_to_fold,
        [("nli_ft", f1), ("stat", f2)],
        [("nli_ft", f1[:4]), ("stat", f2[:4])],
        n_splits=3,
        reg_c=0.5,
    )
    assert meta["oof_logits"].shape == (n_q, 5)
    assert meta["test_logits"].shape == (4, 5)
    assert np.all(np.argmax(meta["oof_logits"], axis=1) == 2)

    # Verify meta-ranker equivariance when option slots 0 and 2 are swapped
    f1_swap = f1.copy()
    f2_swap = f2.copy()
    f1_swap[:, [0, 2]] = f1_swap[:, [2, 0]]
    f2_swap[:, [0, 2]] = f2_swap[:, [2, 0]]
    qs_swap = [item.model_copy(update={"answer": "A"}) for item in qs]
    meta_swap = fit_oof_meta_ranker(
        qs_swap,
        cid_to_fold,
        [("nli_ft", f1_swap), ("stat", f2_swap)],
        [("nli_ft", f1_swap[:4]), ("stat", f2_swap[:4])],
        n_splits=3,
        reg_c=0.5,
    )
    assert np.all(np.argmax(meta_swap["oof_logits"], axis=1) == 0)
    np.testing.assert_allclose(meta_swap["oof_logits"][:, 0], meta["oof_logits"][:, 2], atol=1e-5)


def test_run_hybrid_5fold_cv_end_to_end_and_resume(tmp_path: Path, monkeypatch: Any) -> None:
    vocab_words: set[str] = set()
    train_qs: list[MCQQuestion] = []
    cache_entries: list[str] = []

    for cid_idx in range(15):
        gold = OPTION_LETTERS[cid_idx % 5]
        topic = f"topic{cid_idx}"
        vocab_words.update(
            {
                topic,
                f"domain{cid_idx}",
                f"concept{cid_idx}",
                "evidence",
                "text",
                "Choose",
                "the",
                "correct",
                "answer:",
            }
        )
        opts: dict[str, Any] = {
            opt: f"choice{cid_idx}{opt} term{cid_idx}{opt} {topic if opt == gold else f'alt{cid_idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        for o_txt in opts.values():
            vocab_words.update(o_txt.split())
        chunks = [
            {
                "chunk_id": f"c_{cid_idx}_1",
                "title": topic,
                "text": f"{topic} evidence text choice{cid_idx}{gold}",
                "rerank_score": 8.0,
            }
        ]
        for rep_idx in range(2):
            prefix = "Choose the correct answer: " if rep_idx == 1 else ""
            q = MCQQuestion.from_record(
                {
                    "id": f"tr_{cid_idx}_{rep_idx}",
                    "prompt": f"{prefix}Define domain{cid_idx} concept{cid_idx} {topic}\u20111?",
                    **opts,
                    "answer": gold,
                }
            )
            train_qs.append(q)
            cache_entries.append(json.dumps({"sig": question_signature(q), "chunks": chunks}))

    test_qs: list[MCQQuestion] = []
    for t_idx in range(5):
        topic = f"topic{t_idx}"
        opts_t: dict[str, Any] = {
            opt: f"choice{t_idx}{opt} term{t_idx}{opt} {topic if opt == 'A' else f'alt{t_idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        tq = MCQQuestion.from_record(
            {
                "id": f"te_{t_idx}",
                "prompt": f"Define domain{t_idx} concept{t_idx} {topic}\u20111?",
                **opts_t,
            }
        )
        test_qs.append(tq)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(tq),
                    "chunks": [{"chunk_id": f"tc_{t_idx}", "title": topic, "text": f"{topic} evidence", "rerank_score": 7.0}],
                }
            )
        )

    cache_path = tmp_path / "rag_ctx.jsonl"
    cache_path.write_text("\n".join(cache_entries) + "\n", encoding="utf-8")
    ctx_cache = RAGContextCache(cache_path)

    tok = _build_offline_tokenizer(sorted(vocab_words))

    def _mock_model(name: str, **_kwargs: Any) -> nn.Module:
        if "rel" in name:
            return _DummyRelBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)
        return _DummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)

    monkeypatch.setattr(hybrid_mod.AutoTokenizer, "from_pretrained", lambda _name: tok)
    monkeypatch.setattr(hybrid_mod.AutoModelForSequenceClassification, "from_pretrained", _mock_model)

    out_dir = tmp_path / "hybrid_out"
    cfg = HybridTrainingConfig(
        nli_backbone="dummy-nli",
        rel_backbone="dummy-rel",
        n_splits=3,
        epochs=1,
        keep_last_n_layers=1,
        top_k_chunks=1,
        max_length=64,
        max_window_words=32,
        grad_accum_steps=2,
        seed=42,
    )

    # First run folds 0, 1
    rep1 = run_hybrid_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg,
        folds=[0, 1],
        resume=False,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert rep1["raw_cache_hits"] == {"train": 30, "test": 5}
    assert rep1["families"]["nli"]["completed_folds"] == [0, 1]

    # Resume with fold 2 added
    rep2 = run_hybrid_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg,
        folds=[0, 1, 2],
        resume=True,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert rep2["families"]["nli"]["completed_folds"] == [0, 1, 2]
    assert rep2["families"]["nli"]["folds"][0]["resumed"] is True
    assert rep2["families"]["nli"]["folds"][2]["resumed"] is False

    # Verify delta checkpoint loads cleanly
    loaded_net, _, ckpt = load_hybrid_delta_checkpoint(out_dir / "nli" / "fold_0" / "best_delta.pt")
    assert all(p.dtype == torch.float32 for p in loaded_net.parameters())
    assert all(t.dtype == torch.float16 for t in ckpt["delta_state_dict"].values())

    # Verify validated submission CSV
    sub_path = out_dir / "submission.csv"
    assert sub_path.is_file()
    with sub_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    validate_submission_rows(rows, [q.question_id for q in test_qs])


def test_train_hybrid_cli_parser_defaults() -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_hybrid_mc_rag.py"
    spec = importlib.util.spec_from_file_location("train_hybrid_mc_rag_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.build_parser().parse_args(["--output-dir", "tmp_out"])
    assert args.nli_backbone == "cross-encoder/nli-deberta-v3-base"
    assert args.rel_backbone == "cross-encoder/ms-marco-MiniLM-L-12-v2"
    assert args.folds == [0, 1, 2, 3, 4]
    assert args.l2_sp_weight == 1e-4
    assert args.ema_decay == 0.95
    assert args.label_smoothing == 0.05
    assert args.cluster_weight_power == 0.5
    assert args.no_slot_balance is False
    assert args.resume is False
    assert (assign_canonical_clusters, assign_grouped_folds) is not None


def test_regression_colliding_train_test_ids_do_not_overwrite_contexts(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Train IDs 1..N and Test IDs 1..M must never collide in RawContextIndex or CV."""
    vocab_words = {"Choose", "the", "correct", "answer:"}
    train_qs: list[MCQQuestion] = []
    test_qs: list[MCQQuestion] = []
    cache_entries: list[str] = []

    seq_id = 1
    for cid_idx in range(10):
        gold = OPTION_LETTERS[cid_idx % 5]
        topic = f"trtopic{cid_idx}"
        vocab_words.update({topic, "evidence", f"dom{cid_idx}"})
        opts: dict[str, Any] = {
            opt: f"trchoice{cid_idx}{opt} {topic if opt == gold else f'trwrong{cid_idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        for v in opts.values():
            vocab_words.update(v.split())
        q = MCQQuestion.from_record(
            {"id": str(seq_id), "prompt": f"What is dom{cid_idx} {topic}?", **opts, "answer": gold}
        )
        seq_id += 1
        train_qs.append(q)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(q),
                    "chunks": [{"chunk_id": f"train_c_{cid_idx}", "title": topic, "text": f"{topic} evidence", "rerank_score": 9.0}],
                }
            )
        )

    # Test questions intentionally reuse IDs "1", "2", "3", "4", "5" (exact collision with train_qs!)
    for t_idx in range(5):
        topic = f"tetopic{t_idx}"
        vocab_words.update({topic, f"tedom{t_idx}"})
        opts_t: dict[str, Any] = {
            opt: f"techoice{t_idx}{opt} {topic if opt == 'A' else f'tewrong{t_idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        for v in opts_t.values():
            vocab_words.update(v.split())
        tq = MCQQuestion.from_record(
            {"id": str(t_idx + 1), "prompt": f"What is tedom{t_idx} {topic}?", **opts_t}
        )
        test_qs.append(tq)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(tq),
                    "chunks": [{"chunk_id": f"test_c_{t_idx}", "title": topic, "text": f"{topic} evidence", "rerank_score": 9.0}],
                }
            )
        )

    cache_path = tmp_path / "collide_ctx.jsonl"
    cache_path.write_text("\n".join(cache_entries) + "\n", encoding="utf-8")
    ctx_cache = RAGContextCache(cache_path)

    # Duplicate ID within a single split must raise loudly
    with pytest.raises(ValueError, match="Duplicate question_id"):
        RawContextIndex.from_questions([train_qs[0], train_qs[0]], ctx_cache)

    observed_premises: list[tuple[str, str]] = []
    tok = _build_offline_tokenizer(sorted(vocab_words))

    def _mock_model(name: str, **_kwargs: Any) -> nn.Module:
        del name
        return _DummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)

    monkeypatch.setattr(hybrid_mod.AutoTokenizer, "from_pretrained", lambda _name: tok)
    monkeypatch.setattr(hybrid_mod.AutoModelForSequenceClassification, "from_pretrained", _mock_model)

    orig_select = hybrid_mod.select_idf_evidence_pairs

    def _spy_select(question: MCQQuestion, chunks: list[dict[str, Any]], **kwargs: Any) -> Any:
        cids = ",".join(str(c.get("chunk_id", "")) for c in chunks)
        observed_premises.append((question.prompt, cids))
        return orig_select(question, chunks, **kwargs)

    monkeypatch.setattr(hybrid_mod, "select_idf_evidence_pairs", _spy_select)

    out_dir = tmp_path / "collide_out"
    cfg = HybridTrainingConfig(
        nli_backbone="dummy-nli",
        rel_backbone=None,
        n_splits=2,
        epochs=1,
        keep_last_n_layers=1,
        top_k_chunks=1,
        max_length=64,
        max_window_words=32,
        grad_accum_steps=2,
        seed=42,
    )
    run_hybrid_5fold_cv(train_qs, test_qs, ctx_cache, out_dir, config=cfg, folds=[0, 1])

    # Every train prompt (domX) must ONLY ever receive train_c_X, never test_c_X!
    for prompt, cid_str in observed_premises:
        if "tedom" in prompt:
            assert cid_str.startswith("test_c_")
        else:
            assert cid_str.startswith("train_c_")


def test_regression_canonical_rep_qids_preserved_and_nan_logits_rejected(tmp_path: Path) -> None:
    opts: dict[str, Any] = {opt: f"opt_{opt}" for opt in OPTION_LETTERS}
    # First row is wrapped; second row is the unwrapped canonical representative
    q_wrapped = MCQQuestion.from_record(
        {"id": "10", "prompt": "Choose the correct answer: What is X?", **opts, "answer": "A", "canonical_id": "C000"}
    )
    q_unwrapped = MCQQuestion.from_record(
        {"id": "11", "prompt": "What is X?", **opts, "answer": "A", "canonical_id": "C000"}
    )
    canonical_rep_qids = {"11"}
    clean_qs = MCQPreprocessingPipeline(PreprocessingConfig()).transform_eval([q_wrapped, q_unwrapped])
    logits_by_qid = {
        "10": np.array([4.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32),  # rank-2 on wrapped (0.5)
        "11": np.array([5.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),  # rank-1 on canonical (1.0)
    }
    metrics = compute_oof_metrics(clean_qs, logits_by_qid, canonical_rep_qids=canonical_rep_qids)
    assert metrics["canonical"]["map3"] == 1.0
    assert metrics["grouped"]["map3"] == 0.75

    # NaN / Inf logits must fail loudly instead of silently ranking NaNs
    with pytest.raises(ValueError, match="NaN or Inf"):
        logits_to_top3_strings(np.array([[float("nan"), 1.0, 0.5, 0.2, 0.1]], dtype=np.float32))

    # Non-negative meta-ranker weights & chunk-aware signature cache
    rng = np.random.default_rng(7)
    qs = [q_unwrapped.model_copy(update={"question_id": str(i), "canonical_id": f"C{i:03d}"}) for i in range(12)]
    cid_to_fold = {f"C{i:03d}": i % 3 for i in range(12)}
    f1 = rng.normal(size=(12, 5)).astype(np.float32)
    f1[:, 0] += 3.0
    f_collinear = f1 + 0.05 * rng.normal(size=(12, 5)).astype(np.float32)
    meta = fit_oof_meta_ranker(
        qs, cid_to_fold, [("f1", f1), ("f2", f_collinear)], [("f1", f1[:3]), ("f2", f_collinear[:3])], n_splits=3
    )
    assert all(w >= 0.0 for w in meta["mean_weights"].values())

    # Chunk-keyed prediction cache must not alias identical questions with different chunks
    tok = _build_offline_tokenizer(["What", "is", "X?", "opt_A", "opt_B", "opt_C", "opt_D", "opt_E", "alpha", "beta"])
    net = RegularizedEvidenceMCNet(_DummyNLIBackbone(hidden_size=16, vocab_size=32), hidden_size=16, interaction_dim=8, num_heads=2)
    q_dup1 = q_unwrapped.model_copy(update={"question_id": "d1"})
    q_dup2 = q_unwrapped.model_copy(update={"question_id": "d2"})
    chunks_map = {
        "d1": [{"chunk_id": "c_alpha", "title": "alpha", "text": "alpha alpha", "rerank_score": 5.0}],
        "d2": [{"chunk_id": "c_beta", "title": "beta", "text": "beta beta", "rerank_score": 5.0}],
    }
    out = predict_hybrid_logits(net, tok, [q_dup1, q_dup2], chunks_map, torch.device("cpu"), top_k_chunks=1, max_length=32, max_window_words=16)
    assert not np.allclose(out[0], out[1])

    # Corrupted checkpoint missing head keys must raise RuntimeError
    bad_ckpt = tmp_path / "bad_delta.pt"
    torch.save({"backbone_name": "unused", "delta_state_dict": {}}, bad_ckpt)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hybrid_mod.AutoTokenizer, "from_pretrained", lambda _n: tok)
        mp.setattr(hybrid_mod.AutoModelForSequenceClassification, "from_pretrained", lambda _n: _DummyNLIBackbone(hidden_size=16, vocab_size=32))
        with pytest.raises(RuntimeError, match="missing head parameters"):
            load_hybrid_delta_checkpoint(bad_ckpt)
