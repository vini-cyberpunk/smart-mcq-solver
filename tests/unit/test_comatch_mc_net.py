"""Offline unit tests for CoMatchingOptionContrastNet, LLRD, KL distillation, and 5-fold CV."""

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
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import mcq_rag.training.comatch_mc_net as comatch_mod
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.submission import validate_submission_rows
from mcq_rag.training.comatch_mc_net import (
    CoMatchingOptionContrastNet,
    CoMatchTrainingConfig,
    _align_zeroshot_teacher,
    build_llrd_optimizer_param_groups,
    compute_segment_masks,
    extract_comatch_delta_state,
    load_comatch_delta_checkpoint,
    predict_comatch_logits,
    run_comatch_5fold_cv,
    select_comatch_evidence_pairs,
)
from mcq_rag.training.dl_rag import RAGContextCache, question_signature
from mcq_rag.training.hybrid_mc_rag import RawContextIndex


class _MultiLayerDummyNLIBackbone(nn.Module):
    """6-layer DeBERTa-like NLI dummy backbone exposing encoder.layer.0..5 + rel_embeddings."""

    def __init__(self, hidden_size: int = 16, vocab_size: int = 256, num_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_labels=3,
            label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
            sep_token_id=3,
        )
        self.deberta = nn.Module()
        self.deberta.embeddings = nn.Embedding(vocab_size, hidden_size)
        encoder = nn.Module()
        encoder.layer = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)])
        encoder.rel_embeddings = nn.Embedding(16, hidden_size)
        encoder.LayerNorm = nn.LayerNorm(hidden_size)
        self.deberta.encoder = encoder
        self.pooler = nn.Linear(hidden_size, hidden_size)
        self.classifier = nn.Linear(hidden_size, 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        output_hidden_states: bool = True,
    ) -> SimpleNamespace:
        del token_type_ids, output_hidden_states
        h = self.deberta.embeddings(input_ids) * attention_mask.unsqueeze(-1).float()
        states = [h]
        for layer in self.deberta.encoder.layer:
            h = torch.tanh(layer(h)) * attention_mask.unsqueeze(-1).float()
            states.append(h)
        h_final = self.deberta.encoder.LayerNorm(states[-1])
        states[-1] = h_final
        pooled = torch.tanh(self.pooler(h_final[:, 0, :]))
        logits = self.classifier(pooled)
        return SimpleNamespace(logits=logits, hidden_states=tuple(states))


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
        model_input_names=["input_ids", "token_type_ids", "attention_mask"],
    )


def test_step0_zero_init_parity_with_pure_nli_and_empty_premise_safety() -> None:
    torch.manual_seed(7)
    words = [
        "Spin", "valve:", "Ferromagnet", "layer", "GMR", "What", "is", "it?",
        "OptA", "OptB", "OptC", "OptD", "OptE",
    ]
    tok = _build_offline_tokenizer(words)
    backbone = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 4)
    backbone.eval()

    net = CoMatchingOptionContrastNet(
        backbone,
        hidden_size=16,
        num_mix_layers=4,
        contrast_dim=64,
        num_dropout_samples=5,
        sep_token_id=tok.sep_token_id,
    )
    net.eval()

    assert float(net.nli_scale.item()) == pytest.approx(1.0)
    assert float(net.comatch_gate.item()) == pytest.approx(0.0)
    assert float(net.contrast_gate.item()) == pytest.approx(0.0)

    pairs = [
        ("Spin valve: Ferromagnet layer GMR", f"What is it? Opt{o}")
        for o in OPTION_LETTERS
        for _ in range(2)
    ]
    enc = tok(pairs, padding=True, truncation="only_first", max_length=32, return_tensors="pt")
    with torch.no_grad():
        raw_out = backbone(enc["input_ids"], enc["attention_mask"], token_type_ids=enc["token_type_ids"])
        logits_view = raw_out.logits.view(5, 2, -1)
        expected_nli = torch.logsumexp(
            logits_view[..., net.entail_idx] - logits_view[..., net.contra_idx], dim=-1
        )
        comatch_out = net(
            enc["input_ids"],
            enc["attention_mask"],
            token_type_ids=enc["token_type_ids"],
            num_options=5,
            chunks_per_option=2,
        )
    torch.testing.assert_close(comatch_out, expected_nli, atol=0.0, rtol=0.0)

    # Verify [SEP]-only fallback matches token_type_ids masks identically
    prem_tt, hyp_tt = compute_segment_masks(
        enc["input_ids"],
        enc["attention_mask"],
        token_type_ids=enc["token_type_ids"],
        sep_token_id=tok.sep_token_id,
    )
    prem_sep, hyp_sep = compute_segment_masks(
        enc["input_ids"],
        enc["attention_mask"],
        token_type_ids=None,
        sep_token_id=tok.sep_token_id,
    )
    torch.testing.assert_close(prem_tt, prem_sep)
    torch.testing.assert_close(hyp_tt, hyp_sep)

    # Empty premise must never produce NaNs in segment masks or co-matching
    empty_pairs = [("", f"What is it? Opt{o}") for o in OPTION_LETTERS]
    enc_empty = tok(empty_pairs, padding=True, truncation="only_first", max_length=32, return_tensors="pt")
    prem_m, hyp_m = compute_segment_masks(
        enc_empty["input_ids"],
        enc_empty["attention_mask"],
        token_type_ids=enc_empty["token_type_ids"],
        sep_token_id=tok.sep_token_id,
    )
    assert not bool(prem_m.any().item())
    assert bool(hyp_m.any().item())
    with torch.no_grad():
        empty_out = net(
            enc_empty["input_ids"],
            enc_empty["attention_mask"],
            token_type_ids=enc_empty["token_type_ids"],
            num_options=5,
            chunks_per_option=1,
        )
    assert torch.all(torch.isfinite(empty_out))


def test_option_slot_permutation_equivariance_and_soft_c1_bonus() -> None:
    torch.manual_seed(11)
    q = MCQQuestion(
        question_id="1",
        prompt="What is a spin valve?",
        options={
            "A": "Optical diffraction grating device.",
            "B": "Layered giant magnetoresistance spintronic switch.",
            "C": "Superconducting Josephson junction oscillator.",
            "D": "Electrostatic quartz piezoelectric resonator.",
            "E": "Thermionic vacuum rectifier diode.",
        },
        answer="B",
    )
    # Chunk 1 is generic; Chunk 2 strongly matches Option B ("giant magnetoresistance spintronic switch")
    chunks = [
        {"chunk_id": "c1", "title": "Magnetism", "text": "General overview of magnetic materials.", "rerank_score": 4.0},
        {"chunk_id": "c2", "title": "Spin valve", "text": "Layered giant magnetoresistance spintronic switch using antiferromagnetic pinning.", "rerank_score": 5.0},
    ]
    pairs_orig = select_comatch_evidence_pairs(q, chunks, top_k_chunks=1, max_window_words=64, c1_rank_bonus=0.15)
    # Soft C1 bonus (+0.15) lets Chunk 2 surface naturally for Option B instead of being locked by 100.0
    assert pairs_orig[1][0].startswith("Spin valve:")

    # Permute option slots: A<-C, B<-E, C<-A, D<-D, E<-B
    perm_letters = ["C", "E", "A", "D", "B"]
    q_perm = q.model_copy(
        update={
            "options": {
                new_opt: q.options[old_opt]
                for new_opt, old_opt in zip(OPTION_LETTERS, perm_letters, strict=True)
            },
            "answer": "E",
        }
    )
    pairs_perm = select_comatch_evidence_pairs(q_perm, chunks, top_k_chunks=1, max_window_words=64, c1_rank_bonus=0.15)

    vocab_words = {
        w
        for p, h in pairs_orig
        for w in (p.split() + h.split())
    }
    tok = _build_offline_tokenizer(sorted(vocab_words))
    backbone = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 4)
    net = CoMatchingOptionContrastNet(
        backbone,
        hidden_size=16,
        num_mix_layers=4,
        contrast_dim=64,
        num_dropout_samples=5,
        sep_token_id=tok.sep_token_id,
    )
    # Activate scalar mix, co-match gate, and contrast gate so all branches are tested
    with torch.no_grad():
        net.layer_mix_logits.copy_(torch.tensor([0.1, 0.3, 0.6, 1.0]))
        net.comatch_gate.fill_(0.8)
        net.contrast_gate.fill_(0.7)
    net.eval()

    enc_orig = tok(pairs_orig, padding=True, truncation="only_first", max_length=64, return_tensors="pt")
    enc_perm = tok(pairs_perm, padding=True, truncation="only_first", max_length=64, return_tensors="pt")
    with torch.no_grad():
        logits_orig = net(
            enc_orig["input_ids"],
            enc_orig["attention_mask"],
            token_type_ids=enc_orig["token_type_ids"],
            num_options=5,
            chunks_per_option=1,
        )
        logits_perm = net(
            enc_perm["input_ids"],
            enc_perm["attention_mask"],
            token_type_ids=enc_perm["token_type_ids"],
            num_options=5,
            chunks_per_option=1,
        )
    idx_map = [OPTION_LETTERS.index(old_opt) for old_opt in perm_letters]
    torch.testing.assert_close(logits_perm, logits_orig[idx_map], atol=1e-5, rtol=1e-5)


def test_gradient_flow_llrd_and_kl_distillation() -> None:
    torch.manual_seed(23)
    words = ["Premise", "word", "Hyp", "A", "B", "C", "D", "E"]
    tok = _build_offline_tokenizer(words)
    backbone = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 4, num_layers=6)
    net = CoMatchingOptionContrastNet(
        backbone,
        hidden_size=16,
        num_mix_layers=4,
        contrast_dim=64,
        num_dropout_samples=5,
        sep_token_id=tok.sep_token_id,
    )
    trainable, total = net.freeze_backbone_except_last_n(keep_last_n=4)
    assert 0 < trainable < total
    # Layers 0, 1 frozen; layers 2..5 unfrozen
    assert not backbone.deberta.encoder.layer[0].weight.requires_grad
    assert not backbone.deberta.encoder.layer[1].weight.requires_grad
    assert backbone.deberta.encoder.layer[2].weight.requires_grad
    assert backbone.deberta.encoder.layer[5].weight.requires_grad

    param_groups = build_llrd_optimizer_param_groups(
        net,
        backbone_lr=2e-5,
        head_lr=1e-4,
        gate_lr=3e-3,
        llrd=0.90,
        keep_last_n_layers=4,
    )
    lrs = {round(g["lr"], 10) for g in param_groups}
    assert 3e-3 in lrs
    assert 1e-4 in lrs
    assert 2e-5 in lrs
    assert round(2e-5 * (0.90**3), 10) in lrs

    # Gate/mix scalars must sit in their own gate_lr group with weight_decay=0.0
    gate_groups = [g for g in param_groups if abs(g["lr"] - 3e-3) < 1e-12]
    assert len(gate_groups) == 1
    assert gate_groups[0]["weight_decay"] == 0.0
    gate_param_ids = {id(p) for p in gate_groups[0]["params"]}
    expected_gate_params = {
        net.comatch_gate,
        net.contrast_gate,
        net.nli_scale,
        net.layer_mix_logits,
    }
    assert gate_param_ids == {id(p) for p in expected_gate_params}

    # Contrast MLP weights must stay on head_lr (not gate_lr)
    head_weight_groups = [
        g for g in param_groups if abs(g["lr"] - 1e-4) < 1e-12 and g["weight_decay"] == 0.01
    ]
    assert len(head_weight_groups) == 1
    head_weight_ids = {id(p) for p in head_weight_groups[0]["params"]}
    assert id(net.low_rank_proj[0].weight) in head_weight_ids
    assert id(net.delta_head.weight) in head_weight_ids
    assert gate_param_ids.isdisjoint(head_weight_ids)

    optimizer = torch.optim.AdamW(param_groups)
    pairs = [("Premise word", f"Hyp {o}") for o in OPTION_LETTERS]
    enc = tok(pairs, padding=True, truncation="only_first", max_length=32, return_tensors="pt")
    teacher = torch.tensor([[1.0, 2.0, 0.5, -0.5, 0.0]], dtype=torch.float32)

    net.train()
    # Step 1 from zero-init gates moves gates away from 0.0
    logits1 = net(
        enc["input_ids"],
        enc["attention_mask"],
        token_type_ids=enc["token_type_ids"],
        num_options=5,
        chunks_per_option=1,
    )
    loss1 = F.cross_entropy(logits1.unsqueeze(0), torch.tensor([1]), label_smoothing=0.05)
    loss1.backward()
    assert net.comatch_gate.grad is not None and abs(float(net.comatch_gate.grad.item())) > 0.0
    assert net.contrast_gate.grad is not None and abs(float(net.contrast_gate.grad.item())) > 0.0
    optimizer.step()
    optimizer.zero_grad()

    # Step 2 (with non-zero gates) flows gradients through scalar mix + low-rank contrast MLP + gates
    logits2 = net(
        enc["input_ids"],
        enc["attention_mask"],
        token_type_ids=enc["token_type_ids"],
        num_options=5,
        chunks_per_option=1,
    )
    ce = F.cross_entropy(logits2.unsqueeze(0), torch.tensor([1]), label_smoothing=0.05)
    temp = 2.0
    kl = F.kl_div(
        F.log_softmax(logits2.unsqueeze(0) / temp, dim=-1),
        F.softmax(teacher / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)
    (ce + 0.25 * kl).backward()

    for pname in (
        "layer_mix_logits",
        "comatch_gate",
        "contrast_gate",
        "nli_scale",
        "low_rank_proj.0.weight",
        "contrast_gate_proj.weight",
        "contrast_mlp.0.weight",
        "delta_head.weight",
    ):
        param = dict(net.named_parameters())[pname]
        assert param.grad is not None, f"Missing grad for {pname}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad for {pname}"


def test_delta_checkpoint_roundtrip_and_missing_head_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(31)
    words = ["Spin", "valve", "What", "OptA", "OptB", "OptC", "OptD", "OptE"]
    tok = _build_offline_tokenizer(words)
    backbone = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 4)
    net = CoMatchingOptionContrastNet(
        backbone,
        hidden_size=16,
        num_mix_layers=4,
        contrast_dim=64,
        num_dropout_samples=5,
        sep_token_id=tok.sep_token_id,
    )
    net.freeze_backbone_except_last_n(keep_last_n=4)
    with torch.no_grad():
        net.comatch_gate.fill_(0.45)
        net.contrast_gate.fill_(0.35)
        net.layer_mix_logits.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
    net.eval()

    delta_state = extract_comatch_delta_state(net)
    assert all(t.dtype == torch.float16 for t in delta_state.values())
    assert "deberta.embeddings.weight" not in delta_state
    assert "contrast_gate" in delta_state

    ckpt_path = tmp_path / "best_delta.pt"
    torch.save(
        {
            "backbone_name": "dummy-deberta",
            "num_mix_layers": 4,
            "contrast_dim": 64,
            "num_dropout_samples": 5,
            "dropout": 0.2,
            "sep_token_id": tok.sep_token_id,
            "delta_state_dict": delta_state,
        },
        ckpt_path,
    )

    monkeypatch.setattr(comatch_mod.AutoTokenizer, "from_pretrained", lambda _n: tok)
    # Build fresh backbone copy with identical frozen initial weights
    init_state = {k: v.clone() for k, v in backbone.state_dict().items()}

    def _load_fresh_backbone(_name: str) -> nn.Module:
        fresh = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 4)
        fresh.load_state_dict(init_state)
        return fresh

    monkeypatch.setattr(comatch_mod.AutoModelForSequenceClassification, "from_pretrained", _load_fresh_backbone)
    loaded_net, _, _ = load_comatch_delta_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert all(p.dtype == torch.float32 for p in loaded_net.parameters())

    pairs = [("Spin valve", f"What Opt{o}") for o in OPTION_LETTERS]
    enc = tok(pairs, padding=True, truncation="only_first", max_length=32, return_tensors="pt")
    with torch.no_grad():
        orig_out = net(enc["input_ids"], enc["attention_mask"], token_type_ids=enc["token_type_ids"], num_options=5, chunks_per_option=1)
        load_out = loaded_net(enc["input_ids"], enc["attention_mask"], token_type_ids=enc["token_type_ids"], num_options=5, chunks_per_option=1)
    torch.testing.assert_close(load_out, orig_out, atol=2e-3, rtol=2e-3)

    # Corrupted checkpoint missing head parameters must fail loudly
    bad_ckpt = tmp_path / "bad_delta.pt"
    torch.save({"backbone_name": "dummy-deberta", "delta_state_dict": {}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="missing head parameters"):
        load_comatch_delta_checkpoint(bad_ckpt)


def test_train_test_id_isolation_and_5fold_cv_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab_words = {"Choose", "the", "correct", "answer:", "evidence"}
    train_qs: list[MCQQuestion] = []
    test_qs: list[MCQQuestion] = []
    cache_entries: list[str] = []

    seq_id = 1
    for cid_idx in range(10):
        gold = OPTION_LETTERS[cid_idx % 5]
        topic = f"trtopic{cid_idx}"
        vocab_words.update({topic, f"dom{cid_idx}"})
        opts: dict[str, Any] = {
            opt: f"trchoice{cid_idx}{opt} {topic if opt == gold else f'trwrong{cid_idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        for v in opts.values():
            vocab_words.update(v.split())
        q = MCQQuestion.from_record(
            {
                "id": str(seq_id),
                "prompt": f"Choose the correct answer: What is dom{cid_idx} {topic}\u20111?",
                **opts,
                "answer": gold,
            }
        )
        seq_id += 1
        train_qs.append(q)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(q),
                    "chunks": [
                        {
                            "chunk_id": f"train_c_{cid_idx}",
                            "title": topic,
                            "text": f"{topic} evidence trchoice{cid_idx}{gold}",
                            "rerank_score": 9.0,
                        }
                    ],
                }
            )
        )

    # Test rows intentionally reuse IDs "1".."5" colliding with train_qs!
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
            {"id": str(t_idx + 1), "prompt": f"What is tedom{t_idx} {topic}\u20111?", **opts_t}
        )
        test_qs.append(tq)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(tq),
                    "chunks": [
                        {
                            "chunk_id": f"test_c_{t_idx}",
                            "title": topic,
                            "text": f"{topic} evidence",
                            "rerank_score": 8.0,
                        }
                    ],
                }
            )
        )

    cache_path = tmp_path / "rag_ctx_v4.jsonl"
    cache_path.write_text("\n".join(cache_entries) + "\n", encoding="utf-8")
    ctx_cache = RAGContextCache(cache_path)

    with pytest.raises(ValueError, match="Duplicate question_id"):
        RawContextIndex.from_questions([train_qs[0], train_qs[0]], ctx_cache)

    tok = _build_offline_tokenizer(sorted(vocab_words))
    torch.manual_seed(77)
    base_backbone = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)
    base_state = {k: v.clone() for k, v in base_backbone.state_dict().items()}

    def _fresh_backbone(_name: str) -> nn.Module:
        m = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)
        m.load_state_dict(base_state)
        return m

    monkeypatch.setattr(comatch_mod.AutoTokenizer, "from_pretrained", lambda _n: tok)
    monkeypatch.setattr(comatch_mod.AutoModelForSequenceClassification, "from_pretrained", _fresh_backbone)

    observed_premises: list[tuple[str, str]] = []
    orig_select = comatch_mod.select_comatch_evidence_pairs

    def _spy_select(question: MCQQuestion, chunks: list[dict[str, Any]], **kwargs: Any) -> Any:
        cids = ",".join(str(c.get("chunk_id", "")) for c in chunks)
        observed_premises.append((question.prompt, cids))
        return orig_select(question, chunks, **kwargs)

    monkeypatch.setattr(comatch_mod, "select_comatch_evidence_pairs", _spy_select)

    out_dir = tmp_path / "comatch_cv"
    cfg = CoMatchTrainingConfig(
        backbone_name="dummy-nli",
        n_splits=2,
        epochs=1,
        keep_last_n_layers=2,
        top_k_chunks=1,
        max_length=64,
        max_window_words=32,
        grad_accum_steps=2,
        seed=42,
    )

    # Run fold 0 first, then resume fold 1
    vram_releases = {"count": 0}
    orig_release = comatch_mod._release_vram

    def _spy_release() -> None:
        vram_releases["count"] += 1
        orig_release()

    monkeypatch.setattr(comatch_mod, "_release_vram", _spy_release)

    rep1 = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg,
        folds=[0],
        resume=False,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert rep1["completed_folds"] == [0]
    assert "canonical" in rep1["zeroshot_oof"]
    # Zero-shot precompute + end of fold training + end of fold inference = 3 cleanups
    assert vram_releases["count"] == 3

    rep2 = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg,
        folds=[0, 1],
        resume=True,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert rep2["completed_folds"] == [0, 1]
    assert rep2["folds"][0]["resumed"] is True
    assert rep2["folds"][1]["resumed"] is False

    # Train rows never receive test chunks and test rows never receive train chunks
    for prompt, cid_str in observed_premises:
        if "tedom" in prompt:
            assert cid_str.startswith("test_c_")
        else:
            assert cid_str.startswith("train_c_")

    # Verify submission CSV and report artifacts
    assert (out_dir / "cv_report.json").is_file()
    assert (out_dir / "oof_logits.npz").is_file()
    assert (out_dir / "test_logits_mean.npz").is_file()
    sub_path = out_dir / "submission.csv"
    with sub_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    validate_submission_rows(rows, [q.question_id for q in test_qs])

    # Verify teacher logit realignment after slot permutation
    orig_q = train_qs[0]
    perm_q = orig_q.model_copy(
        update={
            "options": {
                "A": orig_q.options["C"],
                "B": orig_q.options["A"],
                "C": orig_q.options["B"],
                "D": orig_q.options["D"],
                "E": orig_q.options["E"],
            }
        }
    )
    zs = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    aligned = _align_zeroshot_teacher(perm_q, orig_q, zs)
    np.testing.assert_allclose(aligned, np.array([30.0, 10.0, 20.0, 40.0, 50.0], dtype=np.float32))
    # unused predict_comatch_logits smoke reference
    assert predict_comatch_logits is not None


def test_train_comatch_cli_parser_defaults() -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_comatch_mc_net.py"
    spec = importlib.util.spec_from_file_location("train_comatch_mc_net_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.build_parser().parse_args(["--output-dir", "tmp_comatch_out"])
    assert args.config == Path("configs/experiments/kb_retrieval_v4.yaml")
    assert args.context_cache == Path("artifacts/cache/rag_contexts_v4.jsonl")
    assert args.folds == [0, 1, 2, 3, 4]
    # Unset CLI flags stay None so YAML comatch_training overrides apply cleanly
    assert args.backbone is None
    assert args.epochs is None
    assert args.keep_last_n_layers is None
    assert args.top_k_chunks is None
    assert args.max_length is None
    assert args.max_window_words is None
    assert args.backbone_lr is None
    assert args.head_lr is None
    assert args.gate_lr is None
    assert args.llrd is None
    assert args.grad_accum_steps is None
    assert args.warmup_ratio is None
    assert args.label_smoothing is None
    assert args.beta_kl is None
    assert args.kl_temperature is None
    assert args.cluster_weight_power is None
    assert args.c1_rank_bonus is None
    assert args.resume is False

    from mcq_rag.config.settings import load_config

    large_cfg, _ = load_config("configs/experiments/comatch_large_v4.yaml")
    assert "DeBERTa-v3-large" in str(large_cfg.comatch_training.get("backbone_name", ""))

    custom_args = mod.build_parser().parse_args(
        ["--output-dir", "tmp_comatch_out", "--gate-lr", "5e-3"]
    )
    assert custom_args.gate_lr == pytest.approx(5e-3)


def test_epoch_checkpoint_atomic_resume_and_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab_words = {"evidence"}
    train_qs: list[MCQQuestion] = []
    test_qs: list[MCQQuestion] = []
    cache_entries: list[str] = []

    for idx in range(6):
        gold = OPTION_LETTERS[idx % 5]
        topic = f"ep_topic{idx}"
        vocab_words.add(topic)
        opts: dict[str, Any] = {
            opt: f"epchoice{idx}{opt} {topic if opt == gold else f'epwrong{idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        for v in opts.values():
            vocab_words.update(v.split())
        q = MCQQuestion.from_record(
            {"id": str(idx + 1), "prompt": f"What is {topic}?", **opts, "answer": gold}
        )
        train_qs.append(q)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(q),
                    "chunks": [
                        {
                            "chunk_id": f"ep_c_{idx}",
                            "title": topic,
                            "text": f"{topic} evidence epchoice{idx}{gold}",
                            "rerank_score": 8.0,
                        }
                    ],
                }
            )
        )

    for t_idx in range(2):
        topic = f"ep_te_topic{t_idx}"
        vocab_words.add(topic)
        opts_t: dict[str, Any] = {
            opt: f"epte{t_idx}{opt} {topic if opt == 'A' else f'eptewrong{t_idx}{opt}'}"
            for opt in OPTION_LETTERS
        }
        for v in opts_t.values():
            vocab_words.update(v.split())
        tq = MCQQuestion.from_record(
            {"id": str(t_idx + 1), "prompt": f"What is {topic}?", **opts_t}
        )
        test_qs.append(tq)
        cache_entries.append(
            json.dumps(
                {
                    "sig": question_signature(tq),
                    "chunks": [
                        {
                            "chunk_id": f"ep_tc_{t_idx}",
                            "title": topic,
                            "text": f"{topic} evidence",
                            "rerank_score": 7.0,
                        }
                    ],
                }
            )
        )

    cache_path = tmp_path / "rag_ctx_ep.jsonl"
    cache_path.write_text("\n".join(cache_entries) + "\n", encoding="utf-8")
    ctx_cache = RAGContextCache(cache_path)

    tok = _build_offline_tokenizer(sorted(vocab_words))
    torch.manual_seed(99)
    base_backbone = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)
    base_state = {k: v.clone() for k, v in base_backbone.state_dict().items()}

    def _fresh_backbone(_name: str) -> nn.Module:
        m = _MultiLayerDummyNLIBackbone(hidden_size=16, vocab_size=len(tok.get_vocab()) + 10)
        m.load_state_dict(base_state)
        return m

    monkeypatch.setattr(comatch_mod.AutoTokenizer, "from_pretrained", lambda _n: tok)
    monkeypatch.setattr(comatch_mod.AutoModelForSequenceClassification, "from_pretrained", _fresh_backbone)

    out_dir = tmp_path / "epoch_resume_cv"
    cfg_ep1 = CoMatchTrainingConfig(
        backbone_name="dummy-nli",
        n_splits=2,
        epochs=1,
        keep_last_n_layers=2,
        top_k_chunks=1,
        max_length=64,
        max_window_words=32,
        grad_accum_steps=1,
        seed=42,
    )

    # 1. Run 1 epoch on fold 0 -> saves last_checkpoint.pt + oof_logits.npz + test_logits.npz
    rep_ep1 = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg_ep1,
        folds=[0],
        resume=False,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    fold0_dir = out_dir / "fold_0"
    last_ckpt_path = fold0_dir / "last_checkpoint.pt"
    assert last_ckpt_path.is_file()
    assert not (fold0_dir / "last_checkpoint.pt.tmp").exists()

    ckpt1 = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt1["epoch"] == 1
    assert ckpt1["planned_epochs"] == 1
    assert len(ckpt1["history"]) == 2  # epoch 0 + epoch 1
    assert "optimizer_state_dict" in ckpt1
    assert "scheduler_state_dict" in ckpt1
    assert "rng_bit_generator_state" in ckpt1
    for slot in ckpt1["optimizer_state_dict"]["state"].values():
        for val in slot.values():
            if isinstance(val, torch.Tensor):
                assert val.device.type == "cpu"

    ep1_hist = rep_ep1["folds"][0]["history"]
    assert [h["epoch"] for h in ep1_hist] == [0, 1]
    oof_before = np.load(fold0_dir / "oof_logits.npz", allow_pickle=False)["logits"].copy()

    # 2. Extend to --epochs 2 --resume: must NOT skip fold 0 even though oof/test exist!
    # Also spy on AdamW LRs to verify 0.35x smooth extension schedule
    observed_step_lrs: list[float] = []
    orig_adamw = torch.optim.AdamW

    class _SpyAdamW(orig_adamw):  # type: ignore[misc]
        def step(self, closure: Any = None) -> Any:
            observed_step_lrs.append(float(self.param_groups[0]["lr"]))
            return super().step(closure)

    monkeypatch.setattr(comatch_mod.torch.optim, "AdamW", _SpyAdamW)

    # Count training forward passes in Epoch 2 (fold 0 has 3 train items -> 3 forwards, NOT 6)
    train_forwards = {"count": 0}
    orig_forward = comatch_mod.CoMatchingOptionContrastNet.forward

    def _spy_forward(self_net: Any, *args: Any, **kwargs: Any) -> Any:
        if self_net.training:
            train_forwards["count"] += 1
        return orig_forward(self_net, *args, **kwargs)

    monkeypatch.setattr(comatch_mod.CoMatchingOptionContrastNet, "forward", _spy_forward)

    cfg_ep2 = cfg_ep1.model_copy(update={"epochs": 2})
    rep_ep2 = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg_ep2,
        folds=[0],
        resume=True,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert rep_ep2["folds"][0]["resumed"] is True
    ep2_hist = rep_ep2["folds"][0]["history"]
    assert [h["epoch"] for h in ep2_hist] == [0, 1, 2]
    assert ep2_hist[:2] == ep1_hist
    # Only 1 epoch (3 train examples) ran instead of restarting from Epoch 1 (6 examples)
    assert train_forwards["count"] == 3
    # First step LR in extended schedule is <= 0.35 * gate_lr (3e-3 -> 1.05e-3)
    assert observed_step_lrs[0] == pytest.approx(0.35 * cfg_ep2.gate_lr, rel=1e-5)

    ckpt2 = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt2["epoch"] == 2
    assert ckpt2["planned_epochs"] == 2
    assert len(ckpt2["history"]) == 3

    oof_after = np.load(fold0_dir / "oof_logits.npz", allow_pickle=False)["logits"]
    assert not np.allclose(oof_before, oof_after)

    # 3. Re-running at epochs=2 with --resume now skips cleanly without training
    train_forwards["count"] = 0
    rep_skip = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg_ep2,
        folds=[0],
        resume=True,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert train_forwards["count"] == 0
    assert rep_skip["folds"][0]["resumed"] is True

    # 4. Same-horizon mid-run resume (interrupted at epoch 1 of planned_epochs=2 without oof/test)
    fold1_dir = out_dir / "fold_1"
    fold1_dir.mkdir(parents=True, exist_ok=True)
    # Seed fold 1 with epoch-1 checkpoint planned for 2 epochs
    ckpt_mid = dict(ckpt1)
    ckpt_mid["planned_epochs"] = 2
    torch.save(ckpt_mid, fold1_dir / "last_checkpoint.pt")
    train_forwards["count"] = 0
    rep_mid = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg_ep2,
        folds=[1],
        resume=True,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert train_forwards["count"] == 3
    assert [h["epoch"] for h in rep_mid["folds"][0]["history"]] == [0, 1, 2]

    # 5. Legacy completed fold without last_checkpoint.pt skips cleanly even with higher epochs
    last_ckpt_path.unlink()
    train_forwards["count"] = 0
    cfg_ep3 = cfg_ep1.model_copy(update={"epochs": 3})
    rep_legacy = run_comatch_5fold_cv(
        train_qs,
        test_qs,
        ctx_cache,
        out_dir,
        config=cfg_ep3,
        folds=[0],
        resume=True,
        expected_test_ids=[q.question_id for q in test_qs],
    )
    assert train_forwards["count"] == 0
    assert rep_legacy["folds"][0]["resumed"] is True
