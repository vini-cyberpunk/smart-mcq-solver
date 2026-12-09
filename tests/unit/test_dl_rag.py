"""Offline unit tests for DeBERTaRAGMultipleChoiceNet, context windowing, and training step."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

import mcq_rag.training.dl_rag as dl_rag
from mcq_rag.schemas import OPTION_LETTERS, MCQQuestion
from mcq_rag.training.dl_rag import (
    DeBERTaRAGMultipleChoiceNet,
    DeBERTaRAGScorer,
    RAGContextCache,
    extract_option_distinctions,
    question_signature,
    salient_evidence_window,
    select_option_evidence_pairs,
    train_deberta_rag,
)


class _TinyDummyBackbone(nn.Module):
    def __init__(self, hidden_size: int = 32, vocab_size: int = 128) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.classifier = nn.Linear(hidden_size, 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = True,
    ) -> SimpleNamespace:
        del attention_mask, output_hidden_states
        h = self.embed(input_ids).mean(dim=1)  # [B, H]
        logits = self.classifier(h)
        return SimpleNamespace(logits=logits, hidden_states=(h.unsqueeze(1).expand(-1, input_ids.shape[1], -1),))


class _SpyPairTokenizer:
    """Wrap an offline HF fast tokenizer to record truncation kwargs and encoded inputs."""

    def __init__(self, words: list[str]) -> None:
        vocab: dict[str, int] = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "[": 4,
            "Focus": 5,
            ":": 6,
            "]": 7,
        }
        for word in words:
            if word not in vocab:
                vocab[word] = len(vocab)
        tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok_obj.pre_tokenizer = Whitespace()
        tok_obj.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
        )
        self.inner = PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            pad_token="[PAD]",
            unk_token="[UNK]",
            cls_token="[CLS]",
            sep_token="[SEP]",
        )
        self.calls: list[dict[str, Any]] = []

    def __call__(self, pairs: list[tuple[str, str]], **kwargs: Any) -> Any:
        enc = self.inner(pairs, **kwargs)
        self.calls.append({"pairs": pairs, "kwargs": kwargs, "input_ids": enc["input_ids"].clone()})
        return enc


def _split_pair_segments(tokenizer: PreTrainedTokenizerFast, row_ids: torch.Tensor) -> tuple[list[str], list[str]]:
    tokens = tokenizer.convert_ids_to_tokens(row_ids.tolist())
    assert isinstance(tokens, list)
    first_sep = tokens.index("[SEP]")
    second_sep = tokens.index("[SEP]", first_sep + 1)
    return tokens[1:first_sep], tokens[first_sep + 1 : second_sep]


def _assert_only_first_truncated(spy_tok: _SpyPairTokenizer, call: dict[str, Any], max_length: int) -> None:
    assert call["kwargs"]["truncation"] == "only_first"
    assert call["kwargs"]["max_length"] == max_length
    assert call["input_ids"].shape == (10, max_length)
    for pair_idx, (_, hyp) in enumerate(call["pairs"]):
        first_tokens, second_tokens = _split_pair_segments(spy_tok.inner, call["input_ids"][pair_idx])
        assert second_tokens == spy_tok.inner.tokenize(hyp)
        assert "[UNK]" not in second_tokens
        assert len(first_tokens) < 40


def test_salient_window_and_option_evidence_pairs() -> None:
    filler = " ".join(["background"] * 120)
    target_text = f"{filler} passive transport requires no cellular energy while active transport uses ATP {filler}"
    win = salient_evidence_window(target_text, {"passive", "energy", "cellular"}, max_words=25)
    assert "passive" in win and "energy" in win

    q = MCQQuestion(
        question_id="1",
        prompt="How does passive transport differ?",
        options={
            "A": "Uses ATP directly.",
            "B": "Requires no cellular energy.",
            "C": "Moves against gradient only.",
            "D": "Happens only in metals.",
            "E": "Stops osmosis.",
        },
    )
    chunks = [
        {"chunk_id": "c1", "title": "Membrane", "text": target_text, "rerank_score": 5.0},
        {"chunk_id": "c2", "title": "ATP", "text": "Cells produce ATP in mitochondria.", "rerank_score": 2.0},
    ]
    pairs = select_option_evidence_pairs(q, chunks, top_k_chunks=2, max_window_words=25)
    assert len(pairs) == 10
    # Premise (Wikipedia evidence) is first, hypothesis (question + option) is second
    assert "Membrane" in pairs[0][0]
    assert "How does passive transport differ?" in pairs[0][1]
    assert "Uses ATP directly." in pairs[0][1]

    empty_pairs_plain = select_option_evidence_pairs(
        q, [], top_k_chunks=2, max_window_words=25, use_contrastive_focus=False
    )
    assert empty_pairs_plain[0] == ("", "How does passive transport differ? Uses ATP directly.")

    empty_pairs_focus = select_option_evidence_pairs(
        q, [], top_k_chunks=2, max_window_words=25, use_contrastive_focus=True
    )
    assert "[Focus:" in empty_pairs_focus[0][1]


def test_deberta_rag_net_forward_and_backward() -> None:
    backbone = _TinyDummyBackbone(hidden_size=32)
    net = DeBERTaRAGMultipleChoiceNet(backbone, hidden_size=32, interaction_dim=16, num_heads=2)
    input_ids = torch.randint(0, 64, (10, 12))
    attn = torch.ones_like(input_ids)

    logits = net(input_ids, attn, num_options=5, chunks_per_option=2)
    assert logits.shape == (5,)
    loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([1]))
    loss.backward()
    assert net.delta_head.weight.grad is not None


def test_default_max_length_is_384() -> None:
    scorer_params = inspect.signature(DeBERTaRAGScorer.__init__).parameters
    train_params = inspect.signature(train_deberta_rag).parameters
    assert scorer_params["max_length"].default == 384
    assert scorer_params["max_window_words"].default == 220
    assert scorer_params["use_contrastive_focus"].default is False
    assert train_params["max_length"].default == 384
    assert train_params["max_window_words"].default == 220
    assert train_params["use_contrastive_focus"].default is False
    assert train_params["margin_loss_weight"].default == 0.0
    assert train_params["margin"].default == 0.5
    assert train_params["label_smoothing"].default == 0.05

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_dl_rag.py"
    spec = importlib.util.spec_from_file_location("train_dl_rag_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args([])
    assert args.backbone == "cross-encoder/nli-deberta-v3-small"
    assert args.keep_last_n_layers == 2
    assert args.top_k_chunks == 2
    assert args.max_length == 384
    assert args.max_window_words == 220
    assert args.contrastive_focus is False
    assert args.margin_loss_weight == 0.0
    assert args.label_smoothing == 0.05


def _build_long_evidence_question_and_chunks() -> tuple[MCQQuestion, list[dict[str, Any]], list[str]]:
    prompt_words = [f"q{i}" for i in range(5)]
    option_words = {opt: [f"opt{opt}0", f"opt{opt}1", f"opt{opt}2"] for opt in OPTION_LETTERS}
    ev_words_a = [f"evA{i}" for i in range(40)]
    ev_words_b = [f"evB{i}" for i in range(40)]
    question = MCQQuestion(
        question_id="q1",
        prompt=" ".join(prompt_words),
        options={opt: " ".join(words) for opt, words in option_words.items()},
        answer="B",
    )
    chunks = [
        {"chunk_id": "c1", "title": "WikiA", "text": " ".join(ev_words_a), "rerank_score": 5.0},
        {"chunk_id": "c2", "title": "WikiB", "text": " ".join(ev_words_b), "rerank_score": 3.0},
    ]
    vocab_words = (
        prompt_words
        + [w for ws in option_words.values() for w in ws]
        + ["WikiA", "WikiB"]
        + ev_words_a
        + ev_words_b
    )
    return question, chunks, vocab_words


def test_score_cached_truncates_only_first_evidence() -> None:
    question, chunks, vocab_words = _build_long_evidence_question_and_chunks()
    spy_tok = _SpyPairTokenizer(vocab_words)
    backbone = _TinyDummyBackbone(hidden_size=32, vocab_size=128)
    net = DeBERTaRAGMultipleChoiceNet(backbone, hidden_size=32, interaction_dim=16, num_heads=2)
    scorer = DeBERTaRAGScorer(net, spy_tok, top_k_chunks=2, max_length=24, max_window_words=60)
    assert DeBERTaRAGScorer(net, spy_tok).max_length == 384

    pred = scorer.score_cached(question, chunks)
    assert pred.is_valid_output
    assert len(spy_tok.calls) == 1
    _assert_only_first_truncated(spy_tok, spy_tok.calls[0], max_length=24)


def test_train_deberta_rag_truncates_only_first_evidence(tmp_path: Path, monkeypatch: Any) -> None:
    question, chunks, vocab_words = _build_long_evidence_question_and_chunks()
    spy_tok = _SpyPairTokenizer(vocab_words)
    backbone = _TinyDummyBackbone(hidden_size=32, vocab_size=128)

    cache_path = tmp_path / "rag_ctx.jsonl"
    cache_path.write_text(
        json.dumps({"sig": question_signature(question), "chunks": chunks}) + "\n",
        encoding="utf-8",
    )
    ctx_cache = RAGContextCache(cache_path)

    scheduler_calls: list[dict[str, int]] = []
    real_get_scheduler = dl_rag.get_cosine_schedule_with_warmup

    def _spy_scheduler(optimizer: Any, *, num_warmup_steps: int, num_training_steps: int) -> Any:
        scheduler_calls.append(
            {"num_warmup_steps": num_warmup_steps, "num_training_steps": num_training_steps}
        )
        return real_get_scheduler(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )

    monkeypatch.setattr(dl_rag.AutoTokenizer, "from_pretrained", lambda _name: spy_tok)
    monkeypatch.setattr(dl_rag.AutoModelForSequenceClassification, "from_pretrained", lambda _name: backbone)
    monkeypatch.setattr(dl_rag, "get_cosine_schedule_with_warmup", _spy_scheduler)

    out_dir = tmp_path / "model_out"
    summary = train_deberta_rag(
        train_questions=[question],
        val_canonical=[question],
        context_cache=ctx_cache,
        output_dir=out_dir,
        backbone_name="unused-local-stub",
        epochs=10,
        keep_last_n_layers=2,
        grad_accum_steps=1,
        top_k_chunks=2,
        max_length=24,
        max_window_words=12,
        use_contrastive_focus=True,
        margin_loss_weight=0.2,
        margin=0.5,
        seed=7,
    )

    assert scheduler_calls == [{"num_warmup_steps": 1, "num_training_steps": 10}]
    assert len(spy_tok.calls) == 21  # zero-shot val + 10*(train step + val)
    assert all(math.isfinite(entry["train_loss"]) for entry in summary["history"] if "train_loss" in entry)
    for call in spy_tok.calls:
        _assert_only_first_truncated(spy_tok, call, max_length=24)
        for premise, hyp in call["pairs"]:
            assert len(premise.split()) <= 13  # title ("WikiA:") + <= 12 window words
            assert "[Focus:" in hyp

    ckpt = torch.load(summary["checkpoint"], map_location="cpu", weights_only=False)
    assert ckpt["max_length"] == 24
    assert ckpt["max_window_words"] == 12
    assert ckpt["use_contrastive_focus"] is True
    assert ckpt["label_smoothing"] == 0.05


def test_extract_option_distinctions_and_contrastive_focus_toggle() -> None:
    q = MCQQuestion(
        question_id="near_dup",
        prompt="Which thermodynamic process matches?",
        options={
            "A": "The physical process where total energy stays constant.",
            "B": "The adiabatic process where total energy stays constant.",
            "C": "The complex process where total energy stays constant.",
            "D": "The reversible process where total energy stays constant.",
            "E": "The standard process where total energy stays constant.",
        },
        answer="B",
    )
    distinctions = extract_option_distinctions(q.options)
    assert distinctions["A"] == "physical"
    assert "adiabatic" in distinctions["B"]
    assert "complex" in distinctions["C"]
    for opt in OPTION_LETTERS:
        for shared in ("process", "where", "total", "energy", "stays", "constant"):
            assert shared not in distinctions[opt].lower()
    chunks = [
        {"chunk_id": "c1", "title": "Thermo", "text": "An adiabatic process transfers no heat.", "rerank_score": 4.0}
    ]
    pairs_on = select_option_evidence_pairs(q, chunks, top_k_chunks=1, use_contrastive_focus=True)
    pairs_off = select_option_evidence_pairs(q, chunks, top_k_chunks=1, use_contrastive_focus=False)

    assert "[Focus: adiabatic]" in pairs_on[1][1]
    assert "[Focus:" not in pairs_off[1][1]
    assert pairs_off[1][1] == "Which thermodynamic process matches? The adiabatic process where total energy stays constant."


def test_dual_channel_nli_does_not_mask_contradiction_behind_neutral() -> None:
    class _FixedNLILogitsBackbone(nn.Module):
        def __init__(self, preset_logits: torch.Tensor, hidden_size: int = 16) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=hidden_size,
                num_hidden_layers=1,
                label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
            )
            self.register_buffer("preset_logits", preset_logits)
            self.hidden_size = hidden_size

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            output_hidden_states: bool = True,
        ) -> SimpleNamespace:
            del attention_mask, output_hidden_states
            batch = input_ids.shape[0]
            h = torch.zeros(batch, input_ids.shape[1], self.hidden_size, dtype=torch.float32)
            return SimpleNamespace(logits=self.preset_logits, hidden_states=(h,))

    neutral = [-5.0, -5.0, 5.0]  # [contra, entail, neutral]
    contra = [5.0, -5.0, -5.0]
    preset = torch.tensor(
        [
            neutral,
            contra,  # Option 0: neutral + strong contradiction
            neutral,
            neutral,  # Option 1: neutral + neutral
            neutral,
            neutral,
            neutral,
            neutral,
            neutral,
            neutral,
        ],
        dtype=torch.float32,
    )
    net = DeBERTaRAGMultipleChoiceNet(_FixedNLILogitsBackbone(preset), hidden_size=16, interaction_dim=8, num_heads=2)
    dummy_ids = torch.zeros((10, 4), dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)
    with torch.no_grad():
        scores = net(dummy_ids, dummy_mask, num_options=5, chunks_per_option=2)
    assert scores[0] < scores[1]


def test_salient_evidence_window_prefers_rare_boost_tokens() -> None:
    filler = " ".join(["background"] * 50)
    common_region = "process energy"
    rare_region = "adiabatic"
    text = f"{common_region} {filler} {rare_region} {filler}"

    query_tokens = {"process", "energy", "adiabatic"}
    win_unboosted = salient_evidence_window(text, query_tokens, max_words=20, boost_tokens=None)
    assert "process" in win_unboosted
    assert "adiabatic" not in win_unboosted

    win_boosted = salient_evidence_window(
        text,
        query_tokens,
        max_words=20,
        boost_tokens={"adiabatic"},
        boost_weight=3.0,
    )
    assert "adiabatic" in win_boosted
    assert "process" not in win_boosted
