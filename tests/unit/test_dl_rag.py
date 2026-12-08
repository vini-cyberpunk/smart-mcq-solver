"""Offline unit tests for DeBERTaRAGMultipleChoiceNet, context windowing, and training step."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from mcq_rag.schemas import MCQQuestion
from mcq_rag.training.dl_rag import (
    DeBERTaRAGMultipleChoiceNet,
    salient_evidence_window,
    select_option_evidence_pairs,
)


class _TinyDummyBackbone(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
        )
        self.embed = nn.Embedding(64, hidden_size)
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
    assert "Membrane" in pairs[0][0]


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
