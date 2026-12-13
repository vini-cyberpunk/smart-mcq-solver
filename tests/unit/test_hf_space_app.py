"""Offline CPU unit tests for spaces/smart-mcq-solver standalone app components."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

SPACE_DIR = Path(__file__).resolve().parents[2] / "spaces" / "smart-mcq-solver"
if str(SPACE_DIR) not in sys.path:
    sys.path.insert(0, str(SPACE_DIR))

from deploy import collect_upload_files  # noqa: E402
from deploy import main as deploy_main  # noqa: E402
from model_engine import (  # noqa: E402
    OPTION_LETTERS,
    CoMatchingOptionContrastNet,
    combine_v34c_predictions,
    format_gemma4_mcq_prompt,
    load_comatch_encoder_cpu,
    resolve_gguf_option_token_ids,
    score_comatch_cpu,
    score_gemma4_gguf_cpu,
)
from rag_engine import (  # noqa: E402
    WikipediaRetriever,
    extract_wiki_search_queries,
    tokenize_lexical,
)


def _dummy_deberta_nli() -> DebertaV2ForSequenceClassification:
    cfg = DebertaV2Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=3,
    )
    cfg.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
    cfg.label2id = {"contradiction": 0, "neutral": 1, "entailment": 2}
    cfg.sep_token_id = 2
    return DebertaV2ForSequenceClassification(cfg).float()


class _FakeTransformerTokenizer:
    sep_token_id = 2

    def __call__(
        self,
        pairs: list[tuple[str, str]],
        *,
        padding: bool = True,
        truncation: str = "only_first",
        max_length: int = 512,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, max_length, return_tensors
        b = len(pairs)
        ids = torch.randint(3, 100, (b, 16))
        ids[:, 0] = 1
        ids[:, 8] = 2
        ids[:, 15] = 2
        tt = torch.zeros_like(ids)
        tt[:, 9:] = 1
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "token_type_ids": tt}


class _FakeLlamaGGUF:
    """Minimal Llama mock mimicking `logits_all=False` eval + single-token lookup."""

    def __init__(self, option_bias: dict[str, float] | None = None) -> None:
        self._opt_ids = {letter: 500 + idx for idx, letter in enumerate(OPTION_LETTERS)}
        self._vocab = 600
        self._bias = option_bias or {}
        self.metadata = {"tokenizer.chat_template": "<|turn>user\n<|turn>model\n"}
        self.eval_logits: list[np.ndarray] = []

    def n_ctx(self) -> int:
        return 2048

    def n_vocab(self) -> int:
        return self._vocab

    def tokenize(self, data: bytes, add_bos: bool = False, special: bool = False) -> list[int]:
        del add_bos, special
        txt = data.decode("utf-8", errors="ignore")
        if txt in self._opt_ids:
            return [self._opt_ids[txt]]
        # Encode prompt deterministically while letting scorer inspect option slots
        self._last_prompt = txt
        return [1, 2, 3, 4]

    def reset(self) -> None:
        self.eval_logits = []

    def eval(self, tokens: list[int]) -> None:
        del tokens
        logits = np.zeros(self._vocab, dtype=np.float32)
        for line in self._last_prompt.splitlines():
            for letter in OPTION_LETTERS:
                if line.startswith(f"{letter}. "):
                    # Semantic score based on payload text + explicit positional bias for slot
                    payload = line[3:]
                    base = 8.0 if "True physical statement" in payload else 1.0
                    logits[self._opt_ids[letter]] = base + float(self._bias.get(letter, 0.0))
        self.eval_logits = [logits]


def test_rag_engine_search_chunking_and_fallback() -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"title": "Spin valve"}]}})
        if params.get("prop") == "extracts|info":
            body = ("A spin valve contains an antiferromagnetic pinning layer below its blocking temperature. " * 45).strip()
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "42": {
                                "pageid": 42,
                                "title": "Spin valve",
                                "fullurl": "https://en.wikipedia.org/wiki/Spin_valve",
                                "extract": body,
                            }
                        }
                    }
                },
            )
        return httpx.Response(404)

    prompt = "Which statement describes the blocking temperature of a spin\u2011valve ρ?"
    options = {
        "A": "Spin valve blocking temperature pins magnetic orientation",
        "B": "Unrelated insulator dielectric gap",
        "C": "Unrelated acoustic wave damping",
        "D": "Unrelated biochemical enzyme",
        "E": "Unrelated planetary albedo",
    }
    queries = extract_wiki_search_queries(prompt, options)
    assert any("spin-valve" in q.lower() for q in queries)
    assert "ρ" in tokenize_lexical(prompt)

    retriever = WikipediaRetriever(transport=httpx.MockTransport(_mock_handler))
    try:
        chunks, meta = retriever.retrieve(prompt, options, top_k=5)
    finally:
        retriever.close()
    assert len(chunks) >= 2
    assert chunks[0]["title"] == "Spin valve"
    assert chunks[0]["url"] == "https://en.wikipedia.org/wiki/Spin_valve"
    assert meta["num_articles"] == 1

    # Network error graceful fallback returns empty list instead of raising
    def _fail_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(503)

    failing = WikipediaRetriever(max_retries=1, transport=httpx.MockTransport(_fail_handler))
    try:
        empty_chunks, fail_meta = failing.retrieve(prompt, options)
    finally:
        failing.close()
    assert empty_chunks == []
    assert fail_meta["errors"]


def test_comatch_int8_loading_and_inference(tmp_path: Path) -> None:
    backbone = _dummy_deberta_nli()
    net = CoMatchingOptionContrastNet(backbone, num_mix_layers=2, contrast_dim=16, sep_token_id=2).float()
    delta = {k: v.detach().cpu().half() for k, v in net.named_parameters() if not k.startswith("backbone.")}
    ckpt_path = tmp_path / "best_delta.pt"
    torch.save(
        {
            "backbone_name": "dummy-deberta",
            "num_mix_layers": 2,
            "contrast_dim": 16,
            "num_dropout_samples": 5,
            "dropout": 0.2,
            "sep_token_id": 2,
            "top_k_chunks": 3,
            "max_length": 128,
            "max_window_words": 60,
            "c1_rank_bonus": 0.15,
            "delta_state_dict": delta,
        },
        ckpt_path,
    )

    bundle = load_comatch_encoder_cpu(
        ckpt_path,
        quantize_int8=True,
        backbone=_dummy_deberta_nli(),
        tokenizer=_FakeTransformerTokenizer(),
    )
    assert bundle.quantized_int8 is True
    assert bundle.top_k_chunks == 3
    logits, elapsed = score_comatch_cpu(
        bundle,
        "What is the spin valve blocking temperature?",
        {letter: f"Choice {letter}" for letter in OPTION_LETTERS},
        [{"title": "Spin valve", "text": "Blocking temperature explanation.", "rerank_score": 0.9}],
    )
    assert logits.shape == (5,)
    assert np.all(np.isfinite(logits))
    assert elapsed >= 0.0


def test_gemma4_gguf_prompt_tta_and_v34c_calibration() -> None:
    prompt_str = format_gemma4_mcq_prompt(
        "What causes the phenomenon?",
        {letter: f"Opt {letter}" for letter in OPTION_LETTERS},
        [{"title": "Topic", "text": "Reference extract text."}],
    )
    assert "<|turn>model\n<|channel>thought\n<channel|>" in prompt_str

    fake_llm = _FakeLlamaGGUF(option_bias={"A": 0.5, "B": -0.2, "C": 0.1, "D": -0.3, "E": -0.1})
    assert resolve_gguf_option_token_ids(fake_llm) == [500, 501, 502, 503, 504]

    opts = {
        letter: ("True physical statement" if letter == "D" else f"Distractor {letter}")
        for letter in OPTION_LETTERS
    }
    # Full 5-shift cyclic TTA cancels arbitrary slot bias completely
    scores, elapsed = score_gemma4_gguf_cpu(
        fake_llm,
        "Select true mechanism:",
        opts,
        [{"title": "Physics", "text": "Background text."}],
        tta_shifts=(0, 1, 2, 3, 4),
    )
    assert int(np.argmax(scores)) == 3
    assert elapsed >= 0.0

    # Fast single-shift path on v34c blend produces exact Top-3 probabilities summing to 1.0
    comatch_l = np.array([0.2, 0.1, 0.5, 4.0, -0.3])
    gemma_l = np.array([1.0, 0.5, 2.0, 7.0, 0.2])
    ens = combine_v34c_predictions(comatch_l, opts, gemma4_logits=gemma_l)
    assert ens["ranked"][0]["letter"] == "D"
    assert len(ens["top3_string"].split()) == 3
    assert abs(sum(ens["ensemble_probs"].values()) - 1.0) < 1e-6


def test_space_readme_frontmatter_dockerfile_and_deploy_dry_run(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readme = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n")
    assert "sdk: docker" in readme
    assert "app_port: 7860" in readme
    assert "sdk_version:" not in readme
    assert "app_file:" not in readme

    assert not (SPACE_DIR / "packages.txt").exists()

    reqs = (SPACE_DIR / "requirements.txt").read_text(encoding="utf-8")
    assert "https://download.pytorch.org/whl/cpu" in reqs
    assert "https://abetlen.github.io/llama-cpp-python/whl/cpu" in reqs
    assert "llama-cpp-python>=0.3.34" in reqs

    dockerfile = (SPACE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in dockerfile
    assert "USER user" in dockerfile
    assert "EXPOSE 7860" in dockerfile
    assert "--server.port=7860" in dockerfile
    assert "--server.enableCORS=false" in dockerfile
    assert "--server.enableXsrfProtection=false" in dockerfile
    assert dockerfile.index("pip install --no-cache-dir -r /tmp/requirements.txt") < dockerfile.index("USER user")

    files = collect_upload_files(SPACE_DIR)
    rel_names = {p.as_posix() for p in files}
    assert {"Dockerfile", "README.md", "app.py", "rag_engine.py", "model_engine.py", "requirements.txt"} <= rel_names
    assert "deploy.py" not in rel_names

    monkeypatch.setattr(sys, "argv", ["deploy.py", "--dry-run"])
    deploy_main()
    out = capsys.readouterr().out
    assert "[DRY-RUN]" in out
    assert "SDK: docker" in out
    assert "Dockerfile" in out
    assert "vini-cyberpunk/smart-mcq-solver" in out
    assert "app.py" in out
    assert json.loads(json.dumps({"files": sorted(rel_names)}))["files"]
