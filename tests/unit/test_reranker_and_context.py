"""Unit tests for reranking, context assembly, strict parsing, providers, and metrics."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from mcq_rag.config.settings import EnvSettings, GenerationConfig, RerankingConfig
from mcq_rag.evaluation.metrics import (
    compute_mcq_metrics,
    compute_retrieval_metrics,
    score_single_map3,
)
from mcq_rag.evaluation.rag_eval import evaluate_rag_groundedness
from mcq_rag.generation.parser import (
    format_top3,
    parse_mcq_output,
    parse_pairwise_verify_output,
    validate_citations,
)
from mcq_rag.generation.providers import (
    GeminiMCQOutput,
    GeminiProvider,
    GoogleGenAIProvider,
    GroqProvider,
    OpenAICompatibleProvider,
)
from mcq_rag.reranking.reranker import (
    ContextAssembler,
    CrossEncoderReranker,
    LexicalOverlapReranker,
    apply_reranking,
)
from mcq_rag.schemas import Chunk, MCQPrediction, MCQQuestion, RetrievedChunk


def test_context_assembler_dedup_diversity_and_budget() -> None:
    c1 = Chunk(chunk_id="d1_c0", doc_id="d1", title="Doc 1", chunk_index=0, text="Alpha beta gamma delta epsilon.", word_count=5)
    c1_dup = Chunk(chunk_id="d1_c1", doc_id="d1", title="Doc 1", chunk_index=1, text="Alpha beta gamma delta epsilon.", word_count=5)
    c1_other = Chunk(chunk_id="d1_c2", doc_id="d1", title="Doc 1", chunk_index=2, text="Distinct second passage in doc one.", word_count=6)
    c2 = Chunk(chunk_id="d2_c0", doc_id="d2", title="Doc 2", chunk_index=0, text="Completely unrelated astronomy topic passage.", word_count=5)

    ranked = [
        RetrievedChunk(chunk=c1, score=5.0, rank=1, retriever_name="test"),
        RetrievedChunk(chunk=c1_dup, score=4.9, rank=2, retriever_name="test"),
        RetrievedChunk(chunk=c1_other, score=4.5, rank=3, retriever_name="test"),
        RetrievedChunk(chunk=c2, score=4.0, rank=4, retriever_name="test"),
    ]
    assembler = ContextAssembler(RerankingConfig(top_n_context=3, max_chunks_per_doc=2, max_context_words=50))
    ctx, selected, cite_map = assembler.assemble(ranked)
    selected_ids = [s.chunk.chunk_id for s in selected]
    assert selected_ids == ["d1_c0", "d1_c2", "d2_c0"]
    assert "[C1]" in ctx and "[C3]" in ctx
    assert "C1" in cite_map and "d1_c0" in cite_map

    # Once a top chunk is selected, subsequent chunks below min_rerank_score are filtered out
    scored = [
        RetrievedChunk(chunk=c1, score=5.0, rerank_score=4.2, rank=1, retriever_name="test"),
        RetrievedChunk(chunk=c1_other, score=4.5, rerank_score=-2.0, rank=2, retriever_name="test"),
        RetrievedChunk(chunk=c2, score=4.0, rerank_score=0.5, rank=3, retriever_name="test"),
    ]
    strict_assembler = ContextAssembler(
        RerankingConfig(top_n_context=3, max_chunks_per_doc=2, max_context_words=50, min_rerank_score=-0.5)
    )
    _, strict_selected, _ = strict_assembler.assemble(scored)
    assert [s.chunk.chunk_id for s in strict_selected] == ["d1_c0", "d2_c0"]


def test_strict_parser_never_mines_english_words_or_invents_abc() -> None:
    # Prose with A,B,C,D,E letters inside words MUST NOT become ranked options!
    prose = "Based on the evidence, I cannot determine a reliable answer."
    parsed_prose = parse_mcq_output(prose)
    assert not parsed_prose.is_valid
    assert parsed_prose.ranked_options == []
    assert format_top3(parsed_prose.ranked_options, backfill_for_submission=False) == ""

    empty = parse_mcq_output("")
    assert not empty.is_valid
    assert format_top3(empty.ranked_options, backfill_for_submission=True) == "A B C"

    valid_json = parse_mcq_output(
        '```json\n{"ranked_options": ["C", "A", "C", "B"], "evidence_sufficient": true, '
        '"cited_chunk_ids": ["C1", "C9"], "rationale": "Dust causes reddening."}\n```'
    )
    assert valid_json.is_valid
    assert valid_json.parse_method == "json"
    assert valid_json.ranked_options == ["C", "A", "B"]

    valid_cites, cite_rate = validate_citations(valid_json.cited_chunk_ids, {"C1", "C2"})
    assert valid_cites == ["C1"]
    assert cite_rate == 0.5

    fallback = parse_mcq_output("Answer: D B E")
    assert fallback.is_valid
    assert fallback.parse_method == "strict_fallback"
    assert fallback.ranked_options == ["D", "B", "E"]


def test_providers_validate_credentials_and_retry() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider(GenerationConfig(provider="gemini"), EnvSettings(GEMINI_API_KEY=None, GOOGLE_API_KEY=None))

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqProvider(GenerationConfig(provider="groq"), EnvSettings(GROQ_API_KEY=None))

    gemini_attempts = {"n": 0}
    gemini_sleeps: list[float] = []

    def gemini_handler(req: httpx.Request) -> httpx.Response:
        gemini_attempts["n"] += 1
        assert req.headers.get("x-goog-api-key") == "test-gemini-key"
        if gemini_attempts["n"] == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2s"}],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": '{"ranked_options": ["C", "A", "B"]}'},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 9, "totalTokenCount": 24},
            },
        )

    fake_clock = {"t": 0.0}

    def advance_sleep(secs: float) -> None:
        gemini_sleeps.append(secs)
        fake_clock["t"] += secs

    gemini_provider = GeminiProvider(
        config=GenerationConfig(
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            max_retries=2,
            requests_per_minute=2.0,
        ),
        env=EnvSettings(GEMINI_API_KEY="test-gemini-key"),
        transport=httpx.MockTransport(gemini_handler),
        clock=lambda: fake_clock["t"],
        sleep_fn=advance_sleep,
    )
    g_resp = gemini_provider.generate([
        {"role": "system", "content": "Answer JSON."},
        {"role": "user", "content": "Question"},
    ])
    assert gemini_attempts["n"] == 2
    assert gemini_sleeps[0] == pytest.approx(3.5)  # 2.0s RetryInfo + 1.5s safety margin
    assert g_resp.total_tokens == 24
    assert '"C"' in g_resp.content
    # Third call in the same 61s window triggers proactive RPM throttle sleep
    gemini_provider.generate([{"role": "user", "content": "Second"}])
    assert len(gemini_sleeps) == 2 and gemini_sleeps[1] > 50.0

    attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ranked_options": ["B", "A", "C"]}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )

    provider = OpenAICompatibleProvider(
        config=GenerationConfig(provider="openai_compatible", model_name="local-qwen", max_retries=2),
        env=EnvSettings(),
        transport=httpx.MockTransport(handler),
    )
    resp = provider.generate([{"role": "user", "content": "hi"}])
    assert attempts["n"] == 2
    assert resp.total_tokens == 20
    assert '"B"' in resp.content


def test_official_google_genai_provider_uses_pydantic_schema() -> None:
    from google.genai import types

    class FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> object:
            assert model == "gemini-3.5-flash-lite"
            assert "Question" in contents
            assert isinstance(config, types.GenerateContentConfig)
            assert config.response_mime_type == "application/json"
            assert config.response_schema is GeminiMCQOutput
            return SimpleNamespace(
                parsed=GeminiMCQOutput(
                    rationale="Supported by the evidence",
                    evidence_sufficient=True,
                    cited_chunk_ids=["C1"],
                    ranked_options=["C", "A", "B"],
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12,
                    candidates_token_count=8,
                    total_token_count=20,
                ),
            )

    class FakeClient:
        models = FakeModels()

    provider = GoogleGenAIProvider(
        GenerationConfig(provider="gemini", model_name="gemini-3.5-flash-lite"),
        EnvSettings(GEMINI_API_KEY="test-gemini-key"),
        client=FakeClient(),
    )
    response = provider.generate(
        [
            {"role": "system", "content": "Answer as JSON."},
            {"role": "user", "content": "Question: What is this?"},
        ]
    )
    assert response.provider_name == "gemini"
    assert response.total_tokens == 20
    assert '"ranked_options":["C","A","B"]' in response.content

    with pytest.raises(ValueError, match="distinct"):
        GeminiMCQOutput(ranked_options=["A", "A", "B"])


def test_metrics_and_groundedness_calculations() -> None:
    assert score_single_map3("B", ["A", "B", "C"]) == pytest.approx(0.5)
    assert score_single_map3("B", ["B", "B", "B"]) == pytest.approx(1.0)
    assert score_single_map3("E", ["A", "B", "C"]) == pytest.approx(0.0)

    qs = [
        MCQQuestion(question_id="1", prompt="What is reddening?", options={k: f"opt {k}" for k in "ABCDE"}, answer="C"),
        MCQQuestion(question_id="2", prompt="What is fusion?", options={k: f"opt {k}" for k in "ABCDE"}, answer="A"),
    ]
    preds = [
        MCQPrediction(
            question_id="1",
            ranked_options=["B", "C", "A"],
            formatted_top3="B C A",
            is_valid_output=True,
            cited_chunk_ids=["C1"],
            valid_citations=["C1"],
            citation_validity=1.0,
            latency_ms=10.0,
        ),
        MCQPrediction(
            question_id="2",
            ranked_options=[],
            formatted_top3="",
            is_valid_output=False,
            parse_method="invalid",
            latency_ms=20.0,
        ),
    ]
    metrics = compute_mcq_metrics(qs, preds)
    assert metrics["map3"] == pytest.approx(0.25)
    assert metrics["recall@3"] == pytest.approx(metrics["top3_accuracy"])
    assert metrics["invalid_output_rate"] == pytest.approx(0.5)
    assert metrics["mean_citation_validity"] == pytest.approx(1.0)

    ret = compute_retrieval_metrics(
        qrels={"1": {"d1", "d2"}},
        retrieved_ids={"1": ["d1", "d1", "d3", "d2"]},  # duplicate d1 must deduplicate
        ks=[1, 3],
    )
    assert ret["recall@1"] == pytest.approx(0.5)
    assert ret["recall@3"] == pytest.approx(1.0)
    assert ret["precision@3"] == pytest.approx(2.0 / 3.0, rel=1e-3)
    assert ret["mrr"] == pytest.approx(1.0)

    rag_eval = evaluate_rag_groundedness(qs, preds)
    assert "faithfulness_lexical_support" in rag_eval


def test_finalize_prediction_respects_abstain_on_low_evidence_flag() -> None:
    from mcq_rag.workflows.pipeline import finalize_llm_prediction

    q = MCQQuestion(
        question_id="1",
        prompt="What causes dust reddening?",
        options={k: f"Option {k}" for k in "ABCDE"},
        answer="C",
    )
    raw = '{"ranked_options": ["C", "A", "B"], "evidence_sufficient": false, "cited_chunk_ids": [], "rationale": "Partial evidence"}'
    forced_rank = finalize_llm_prediction(
        question=q,
        raw_content=raw,
        selected_chunks=[],
        citation_map={},
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        estimated_cost_usd=0.0,
        latency_ms=5.0,
        used_query="dust",
        abstain_on_low_evidence=False,
    )
    assert not forced_rank.abstained
    assert compute_mcq_metrics([q], [forced_rank])["map3"] == pytest.approx(1.0)

    abstained_pred = finalize_llm_prediction(
        question=q,
        raw_content=raw,
        selected_chunks=[],
        citation_map={},
        prompt_tokens=10,
        completion_tokens=10,
        total_tokens=20,
        estimated_cost_usd=0.0,
        latency_ms=5.0,
        used_query="dust",
        abstain_on_low_evidence=True,
    )
    assert abstained_pred.abstained
    assert compute_mcq_metrics([q], [abstained_pred])["map3"] == pytest.approx(0.0)


def test_gemini_daily_quota_fails_over_without_retry_sleep() -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if "gemini-3.5-flash-lite" in str(req.url):
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded: Generate content requests per day limit exceeded on Free Tier",
                        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "75s"}],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ranked_options": ["D", "A", "B"]}'}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
        )

    provider = GeminiProvider(
        config=GenerationConfig(
            provider="gemini",
            model_name="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite"],
            max_retries=4,
        ),
        env=EnvSettings(GEMINI_API_KEY="test-gemini-key"),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    )
    resp = provider.generate([{"role": "user", "content": "hi"}])
    assert provider.model_name == "gemini-3.1-flash-lite"
    assert resp.model_name == "gemini-3.1-flash-lite"
    assert sleeps == []
    assert len(calls) == 2


def test_parser_extracts_final_json_after_cot_braces() -> None:
    raw = (
        'Thinking: compare {"example": 1} first.\n'
        'Then finalize:\n{"rationale": "Matches C1", "evidence_sufficient": true, '
        '"cited_chunk_ids": ["C1"], "ranked_options": ["D", "B", "A"]}'
    )
    parsed = parse_mcq_output(raw)
    assert parsed.is_valid
    assert parsed.parse_method == "json"
    assert parsed.ranked_options == ["D", "B", "A"]


def test_gemini_payload_thinking_config_per_model_family() -> None:
    env = EnvSettings(GEMINI_API_KEY="test-gemini-key")
    flash = GeminiProvider(
        config=GenerationConfig(provider="gemini", model_name="gemini-3.8-flash", thinking_budget=512),
        env=env,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
    )
    assert flash._build_payload([{"role": "user", "content": "hi"}], True)["generationConfig"]["thinkingConfig"] == {
        "thinkingBudget": 512
    }

    gemma = GeminiProvider(
        config=GenerationConfig(provider="gemini", model_name="gemma-4-26b-a4b-it", thinking_budget=512),
        env=env,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
    )
    assert gemma._build_payload([{"role": "user", "content": "hi"}], True)["generationConfig"]["thinkingConfig"] == {
        "thinkingLevel": "MINIMAL"
    }

    lite = GeminiProvider(
        config=GenerationConfig(provider="gemini", model_name="gemini-3.5-flash-lite", thinking_budget=512),
        env=env,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={})),
    )
    assert "thinkingConfig" not in lite._build_payload([{"role": "user", "content": "hi"}], True)["generationConfig"]


def test_dual_fusion_reranking_and_pairwise_verify_parser() -> None:
    c1 = Chunk(chunk_id="d1_c0", doc_id="d1", title="Topic", chunk_index=0, text="Alpha general overview definition.", word_count=4)
    c2 = Chunk(chunk_id="d1_c1", doc_id="d1", title="Topic", chunk_index=1, text="Detailed 0.782343 MeV numerical constraint mechanism.", word_count=6)
    ranked_input = [
        RetrievedChunk(chunk=c1, score=1.0, rank=1, retriever_name="hybrid"),
        RetrievedChunk(chunk=c2, score=1.0, rank=2, retriever_name="hybrid"),
    ]
    cfg = RerankingConfig(rerank_query_mode="dual_fusion", dual_clean_weight=0.5)
    fused = apply_reranking(
        LexicalOverlapReranker(),
        clean_query="What is Alpha?",
        option_query="What is Alpha? 0.782343 MeV constraint",
        candidates=ranked_input,
        config=cfg,
    )
    assert len(fused) == 2
    assert fused[0].rerank_score is not None

    winner, conf = parse_pairwise_verify_output('{"winner": "D", "confidence": "high"}', "B", "D")
    assert (winner, conf) == ("D", "high")
    bad_winner, _ = parse_pairwise_verify_output('{"winner": "E", "confidence": "high"}', "B", "D")
    assert bad_winner is None


def test_gemini_transient_503_cools_down_and_recovers_primary() -> None:
    clock = {"t": 100.0}

    def handler(req: httpx.Request) -> httpx.Response:
        if "gemini-3.1-flash-lite" in str(req.url) and "preview" not in str(req.url) and clock["t"] < 150.0:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ranked_options": ["A", "B", "C"]}'}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 5, "totalTokenCount": 10},
            },
        )

    provider = GeminiProvider(
        config=GenerationConfig(
            provider="gemini",
            model_name="gemini-3.1-flash-lite",
            fallback_models=["gemini-3.1-flash-lite-preview"],
            max_retries=3,
        ),
        env=EnvSettings(GEMINI_API_KEY="test-gemini-key"),
        transport=httpx.MockTransport(handler),
        clock=lambda: clock["t"],
        sleep_fn=lambda _: None,
    )
    r1 = provider.generate([{"role": "user", "content": "q1"}])
    assert r1.model_name == "gemini-3.1-flash-lite-preview"
    clock["t"] = 450.0  # past 300s cooldown
    r2 = provider.generate([{"role": "user", "content": "q2"}])
    assert r2.model_name == "gemini-3.1-flash-lite"


def test_cross_encoder_reranker_cpu_safe_and_cuda_fp16(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import numpy as np
    import torch

    calls: list[dict[str, object]] = []

    class FakeCrossEncoder:
        def __init__(self, model_name: str, device: str | None = None) -> None:
            self.model_name = model_name
            self.device = device
            self.half_called = False

        def half(self) -> FakeCrossEncoder:
            self.half_called = True
            return self

        def predict(
            self,
            pairs: list[tuple[str, str]],
            batch_size: int = 32,
            show_progress_bar: bool = False,
        ) -> np.ndarray:
            calls.append({"device": self.device, "batch_size": batch_size, "n_pairs": len(pairs)})
            return np.linspace(0.9, 0.1, len(pairs), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Even if use_fp16=True is requested on CPU, CPU stays FP32-safe
    cpu_rr = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", use_fp16=True, batch_size=16)
    assert cpu_rr.device == "cpu"
    assert cpu_rr.use_fp16 is False
    assert cpu_rr.model.half_called is False

    c1 = Chunk(chunk_id="d1_c0", doc_id="d1", title="Spin valve", chunk_index=0, text="GMR device.", word_count=2)
    c2 = Chunk(chunk_id="d2_c0", doc_id="d2", title="Other", chunk_index=0, text="Irrelevant.", word_count=1)
    cands = [
        RetrievedChunk(chunk=c1, score=1.0, rank=1, retriever_name="hybrid"),
        RetrievedChunk(chunk=c2, score=0.5, rank=2, retriever_name="hybrid"),
    ]
    out_cpu = cpu_rr.rerank_dual("spin valve", "spin valve gmr", cands, clean_weight=0.55)
    assert len(out_cpu) == 2
    assert calls[-1]["batch_size"] == 16

    # On CUDA, half precision and autocast path are activated cleanly
    autocast_devices: list[str] = []

    class DummyAutocast:
        def __init__(self, device_type: str, **kwargs: object) -> None:
            del kwargs
            autocast_devices.append(device_type)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.amp, "autocast", DummyAutocast)

    cuda_rr = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", batch_size=24)
    assert cuda_rr.device == "cuda"
    assert cuda_rr.use_fp16 is True
    assert cuda_rr.model.half_called is True
    out_cuda = cuda_rr.rerank("spin valve", cands)
    assert len(out_cuda) == 2
    assert autocast_devices == ["cuda"]
