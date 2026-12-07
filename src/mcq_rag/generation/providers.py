"""Model-provider abstraction for Groq, OpenAI-compatible, optional local HF, and offline mocks."""

from __future__ import annotations

import json
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, Field, field_validator

from mcq_rag.config.settings import EnvSettings, GenerationConfig
from mcq_rag.schemas import OptionLetter
from mcq_rag.utils.logging import get_logger

logger = get_logger(__name__)

# Approximate USD per 1M tokens for common hosted models (input, output). Free-tier / local = 0.0.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "openai/gpt-oss-20b": (0.10, 0.50),
}


def estimate_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate API cost in USD from published token rates when known, else 0.0."""
    rates = _MODEL_PRICING_PER_1M.get(model_name)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 8)


@dataclass
class LLMResponse:
    """Standardized response payload from any generation backend."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    model_name: str = ""
    provider_name: str = ""


class LLMProvider(Protocol):
    """Protocol implemented by all chat-completion generation backends."""

    provider_name: str
    model_name: str

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        """Execute chat completion and return normalized response + usage metrics."""


class GeminiMCQOutput(BaseModel):
    """Pydantic schema supplied directly to Google's structured-output API."""

    rationale: str = ""
    evidence_sufficient: bool = True
    cited_chunk_ids: list[str] = Field(default_factory=list)
    ranked_options: list[OptionLetter] = Field(min_length=3, max_length=3)

    @field_validator("ranked_options")
    @classmethod
    def require_distinct_options(cls, value: list[OptionLetter]) -> list[OptionLetter]:
        if len(set(value)) != 3:
            raise ValueError("ranked_options must contain three distinct option letters")
        return value


class GoogleGenAIProvider:
    """Gemini provider using the official google-genai SDK and Pydantic JSON schema."""

    provider_name = "gemini"

    def __init__(
        self,
        config: GenerationConfig,
        env: EnvSettings,
        *,
        client: Any | None = None,
    ) -> None:
        api_key = env.gemini_api_key or env.google_api_key
        if not api_key and client is None:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to .env or export it before using Gemini."
            )
        self.config = config
        self.model_name = config.model_name
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key, http_options={"timeout": int(config.timeout_seconds * 1000)})
        self.client = client

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        from google.genai import types

        system_instruction = "\n\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        contents = "\n\n".join(
            f"{message['role'].upper()}:\n{message['content']}"
            for message in messages
            if message["role"] != "system"
        )
        config: dict[str, Any] = {
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_tokens,
        }
        if system_instruction:
            config["system_instruction"] = system_instruction
        if json_mode:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = GeminiMCQOutput
        started = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(**config),
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        parsed = getattr(response, "parsed", None)
        if json_mode:
            if parsed is None:
                text = str(getattr(response, "text", "") or "").strip()
                parsed = GeminiMCQOutput.model_validate_json(text)
            else:
                parsed = GeminiMCQOutput.model_validate(parsed)
            content = parsed.model_dump_json()
        else:
            content = str(getattr(response, "text", "") or "").strip()
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_token_count", prompt_tokens + completion_tokens)
            or prompt_tokens + completion_tokens
        )
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(
                self.model_name, prompt_tokens, completion_tokens
            ),
            model_name=self.model_name,
            provider_name=self.provider_name,
        )


class GroqProvider:
    """Groq API client with explicit credential validation, retries, and usage tracking."""

    provider_name = "groq"

    def __init__(self, config: GenerationConfig, env: EnvSettings) -> None:
        if not env.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to .env or export GROQ_API_KEY before using GroqProvider."
            )
        from groq import Groq

        self.config = config
        self.model_name = config.model_name
        self.client = Groq(api_key=env.groq_api_key, timeout=config.timeout_seconds)

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = self.client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                return LLMResponse(
                    content=content,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_ms=latency_ms,
                    estimated_cost_usd=estimate_cost_usd(self.model_name, p_tok, c_tok),
                    model_name=self.model_name,
                    provider_name=self.provider_name,
                )
            except Exception as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    sleep_s = min(10.0, 0.75 * (2**attempt))
                    logger.warning(
                        "Groq call attempt %d/%d failed (%s); retrying in %.2fs",
                        attempt + 1,
                        self.config.max_retries + 1,
                        exc,
                        sleep_s,
                    )
                    time.sleep(sleep_s)
        assert last_exc is not None
        raise last_exc


def _parse_duration_seconds(raw: str) -> float | None:
    """Parse durations like '42s', '42.5s', '500ms', or '45' into seconds."""
    text = raw.strip()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(ms|s)?", text)
    if not match:
        return None
    val = float(match.group(1))
    return val / 1000.0 if match.group(2) == "ms" else val


def _extract_retry_delay_seconds(response: httpx.Response) -> float | None:
    """Extract Retry-After or Google RPC RetryInfo delay from HTTP error responses."""
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        parsed = _parse_duration_seconds(retry_after)
        if parsed is not None:
            return parsed
    try:
        payload = response.json()
    except ValueError:
        return None
    details = payload.get("error", {}).get("details", [])
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict) and "retryDelay" in item:
                parsed = _parse_duration_seconds(str(item["retryDelay"]))
                if parsed is not None:
                    return parsed
    return None


def _is_daily_quota_error(response: httpx.Response) -> bool:
    """Detect non-recoverable per-day quota exhaustion on HTTP 429 responses."""
    if response.status_code != 429:
        return False
    text_lower = response.text.lower()
    if "per day" in text_lower or "perday" in text_lower or "limit: 0" in text_lower:
        return True
    try:
        payload = response.json()
    except ValueError:
        return False
    details = payload.get("error", {}).get("details", [])
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            for v in item.get("violations", []) if isinstance(item.get("violations"), list) else []:
                if isinstance(v, dict) and "perday" in str(v.get("quotaId", "")).lower():
                    return True
    return False


class _DailyQuotaExhaustedError(httpx.HTTPStatusError):
    """Raised immediately when a model's daily quota is exhausted and no fallback remains."""


class GeminiProvider:
    """Google Gemini API provider using native generateContent REST endpoint via httpx."""

    provider_name = "gemini"
    _ENDPOINT_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        config: GenerationConfig,
        env: EnvSettings,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        api_key = env.gemini_api_key or env.google_api_key
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Add it to .env or export it before using GeminiProvider."
            )
        self.api_key = api_key
        self.config = config
        self._model_candidates = [config.model_name] + [
            m for m in config.fallback_models if m and m != config.model_name
        ]
        self._model_idx = 0
        self.model_name = self._model_candidates[0]
        self.endpoint = self._ENDPOINT_TMPL.format(model=self.model_name)
        self._has_custom_transport = transport is not None
        self._clock = clock or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._request_timestamps: deque[float] = deque()
        self._exhausted_models: set[str] = set()
        self._cooldown_until: dict[str, float] = {}
        self._client = httpx.Client(timeout=config.timeout_seconds, transport=transport)

    def _switch_to_model(self, idx: int, reason: str, *, warn: bool = True) -> None:
        prev = self.model_name
        self._model_idx = idx
        self.model_name = self._model_candidates[idx]
        self.endpoint = self._ENDPOINT_TMPL.format(model=self.model_name)
        self._request_timestamps.clear()
        if prev != self.model_name and warn:
            logger.warning("Switching Gemini model %s -> %s (%s)", prev, self.model_name, reason)

    def _restore_cooled_primary(self) -> None:
        """Promote back to highest-priority non-exhausted model once its cooldown expires."""
        now = self._clock()
        for idx, name in enumerate(self._model_candidates):
            if name in self._exhausted_models:
                continue
            if now >= self._cooldown_until.get(name, 0.0):
                if idx < self._model_idx:
                    self._switch_to_model(idx, "cooldown expired; restoring preferred model")
                break

    def _has_available_alternative(self) -> bool:
        now = self._clock()
        return any(
            name != self.model_name
            and name not in self._exhausted_models
            and now >= self._cooldown_until.get(name, 0.0)
            for name in self._model_candidates
        )

    def _advance_fallback_model(self, reason: str, *, permanent: bool = True) -> bool:
        """Switch to next available non-exhausted candidate (with optional transient cooldown)."""
        if permanent:
            self._exhausted_models.add(self.model_name)
        else:
            self._cooldown_until[self.model_name] = self._clock() + 300.0
        now = self._clock()
        total = len(self._model_candidates)
        for offset in range(1, total):
            idx = (self._model_idx + offset) % total
            name = self._model_candidates[idx]
            if name in self._exhausted_models:
                continue
            if permanent or now >= self._cooldown_until.get(name, 0.0):
                self._switch_to_model(idx, reason)
                return True
        return False

    def _wait_for_rpm_slot(self) -> None:
        """Throttle requests using a 61-second sliding window when requests_per_minute is set."""
        rpm = self.config.requests_per_minute
        if rpm is None:
            return
        max_calls = max(1, int(rpm))
        window_seconds = 61.0
        now = self._clock()
        while self._request_timestamps and (now - self._request_timestamps[0]) >= window_seconds:
            self._request_timestamps.popleft()
        if len(self._request_timestamps) >= max_calls:
            wait_s = max(0.05, window_seconds - (now - self._request_timestamps[0]) + 0.1)
            logger.info(
                "Gemini RPM limit guard (%d/%.0fs): sleeping %.2fs before next call",
                len(self._request_timestamps),
                window_seconds,
                wait_s,
            )
            self._sleep(wait_s)
            now = self._clock()
            while self._request_timestamps and (now - self._request_timestamps[0]) >= window_seconds:
                self._request_timestamps.popleft()
        self._request_timestamps.append(now)

    def _retry_sleep_seconds(self, exc: Exception, attempt: int) -> float:
        if isinstance(exc, httpx.HTTPStatusError):
            explicit_delay = _extract_retry_delay_seconds(exc.response)
            if explicit_delay is not None:
                return min(75.0, explicit_delay + 1.5)
            if exc.response.status_code == 429 and not self._has_custom_transport:
                return min(65.0, 15.0 * (attempt + 1))
        if self._has_custom_transport:
            return float(min(1.0, 0.05 * (2.0**attempt)))
        return float(min(20.0, 1.5 * (2.0**attempt)))

    def _build_payload(self, messages: list[dict[str, str]], json_mode: bool) -> dict[str, Any]:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ]
        gen_cfg: dict[str, Any] = {
            "temperature": self.config.temperature,
            "maxOutputTokens": self.config.max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        budget = self.config.thinking_budget
        if budget is not None:
            model_lower = self.model_name.lower()
            if "gemma" in model_lower:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL" if budget <= 512 else "LOW"}
            elif "flash-lite" not in model_lower:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": budget}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        return payload

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        self._restore_cooled_primary()
        last_exc: Exception | None = None
        attempt = 0
        failovers = 0
        wave_resets = 0
        max_failovers = len(self._model_candidates) * 2
        while True:
            t0 = time.perf_counter()
            try:
                self._wait_for_rpm_slot()
                payload = self._build_payload(messages, json_mode=json_mode)
                resp = self._client.post(
                    self.endpoint,
                    headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
                    json=payload,
                )
                if _is_daily_quota_error(resp):
                    if self._advance_fallback_model("daily quota exhausted", permanent=True):
                        attempt = 0
                        failovers += 1
                        continue
                    raise _DailyQuotaExhaustedError(
                        f"Daily quota exhausted for {self.model_name}",
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                candidates = data.get("candidates") or []
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                content = "".join(
                    str(p.get("text") or "") for p in parts if not p.get("thought")
                ).strip()
                usage = data.get("usageMetadata") or {}
                p_tok = int(usage.get("promptTokenCount", 0) or 0)
                c_tok = int(usage.get("candidatesTokenCount", 0) or 0)
                t_tok = int(usage.get("totalTokenCount", p_tok + c_tok) or (p_tok + c_tok))
                return LLMResponse(
                    content=content,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_ms=latency_ms,
                    estimated_cost_usd=estimate_cost_usd(self.model_name, p_tok, c_tok),
                    model_name=self.model_name,
                    provider_name=self.provider_name,
                )
            except _DailyQuotaExhaustedError:
                raise
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_exc = exc
                is_transient = isinstance(exc, httpx.TimeoutException) or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in {429, 500, 502, 503, 504}
                )
                has_alt = self._has_available_alternative()
                retry_cap = min(self.config.max_retries, 1) if (is_transient and has_alt) else self.config.max_retries
                if attempt < retry_cap:
                    sleep_s = self._retry_sleep_seconds(exc, attempt)
                    logger.warning(
                        "Gemini call (%s) attempt %d/%d failed (%s); retrying in %.2fs",
                        self.model_name,
                        attempt + 1,
                        retry_cap + 1,
                        exc,
                        sleep_s,
                    )
                    self._sleep(sleep_s)
                    self._restore_cooled_primary()
                    attempt += 1
                    continue
                if (
                    is_transient
                    and failovers < max_failovers
                    and self._advance_fallback_model(f"{type(exc).__name__} after retries", permanent=False)
                ):
                    attempt = 0
                    failovers += 1
                    continue
                if (
                    is_transient
                    and self.config.max_retries > 0
                    and wave_resets < 2
                    and any(m not in self._exhausted_models for m in self._model_candidates)
                ):
                    wait_s = 0.05 if self._has_custom_transport else 20.0
                    logger.warning(
                        "All Gemini fallbacks temporarily degraded; resetting cooldowns after %.1fs (wave %d/2)",
                        wait_s,
                        wave_resets + 1,
                    )
                    self._sleep(wait_s)
                    self._cooldown_until.clear()
                    self._restore_cooled_primary()
                    attempt = 0
                    failovers = 0
                    wave_resets += 1
                    continue
                break
        assert last_exc is not None
        raise last_exc


class OpenAICompatibleProvider:
    """OpenAI-compatible REST provider supporting Ollama, vLLM, OpenRouter, and OpenAI."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        config: GenerationConfig,
        env: EnvSettings,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        base_url = (config.base_url or env.llm_base_url or "http://localhost:11434/v1").rstrip("/")
        self.endpoint = f"{base_url}/chat/completions"
        self.api_key = env.openai_api_key or ""
        self.config = config
        self.model_name = config.model_name
        self._client = httpx.Client(timeout=config.timeout_seconds, transport=transport)

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.post(self.endpoint, headers=headers, json=payload)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = (data["choices"][0]["message"].get("content") or "").strip()
                usage = data.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens", 0) or 0)
                c_tok = int(usage.get("completion_tokens", 0) or 0)
                t_tok = int(usage.get("total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                return LLMResponse(
                    content=content,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    latency_ms=latency_ms,
                    estimated_cost_usd=estimate_cost_usd(self.model_name, p_tok, c_tok),
                    model_name=self.model_name,
                    provider_name=self.provider_name,
                )
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last_exc = exc
                if attempt < self.config.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
        assert last_exc is not None
        raise last_exc


class HuggingFaceLocalProvider:
    """CPU-safe optional local Transformers causal-LM provider (lazy-loaded)."""

    provider_name = "huggingface"

    def __init__(self, config: GenerationConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.model_name = config.model_name
        has_cuda = torch.cuda.is_available()
        dtype = torch.float16 if has_cuda else torch.float32
        self.tokenizer: Any = AutoTokenizer.from_pretrained(config.model_name)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=dtype,
            device_map="auto" if has_cuda else None,
        )
        self.model.eval()
        logger.info("Loaded local HF model %s (cuda=%s, dtype=%s)", config.model_name, has_cuda, dtype)

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        import torch

        t0 = time.perf_counter()
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)

        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        pad_id = self.tokenizer.eos_token_id
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                do_sample=self.config.temperature > 0.0,
                temperature=self.config.temperature if self.config.temperature > 0.0 else None,
                pad_token_id=pad_id,
            )
        gen_ids = outputs[0][prompt_tokens:]
        completion_tokens = int(gen_ids.shape[0])
        text = str(self.tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            model_name=self.model_name,
            provider_name=self.provider_name,
        )


class MockLLMProvider:
    """Deterministic mock LLM provider for offline unit/integration tests and CI."""

    provider_name = "mock"

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]]], str] | None = None,
        model_name: str = "mock-deterministic-v1",
    ) -> None:
        self.model_name = model_name
        self._responder = responder
        self.call_history: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]], json_mode: bool = True) -> LLMResponse:
        self.call_history.append(messages)
        t0 = time.perf_counter()
        if self._responder is not None:
            content = self._responder(messages)
        else:
            content = self._lexical_grounded_response(messages)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_tok = sum(len(m["content"].split()) for m in messages)
        c_tok = len(content.split())
        return LLMResponse(
            content=content,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            latency_ms=latency_ms,
            model_name=self.model_name,
            provider_name=self.provider_name,
        )

    @staticmethod
    def _lexical_grounded_response(messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"]
        # Extract evidence block and option lines when present
        ev_text = user_msg
        if "Question:" in user_msg:
            ev_text = user_msg.split("Question:", 1)[0].lower()
        ev_tokens = set(ev_text.split())
        scores: list[tuple[int, str]] = []
        for line in user_msg.splitlines():
            if len(line) >= 3 and line[0] in "ABCDE" and line[1] == ".":
                opt = line[0]
                opt_toks = set(line[2:].lower().split())
                scores.append((len(ev_tokens & opt_toks), opt))
        if not scores:
            ranked = ["A", "B", "C"]
        else:
            scores.sort(key=lambda x: x[0], reverse=True)
            ranked = [opt for _, opt in scores[:3]]
        cites = ["C1"] if "[C1]" in user_msg else []
        return json.dumps(
            {
                "ranked_options": ranked,
                "evidence_sufficient": bool(cites),
                "cited_chunk_ids": cites,
                "rationale": "Selected options with strongest lexical support in retrieved context.",
            }
        )


def build_llm_provider(config: GenerationConfig, env: EnvSettings) -> LLMProvider:
    """Instantiate configured chat-completion provider."""
    if config.provider == "gemini":
        return GoogleGenAIProvider(config=config, env=env)
    if config.provider == "groq":
        return GroqProvider(config=config, env=env)
    if config.provider == "openai_compatible":
        return OpenAICompatibleProvider(config=config, env=env)
    if config.provider == "huggingface":
        return HuggingFaceLocalProvider(config=config)
    if config.provider == "mock":
        return MockLLMProvider(model_name=config.model_name)
    raise ValueError(f"Provider {config.provider!r} is not a chat-completion provider.")
