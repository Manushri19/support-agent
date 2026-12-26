"""LiteLLM-backed implementation of the provider-agnostic LLMProvider port."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

import structlog
from pydantic import ValidationError

from support_platform.core.ports.llm import (
    LLMMessage,
    LLMStructuredResult,
    LLMUsage,
    OutputModelT,
)
from support_platform.shared.errors import (
    DomainValidationError,
    ExternalPermanentError,
    ExternalTransientError,
    RateLimitExceededError,
)

logger = structlog.get_logger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_BEARER_OR_KEY_RE = re.compile(r"(Bearer\s+\S+|sk-[A-Za-z0-9_-]+)", re.IGNORECASE)
_PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_KNOWN_LITELLM_PROVIDERS = frozenset(
    {
        "openai",
        "anthropic",
        "gemini",
        "vertex_ai",
        "ollama",
        "ollama_chat",
        "hosted_vllm",
        "vllm",
        "azure",
        "groq",
        "mistral",
        "cohere",
        "deepseek",
        "together_ai",
        "fireworks_ai",
        "bedrock",
        "huggingface",
        "openrouter",
        "litellm_proxy",
    }
)


def _needs_openai_custom_provider(model: str, api_base: str | None) -> bool:
    if not api_base:
        return False
    if "/" not in model:
        return True
    prefix = model.split("/", 1)[0].strip().lower()
    return prefix not in _KNOWN_LITELLM_PROVIDERS


def _sanitize_error_detail(exc: Exception, *, api_key: str | None = None) -> str:
    raw = str(exc) or type(exc).__name__
    if api_key:
        raw = raw.replace(api_key, "[REDACTED]")
    raw = _BEARER_OR_KEY_RE.sub("[REDACTED]", raw)
    return " ".join(raw.split())[:400]


def _infer_provider_name(model: str, api_base: str | None = None) -> str:
    if _needs_openai_custom_provider(model, api_base):
        return "openai"
    if "/" in model:
        return model.split("/", 1)[0].strip().lower() or "litellm"
    lowered = model.lower()
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lowered.startswith("claude-"):
        return "anthropic"
    if lowered.startswith("gemini-"):
        return "gemini"
    return "litellm"


def _strip_json_fences(raw_text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    match = _JSON_FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _extract_message_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise ExternalTransientError("LLM provider returned empty choices.")
    first = choices[0]
    message = getattr(first, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise ExternalTransientError("LLM provider returned empty message content.")
    return content


def _extract_usage(response: Any, *, latency_ms: int) -> LLMUsage:
    usage = getattr(response, "usage", None)
    if usage is None:
        return LLMUsage(input_tokens=0, output_tokens=0, latency_ms=max(0, latency_ms))
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return LLMUsage(
        input_tokens=max(0, prompt_tokens),
        output_tokens=max(0, completion_tokens),
        latency_ms=max(0, latency_ms),
    )


def _extract_retry_after_seconds(exc: Exception) -> int:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if isinstance(headers, dict):
        raw_val = headers.get("retry-after") or headers.get("Retry-After")
        if raw_val is not None:
            try:
                return max(1, int(float(str(raw_val))))
            except ValueError:
                pass
    return 60


def _classify_provider_error(exc: Exception, *, api_key: str | None = None) -> Exception:
    status_code = getattr(exc, "status_code", None)
    exc_name = type(exc).__name__.lower()
    detail = _sanitize_error_detail(exc, api_key=api_key)
    if status_code == 429 or "ratelimit" in exc_name:
        return RateLimitExceededError(
            f"LLM provider rate limit exceeded ({type(exc).__name__}): {detail}",
            retry_after_seconds=_extract_retry_after_seconds(exc),
        )
    if status_code in _PERMANENT_STATUS_CODES or any(
        marker in exc_name for marker in ("authentication", "permission", "badrequest", "notfound")
    ):
        return ExternalPermanentError(
            f"LLM provider rejected request permanently ({type(exc).__name__}): {detail}"
        )
    return ExternalTransientError(f"LLM provider request failed ({type(exc).__name__}): {detail}")


class LiteLLMProvider:
    """Provider-agnostic LLM adapter powered by LiteLLM with retries and schema validation."""

    def __init__(
        self,
        *,
        model: str,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout_seconds: int = 30,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
        response_format_mode: Literal["auto", "json_schema", "json_object", "prompt"] = "auto",
        completion_fn: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        if not model or not model.strip():
            raise DomainValidationError("LLM model name cannot be empty.")
        self._model = model.strip()
        self._api_base = api_base.strip() if api_base and api_base.strip() else None
        self._provider = _infer_provider_name(self._model, self._api_base)
        self._api_key = api_key.strip() if api_key and api_key.strip() else None
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._base_backoff_seconds = max(0.0, base_backoff_seconds)
        self._max_backoff_seconds = max(self._base_backoff_seconds, max_backoff_seconds)
        self._response_format_mode = response_format_mode
        self._completion_fn = completion_fn

    @property
    def provider_name(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    async def _invoke_completion(
        self,
        *,
        payload_messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        schema_name: str,
        temperature: float,
        max_tokens: int | None,
        idempotency_key: str | None,
    ) -> tuple[Any, int]:
        if self._completion_fn is not None:
            acompletion = self._completion_fn
        else:
            os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
            import litellm

            acompletion = litellm.acompletion

        format_cascade: list[str]
        if self._response_format_mode == "auto":
            format_cascade = ["json_schema", "json_object", "prompt"]
        else:
            format_cascade = [self._response_format_mode]

        base_kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": payload_messages,
            "temperature": temperature,
            "timeout": self._timeout_seconds,
        }
        if max_tokens is not None:
            base_kwargs["max_tokens"] = max_tokens
        if self._api_base:
            base_kwargs["api_base"] = self._api_base
            if _needs_openai_custom_provider(self._model, self._api_base):
                base_kwargs["custom_llm_provider"] = "openai"
        if self._api_key:
            base_kwargs["api_key"] = self._api_key
        elif self._api_base:
            # Self-hosted OpenAI-compatible servers (e.g. llama.cpp) expect a non-empty key.
            base_kwargs["api_key"] = "self-hosted"
        if idempotency_key:
            base_kwargs["extra_headers"] = {"Idempotency-Key": idempotency_key}

        last_error: Exception | None = None
        for fmt_idx, fmt_mode in enumerate(format_cascade):
            kwargs = dict(base_kwargs)
            if fmt_mode == "json_schema":
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": response_schema,
                    },
                }
            elif fmt_mode == "json_object":
                kwargs["response_format"] = {"type": "json_object"}

            for attempt in range(self._max_retries + 1):
                start = time.perf_counter()
                try:
                    response = await acompletion(**kwargs)
                    latency_ms = int((time.perf_counter() - start) * 1000.0)
                    return response, latency_ms
                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    exc_name = type(exc).__name__.lower()
                    is_bad_request = status_code in (400, 422) or "badrequest" in exc_name
                    if is_bad_request and fmt_idx + 1 < len(format_cascade):
                        logger.info(
                            "llm_response_format_fallback",
                            provider=self._provider,
                            model=self._model,
                            from_mode=fmt_mode,
                            to_mode=format_cascade[fmt_idx + 1],
                            error_detail=_sanitize_error_detail(exc, api_key=self._api_key),
                        )
                        break

                    classified = _classify_provider_error(exc, api_key=self._api_key)
                    last_error = classified
                    is_retryable = isinstance(
                        classified, (ExternalTransientError, RateLimitExceededError)
                    )
                    if not is_retryable or attempt >= self._max_retries:
                        logger.warning(
                            "llm_provider_call_failed",
                            provider=self._provider,
                            model=self._model,
                            attempt=attempt + 1,
                            retryable=is_retryable,
                            error_type=type(classified).__name__,
                            error_detail=_sanitize_error_detail(exc, api_key=self._api_key),
                        )
                        raise classified from exc

                    delay = min(
                        self._max_backoff_seconds,
                        self._base_backoff_seconds * (2**attempt),
                    )
                    jittered_delay = random.uniform(0.0, delay) if delay > 0 else 0.0
                    logger.warning(
                        "llm_provider_retrying",
                        provider=self._provider,
                        model=self._model,
                        attempt=attempt + 1,
                        backoff_seconds=round(jittered_delay, 3),
                        error_type=type(classified).__name__,
                    )
                    if jittered_delay > 0:
                        await asyncio.sleep(jittered_delay)

        assert last_error is not None
        raise last_error

    async def generate_structured(
        self,
        *,
        messages: Sequence[LLMMessage],
        response_model: type[OutputModelT],
        temperature: float = 0.0,
        max_tokens: int | None = None,
        idempotency_key: str | None = None,
    ) -> LLMStructuredResult[OutputModelT]:
        if not messages:
            raise DomainValidationError("LLM prompt messages cannot be empty.")

        schema = response_model.model_json_schema()
        schema_instruction = (
            f"Respond ONLY with a valid JSON object strictly conforming to this JSON Schema "
            f"({response_model.__name__}):\n{json.dumps(schema)}"
        )

        payload_messages: list[dict[str, str]] = [
            {"role": msg.role, "content": msg.content} for msg in messages
        ]
        if payload_messages[0]["role"] == "system":
            payload_messages[0]["content"] = (
                f"{payload_messages[0]['content']}\n\n{schema_instruction}"
            )
        else:
            payload_messages.insert(0, {"role": "system", "content": schema_instruction})

        response, latency_ms = await self._invoke_completion(
            payload_messages=payload_messages,
            response_schema=schema,
            schema_name=response_model.__name__,
            temperature=temperature,
            max_tokens=max_tokens,
            idempotency_key=idempotency_key,
        )
        raw_content = _strip_json_fences(_extract_message_content(response))
        usage = _extract_usage(response, latency_ms=latency_ms)

        try:
            parsed = response_model.model_validate_json(raw_content)
            return LLMStructuredResult[OutputModelT](
                parsed=parsed,
                provider=self._provider,
                model=self._model,
                usage=usage,
            )
        except ValidationError as first_err:
            # Single bounded schema-repair turn when model emits malformed JSON/fields.
            logger.warning(
                "llm_structured_output_validation_failed_retrying",
                provider=self._provider,
                model=self._model,
                schema=response_model.__name__,
            )
            repair_messages = [
                *payload_messages,
                {"role": "assistant", "content": raw_content},
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON output failed schema validation. "
                        f"Errors: {first_err.errors(include_url=False)}. "
                        "Return ONLY a corrected JSON object matching the schema."
                    ),
                },
            ]
            repair_key = f"{idempotency_key}:repair" if idempotency_key else None
            repair_response, repair_latency_ms = await self._invoke_completion(
                payload_messages=repair_messages,
                response_schema=schema,
                schema_name=response_model.__name__,
                temperature=0.0,
                max_tokens=max_tokens,
                idempotency_key=repair_key,
            )
            repaired_raw = _strip_json_fences(_extract_message_content(repair_response))
            repair_usage = _extract_usage(repair_response, latency_ms=repair_latency_ms)
            total_usage = LLMUsage(
                input_tokens=usage.input_tokens + repair_usage.input_tokens,
                output_tokens=usage.output_tokens + repair_usage.output_tokens,
                latency_ms=usage.latency_ms + repair_usage.latency_ms,
            )
            try:
                repaired = response_model.model_validate_json(repaired_raw)
            except ValidationError as second_err:
                raise DomainValidationError(
                    f"LLM output failed structured validation for {response_model.__name__}: "
                    f"{second_err}"
                ) from second_err

            return LLMStructuredResult[OutputModelT](
                parsed=repaired,
                provider=self._provider,
                model=self._model,
                usage=total_usage,
            )
